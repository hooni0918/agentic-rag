"""그래프 노드 함수와 조건부 엣지 라우터.

각 노드는 순수하게 동작한다: state(부분 dict) 를 받아 갱신할 부분 dict 만 반환.
LLM/Supabase 클라이언트는 노드 실행 시점에 lazy 로 만든다(import·compile 엔 키 불필요).
"""

from __future__ import annotations

import logging

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage

from agentic_rag.config import MAX_RETRIES, TOP_K
from agentic_rag.embeddings import embed_query
from agentic_rag.llm import get_llm
from agentic_rag.prompts import (
    OUT_OF_SCOPE_MESSAGE,
    DocumentRelevanceGrade,
    GenerationGrade,
    build_document_grade_prompt,
    build_generation_grade_prompt,
    build_generation_prompt,
    build_rewrite_prompt,
    build_transform_query_prompt,
)
from agentic_rag.state import GraphState
from agentic_rag.vectorstore import match_documents

logger = logging.getLogger(__name__)

# ── 헬퍼 ──────────────────────────────────────────────────────────────


def _extract_recent_turns(history: list[dict], limit: int = 4) -> list[dict]:
    """히스토리 끝에서부터 완전한 (user, assistant) 쌍만 최대 limit개 수집해 시간순으로 반환한다.

    불완전한 끝단 메시지(user 만 있거나 연속 메시지)는 버린다.
    mino-qa lib/extractRecentTurns.ts 의 역방향 스캔을 그대로 미러한 것.
    """
    turns: list[list[dict]] = []
    i = len(history) - 1
    while i >= 0 and len(turns) < limit:
        if (
            history[i].get("role") == "assistant"
            and i > 0
            and history[i - 1].get("role") == "user"
        ):
            turns.insert(0, [history[i - 1], history[i]])
            i -= 2
        else:
            i -= 1
    return [message for turn in turns for message in turn]


# ── 노드 ──────────────────────────────────────────────────────────────


def rewrite_query(state: GraphState) -> GraphState:
    """대화 히스토리를 반영해 질문을 독립 검색 쿼리로 재작성한다.

    완전한 (user, assistant) 턴이 0개면 mino-qa rewriteQuery 와 동일하게
    LLM 호출 없이 원문을 그대로 쓴다(단일턴 fast-path).
    """
    question = state["question"]
    recent = _extract_recent_turns(state.get("history") or [], limit=4)
    if not recent:
        return {"rewritten_query": question, "retries": state.get("retries", 0)}

    history_text = "\n".join(
        f"{'User' if message.get('role') == 'user' else 'Assistant'}: {message.get('content', '')}"
        for message in recent
    )
    response = get_llm().invoke(
        [HumanMessage(content=build_rewrite_prompt(history_text, question))]
    )
    text = response.content if isinstance(response.content, str) else str(response.content)
    return {"rewritten_query": text.strip(), "retries": state.get("retries", 0)}


def retrieve(state: GraphState) -> GraphState:
    """쿼리를 768차원으로 임베딩해 match_documents 로 청크를 검색한다.

    재검색 라운드에선 transform_query 가 만든 검색 전용 쿼리(search_query)를 우선 쓴다.
    """
    query = (
        state.get("search_query")
        or state.get("rewritten_query")
        or state["question"]
    )
    embedding = embed_query(query)
    documents = match_documents(embedding, match_count=TOP_K)
    return {"documents": documents}


def grade_documents(state: GraphState) -> GraphState:
    """검색된 문서가 질문에 관련 있는지 LLM 으로 채점한다(구조화 출력).

    문서가 0개면 LLM 호출 없이 관련 없음으로 처리한다.
    채점기는 부가 안전장치이므로, 파싱 실패가 답변 실패로 번지지 않게 fail-open 한다.
    """
    documents = state.get("documents", [])
    if not documents:
        return {"documents_relevant": False}

    grader = get_llm().with_structured_output(DocumentRelevanceGrade)
    prompt = build_document_grade_prompt(state["question"], documents)
    try:
        grade = grader.invoke([HumanMessage(content=prompt)])
    except OutputParserException as err:
        logger.warning("문서 채점 파싱 실패, 관련 있음으로 통과 처리: %s", err)
        grade = None
    # function_calling 경로에선 파서가 None 을 반환할 수 있어 방어적으로 함께 처리.
    # 통과시켜도 generate 의 컨텍스트 제한 프롬프트와 grade_generation 게이트가 남는다.
    relevant = grade.relevant if grade is not None else True
    return {"documents_relevant": relevant}


def generate(state: GraphState) -> GraphState:
    """관련 문서를 컨텍스트로 Gemini Flash 답변을 생성한다(컨텍스트 외 답변 금지).

    검색 전용 변형(search_query)은 생성에 쓰지 않는다. 생성·채점의 질문 기준은
    히스토리 독립화된 rewritten_query 다(mino-qa generateAnswer(rewrittenQuery)와 동일).
    """
    query = state.get("rewritten_query") or state["question"]
    documents = state.get("documents", [])
    prompt = build_generation_prompt(query, documents)
    response = get_llm().invoke([HumanMessage(content=prompt)])
    generation = response.content if isinstance(response.content, str) else str(response.content)
    return {"generation": generation.strip(), "is_fallback": False}


def grade_generation(state: GraphState) -> GraphState:
    """생성된 답변이 컨텍스트에 근거하고 질문에 답하는지 채점한다(구조화 출력).

    질문 기준은 generate 와 동일하게 rewritten_query 로 맞춘다(기준 불일치로 인한
    불필요한 루프 라운드 방지). 파싱 실패는 fail-open: 같은 장애는 재시도에서도
    반복될 가능성이 커 retry 낭비 없이 수용한다.
    """
    query = state.get("rewritten_query") or state["question"]
    grader = get_llm().with_structured_output(GenerationGrade)
    prompt = build_generation_grade_prompt(
        query,
        state.get("documents", []),
        state.get("generation", ""),
    )
    try:
        grade = grader.invoke([HumanMessage(content=prompt)])
    except OutputParserException as err:
        logger.warning("답변 채점 파싱 실패, 근거 있음으로 수용 처리: %s", err)
        grade = None
    grounded = grade.grounded if grade is not None else True
    return {"generation_grounded": grounded}


def transform_query(state: GraphState) -> GraphState:
    """검색이 빗나갔을 때 쿼리를 다듬어 다시 검색하게 한다(자기교정 루프의 핵심).

    결과는 검색 전용 search_query 로만 쓰고 rewritten_query(생성·채점 기준)는
    건드리지 않는다. retries 를 1 증가시켜 MAX_RETRIES 로 루프 종료를 보장한다.
    """
    previous_query = (
        state.get("search_query")
        or state.get("rewritten_query")
        or state["question"]
    )
    prompt = build_transform_query_prompt(state["question"], previous_query)
    response = get_llm().invoke([HumanMessage(content=prompt)])
    new_query = response.content if isinstance(response.content, str) else str(response.content)
    return {
        "search_query": new_query.strip(),
        "retries": state.get("retries", 0) + 1,
        # 새 라운드 시작: 이전 라운드 채점 결과를 명시적으로 무효화한다.
        # 현 토폴로지에선 라우터 도달 전에 항상 재채점되지만, LangGraph 의 부분 dict 병합은
        # 반환하지 않은 키를 그대로 남기므로 노드/엣지 추가 시 stale 분기를 막기 위해 리셋한다.
        "documents_relevant": False,
        "generation_grounded": False,
    }


def fallback(state: GraphState) -> GraphState:
    """관련 문서를 끝내 못 찾았을 때 LLM 호출 없이 고정 안내문을 반환한다.

    mino-qa 의 buildOutOfScopeResponse 와 같은 환각 차단점. 그래프 종단 노드다.
    """
    return {"generation": OUT_OF_SCOPE_MESSAGE, "is_fallback": True}


# ── 조건부 엣지 라우터 ────────────────────────────────────────────────


def decide_after_documents(state: GraphState) -> str:
    """grade_documents 이후 분기.

    - 관련 있음 → generate
    - 관련 없음 & 재시도 남음 → transform_query (다시 검색)
    - 관련 없음 & 재시도 소진 → fallback
    """
    if state.get("documents_relevant"):
        return "generate"
    if state.get("retries", 0) < MAX_RETRIES:
        return "transform_query"
    return "fallback"


def decide_after_generation(state: GraphState) -> str:
    """grade_generation 이후 분기.

    - 근거 있고 질문에 답함 → END(useful)
    - 환각·불충분 & 재시도 남음 → transform_query (다시 검색·생성)
    - 재시도 소진 → END(give_up). 답변을 버리지 않고 low_confidence 표식과 함께
      반환한다(증거 0개 거절은 fallback 담당, 판단은 호출자에게 위임).
    """
    if state.get("generation_grounded"):
        return "useful"
    if state.get("retries", 0) < MAX_RETRIES:
        return "transform_query"
    return "give_up"

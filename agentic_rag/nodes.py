"""그래프 노드 함수와 조건부 엣지 라우터.

각 노드는 순수하게 동작한다: state(부분 dict) 를 받아 갱신할 부분 dict 만 반환.
LLM/Supabase 클라이언트는 노드 실행 시점에 lazy 로 만든다(import·compile 엔 키 불필요).
"""

from __future__ import annotations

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

# ── 노드 ──────────────────────────────────────────────────────────────


def rewrite_query(state: GraphState) -> GraphState:
    """질문을 맥락 반영 독립 검색 쿼리로 재작성한다.

    단일턴(히스토리 없음)이면 mino-qa rewriteQuery 처럼 LLM 호출 없이 원문 그대로 쓴다.
    이 그래프는 단일 질문 진입이라 기본적으로 원문을 그대로 rewritten_query 로 둔다.
    """
    question = state["question"]
    return {
        "question": question,
        "rewritten_query": question,
        "retries": state.get("retries", 0),
    }


def retrieve(state: GraphState) -> GraphState:
    """재작성된 쿼리를 768차원으로 임베딩해 match_documents 로 청크를 검색한다."""
    query = state.get("rewritten_query") or state["question"]
    embedding = embed_query(query)
    documents = match_documents(embedding, match_count=TOP_K)
    return {"documents": documents}


def grade_documents(state: GraphState) -> GraphState:
    """검색된 문서가 질문에 관련 있는지 LLM 으로 채점한다(구조화 출력).

    문서가 0개면 LLM 호출 없이 관련 없음으로 처리한다.
    """
    documents = state.get("documents", [])
    if not documents:
        return {"documents_relevant": False}

    grader = get_llm().with_structured_output(DocumentRelevanceGrade)
    prompt = build_document_grade_prompt(state["question"], documents)
    grade: DocumentRelevanceGrade = grader.invoke([HumanMessage(content=prompt)])
    return {"documents_relevant": grade.relevant}


def generate(state: GraphState) -> GraphState:
    """관련 문서를 컨텍스트로 Gemini Flash 답변을 생성한다(컨텍스트 외 답변 금지)."""
    query = state.get("rewritten_query") or state["question"]
    documents = state.get("documents", [])
    prompt = build_generation_prompt(query, documents)
    response = get_llm().invoke([HumanMessage(content=prompt)])
    generation = response.content if isinstance(response.content, str) else str(response.content)
    return {"generation": generation.strip(), "is_fallback": False}


def grade_generation(state: GraphState) -> GraphState:
    """생성된 답변이 컨텍스트에 근거하고 질문에 답하는지 채점한다(구조화 출력)."""
    grader = get_llm().with_structured_output(GenerationGrade)
    prompt = build_generation_grade_prompt(
        state["question"],
        state.get("documents", []),
        state.get("generation", ""),
    )
    grade: GenerationGrade = grader.invoke([HumanMessage(content=prompt)])
    return {"generation_grounded": grade.grounded}


def transform_query(state: GraphState) -> GraphState:
    """검색이 빗나갔을 때 쿼리를 다듬어 다시 검색하게 한다(자기교정 루프의 핵심).

    retries 를 1 증가시켜 MAX_RETRIES 로 루프 종료를 보장한다.
    """
    prompt = build_transform_query_prompt(
        state["question"],
        state.get("rewritten_query") or state["question"],
    )
    response = get_llm().invoke([HumanMessage(content=prompt)])
    new_query = response.content if isinstance(response.content, str) else str(response.content)
    return {
        "rewritten_query": new_query.strip(),
        "retries": state.get("retries", 0) + 1,
    }


def fallback(state: GraphState) -> GraphState:
    """관련 문서를 끝내 못 찾았을 때 LLM 호출 없이 고정 안내문을 반환한다.

    mino-qa 의 buildOutOfScopeResponse 와 같은 환각 차단점. 이제 그래프 종단 노드다.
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
    - 재시도 소진 → END(best effort, 베스트에포트로 현재 답변 유지)
    """
    if state.get("generation_grounded"):
        return "useful"
    if state.get("retries", 0) < MAX_RETRIES:
        return "transform_query"
    return "give_up"

"""그래프 상태 정의.

LangGraph StateGraph 가 노드 사이로 흘려보내는 단일 상태 딕셔너리.
각 노드는 이 상태의 부분 dict 를 반환하고, LangGraph 가 기존 상태에 병합한다.
"""

from __future__ import annotations

from typing import TypedDict


class GraphState(TypedDict, total=False):
    """RAG 그래프 한 번의 실행 동안 유지되는 상태.

    Attributes:
        question: 사용자의 원본 질문.
        rewritten_query: 맥락을 반영해 재작성된 독립 검색 쿼리.
            (mino-qa rewriteQuery 의 결과에 대응. 검색·생성 양쪽에 쓰인다.)
        documents: match_documents RPC 가 돌려준 청크 dict 리스트.
            각 dict 는 id / file_path / chunk_title / chunk_content / similarity 를 가진다.
        generation: generate 노드가 만든 최종 답변 문자열.
        retries: transform_query 로 검색을 다시 돈 횟수. MAX_RETRIES 로 루프를 끊는다.
        is_fallback: 관련 문서를 못 찾아 fallback 안내문을 반환했는지 여부.
            (mino-qa 의 isFallback 에 대응.)
        documents_relevant: grade_documents 채점 결과(관련 문서가 하나라도 있으면 True).
        generation_grounded: grade_generation 채점 결과(근거 있고 질문에 답하면 True).
    """

    question: str
    rewritten_query: str
    documents: list[dict]
    generation: str
    retries: int
    is_fallback: bool
    documents_relevant: bool
    generation_grounded: bool

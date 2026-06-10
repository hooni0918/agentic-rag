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
        history: 멀티턴 대화 히스토리. 각 항목은 {"role": "user"|"assistant", "content": str}.
            비어 있으면 단일턴. (mino-qa /api/chat 의 history 파라미터에 대응.)
        rewritten_query: 히스토리를 반영해 독립화된 질문. 생성·채점의 기준이며
            첫 검색에도 쓰인다. (mino-qa rewriteQuery 의 결과에 대응.)
        search_query: transform_query 가 만든 검색 전용 변형 쿼리. 재검색에만 쓰고
            생성 프롬프트에는 넣지 않는다(키워드 보강된 검색 최적화 문자열이라서).
        documents: match_documents RPC 가 돌려준 청크 dict 리스트.
            각 dict 는 id / file_path / chunk_title / chunk_content / similarity 를 가진다.
        generation: generate 노드가 만든 최종 답변 문자열.
        retries: transform_query 통과 횟수. 문서 무관련 루프와 근거성 탈락 루프가
            공유하는 합산 카운터로, MAX_RETRIES 에 도달하면 어느 경로든 루프를 끊는다.
        is_fallback: 관련 문서를 못 찾아 fallback 안내문을 반환했는지 여부.
            (mino-qa 의 isFallback 에 대응.)
        documents_relevant: grade_documents 채점 결과(관련 문서가 하나라도 있으면 True).
        generation_grounded: grade_generation 채점 결과(근거 있고 질문에 답하면 True).
            재시도 소진 시 False 인 채로 END 에 도달할 수 있다(저신뢰 베스트에포트).
    """

    question: str
    history: list[dict]
    rewritten_query: str
    search_query: str
    documents: list[dict]
    generation: str
    retries: int
    is_fallback: bool
    documents_relevant: bool
    generation_grounded: bool

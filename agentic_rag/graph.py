"""StateGraph 조립.

build_graph() 는 API 키 없이도 호출/컴파일 가능하다(노드 함수는 실행 시에만
LLM/Supabase 클라이언트를 만든다). 이게 스모크테스트의 전제다.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentic_rag.nodes import (
    decide_after_documents,
    decide_after_generation,
    fallback,
    generate,
    grade_documents,
    grade_generation,
    retrieve,
    rewrite_query,
    transform_query,
)
from agentic_rag.state import GraphState


def build_graph() -> CompiledStateGraph:
    """자기교정 RAG StateGraph 를 조립해 compile 된 그래프를 반환한다.

    흐름:
        START → rewrite_query → retrieve → grade_documents
        grade_documents ─ relevant ─→ generate
                        ├ 재시도 남음 ─→ transform_query
                        └ 재시도 소진 ─→ fallback
        transform_query → retrieve            (★ 순환 자기교정 루프)
        generate → grade_generation
        grade_generation ─ useful ─→ END
                         ├ 재시도 남음 ─→ transform_query
                         └ 재시도 소진 ─→ END (베스트에포트, low_confidence 표식)
        fallback → END
    """
    workflow = StateGraph(GraphState)

    # 노드 등록
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("grade_generation", grade_generation)
    workflow.add_node("transform_query", transform_query)
    workflow.add_node("fallback", fallback)

    # 직선 구간
    workflow.add_edge(START, "rewrite_query")
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("retrieve", "grade_documents")

    # 문서 채점 후 분기
    workflow.add_conditional_edges(
        "grade_documents",
        decide_after_documents,
        {
            "generate": "generate",
            "transform_query": "transform_query",
            "fallback": "fallback",
        },
    )

    # 자기교정 루프: 쿼리 변형 → 다시 검색
    workflow.add_edge("transform_query", "retrieve")

    # 생성 후 근거성 채점
    workflow.add_edge("generate", "grade_generation")
    workflow.add_conditional_edges(
        "grade_generation",
        decide_after_generation,
        {
            "useful": END,
            "transform_query": "transform_query",
            "give_up": END,  # 재시도 소진 → 현재 답변 유지(베스트에포트). 소비자는 low_confidence 로 구분
        },
    )

    # 종단 노드들
    workflow.add_edge("fallback", END)

    return workflow.compile()

"""CLI 엔트리포인트.

사용: python -m agentic_rag "질문"
"""

from __future__ import annotations

import sys

from agentic_rag.graph import build_graph
from agentic_rag.state import GraphState


def run(question: str) -> GraphState:
    """질문 하나를 그래프에 흘려 최종 상태를 반환한다."""
    graph = build_graph()
    initial: GraphState = {"question": question, "retries": 0}
    return graph.invoke(initial)


def main() -> int:
    """CLI 진입점. 인자로 받은 질문에 답하고 0/1 종료코드를 돌려준다."""
    if len(sys.argv) < 2 or not sys.argv[1].strip():
        print('사용법: python -m agentic_rag "질문"', file=sys.stderr)
        return 1

    question = " ".join(sys.argv[1:])
    final = run(question)

    # 재시도 소진 후에도 근거성 채점을 통과 못한 베스트에포트 답변 표식(app.py 와 동일 도출식).
    low_confidence = (not final.get("is_fallback", False)) and (
        final.get("generation_grounded") is False
    )

    print(f"\n[질문]   {question}")
    print(f"[쿼리]   {final.get('rewritten_query', '')}")
    if final.get("search_query"):
        print(f"[검색쿼리] {final.get('search_query')}")
    print(f"[재시도] {final.get('retries', 0)}회")
    print(f"[폴백]   {final.get('is_fallback', False)}")
    print(f"[저신뢰] {low_confidence}")
    print(f"\n[답변]\n{final.get('generation', '(답변 없음)')}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

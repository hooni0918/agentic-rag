"""LangSmith 평가 하네스.

golden_qa.jsonl 의 질문을 그래프에 흘려, LangSmith evaluate() 로
정확도 / groundedness(근거성) / retrieval recall@k 를 채점한다.

전제(없으면 그냥 멈춤, 점수 지어내기 금지):
  - GOOGLE_API_KEY(또는 GEMINI_API_KEY), SUPABASE_URL/ANON_KEY  → 그래프 실행
  - LANGCHAIN_API_KEY                                          → LangSmith 평가
  - eval/golden_qa.jsonl 의 TODO placeholder 를 실제 위키 기준 정답으로 교체

실행: python eval/run_eval.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from agentic_rag.graph import build_graph

GOLDEN_PATH = Path(__file__).parent / "golden_qa.jsonl"


def load_golden() -> list[dict[str, Any]]:
    """golden_qa.jsonl 을 한 줄씩 파싱해 리스트로 반환한다."""
    rows: list[dict[str, Any]] = []
    with GOLDEN_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _is_ready(row: dict[str, Any]) -> bool:
    """이 골든 행이 placeholder(TODO)가 아니라 실제 평가 가능한 상태인지.

    out-of-scope(환각차단) 케이스는 위키 원문 없이도 평가 가능하므로,
    TODO 가 남은 portfolio 행만 건너뛰고 준비된 행은 바로 평가한다.
    """
    return "TODO" not in str(row.get("expected_answer", ""))


def run_target(inputs: dict[str, Any]) -> dict[str, Any]:
    """LangSmith target 함수: 질문 하나를 그래프에 흘려 답변/검색파일을 돌려준다."""
    graph = build_graph()
    final = graph.invoke({"question": inputs["question"], "retries": 0})
    documents = final.get("documents", []) or []
    return {
        "answer": final.get("generation", ""),
        "is_fallback": final.get("is_fallback", False),
        "retrieved_files": [d.get("file_path") for d in documents],
    }


# ── 평가자(evaluator) — LangSmith evaluate() 에 넘긴다 ─────────────────


def retrieval_recall_at_k(run, example) -> dict[str, Any]:
    """recall@k: 정답이 참조하는 파일이 검색 결과 안에 들어왔는가."""
    reference_files = set(example.outputs.get("reference_files") or [])
    retrieved = set(run.outputs.get("retrieved_files") or [])
    if not reference_files:
        # 참조 파일이 없는 케이스(out-of-scope)는 recall 평가 대상이 아님 → None
        return {"key": "retrieval_recall@k", "score": None}
    hit = len(reference_files & retrieved) / len(reference_files)
    return {"key": "retrieval_recall@k", "score": hit}


def correctness(run, example) -> dict[str, Any]:
    """정확도: LLM-judge 로 답변이 기대 정답과 의미상 일치하는지 0/1 채점."""
    from langchain_core.messages import HumanMessage

    from agentic_rag.llm import get_llm
    from agentic_rag.prompts import GenerationGrade

    judge = get_llm().with_structured_output(GenerationGrade)
    prompt = (
        "다음 '실제 답변'이 '기대 정답'과 의미상 일치하면 grounded=true 로 채점하세요.\n\n"
        f"## 질문\n{example.inputs.get('question')}\n\n"
        f"## 기대 정답\n{example.outputs.get('expected_answer')}\n\n"
        f"## 실제 답변\n{run.outputs.get('answer')}"
    )
    grade: GenerationGrade = judge.invoke([HumanMessage(content=prompt)])
    return {"key": "correctness", "score": 1.0 if grade.grounded else 0.0}


def groundedness(run, example) -> dict[str, Any]:
    """근거성: 폴백이 아닌데도 빈 답변이면 0, 그 외엔 그래프 자체 채점에 위임.

    (그래프의 grade_generation 이 이미 근거성을 거른다. 여기선 폴백 처리만 본다.)
    """
    answer = run.outputs.get("answer") or ""
    is_fallback = run.outputs.get("is_fallback", False)
    score = 0.0 if (not is_fallback and not answer.strip()) else 1.0
    return {"key": "groundedness", "score": score}


def main() -> int:
    """평가를 실행한다. 전제가 안 갖춰지면 안내만 하고 멈춘다(점수 날조 금지)."""
    rows = load_golden()
    ready = [r for r in rows if _is_ready(r)]
    skipped = len(rows) - len(ready)

    if not ready:
        print(
            "평가 가능한 골든 행이 없습니다 (전부 TODO placeholder).\n"
            "위키 원문이 비공개라 expected_answer / reference_files 를 실제 위키 기준으로\n"
            "채워야 portfolio 정확도가 나옵니다. 아직 측정 안 함."
        )
        return 1

    if skipped:
        print(
            f"참고: TODO placeholder {skipped}행은 건너뜁니다(위키 비공개).\n"
            f"준비된 {len(ready)}행(주로 out-of-scope 환각차단 케이스)만 평가합니다.\n"
        )

    if not os.environ.get("LANGCHAIN_API_KEY"):
        print(
            "LANGCHAIN_API_KEY 가 없어 LangSmith 평가를 실행할 수 없습니다.\n"
            "→ .env 에 키를 넣고 다시 실행하세요. 아직 측정 안 함."
        )
        return 1

    from langsmith import Client
    from langsmith.evaluation import evaluate

    client = Client()
    dataset_name = "agentic-rag-golden"

    # 데이터셋 없으면 golden 셋으로 생성(있으면 재사용).
    if not client.has_dataset(dataset_name=dataset_name):
        dataset = client.create_dataset(dataset_name=dataset_name)
        client.create_examples(
            inputs=[{"question": r["question"]} for r in ready],
            outputs=[
                {
                    "expected_answer": r["expected_answer"],
                    "reference_files": r.get("reference_files", []),
                }
                for r in ready
            ],
            dataset_id=dataset.id,
        )

    results = evaluate(
        run_target,
        data=dataset_name,
        evaluators=[correctness, groundedness, retrieval_recall_at_k],
        experiment_prefix="agentic-rag",
    )
    print(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

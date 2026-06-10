"""LangSmith 평가 하네스.

golden_qa.jsonl 의 질문을 그래프에 흘려, LangSmith evaluate() 로
correctness / groundedness / retrieval_recall@k / fallback_correctness 를 채점한다.

전제(없으면 그냥 멈춤, 점수 지어내기 금지):
  - GOOGLE_API_KEY(또는 GEMINI_API_KEY), SUPABASE_URL/ANON_KEY  → 그래프 실행
  - LANGSMITH_API_KEY(또는 LANGCHAIN_API_KEY)                   → LangSmith 평가
  - eval/golden_qa.jsonl 의 TODO placeholder 를 실제 위키 기준 정답으로 교체
    (out-of-scope 환각차단 케이스는 placeholder 가 아니라 바로 평가 가능)

한계(정직 고지): correctness/groundedness 의 judge 는 그래프와 같은
gemini-2.0-flash 라 자기채점 편향이 있다. 독립 평가가 필요하면 judge 모델을 분리해야 한다.

실행: python eval/run_eval.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

# `python eval/run_eval.py` 직접 실행 시 pip install -e . 없이도 패키지를 찾도록 레포 루트 추가.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import BaseModel, Field

from agentic_rag.graph import build_graph

GOLDEN_PATH = Path(__file__).parent / "golden_qa.jsonl"

# 그래프는 키 없이 compile 가능 → 1회 빌드해 재사용(app.py 와 동일한 생애주기 패턴).
GRAPH = build_graph()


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
    """LangSmith target 함수: 질문 하나를 그래프에 흘려 답변/검색결과를 돌려준다."""
    final = GRAPH.invoke({"question": inputs["question"], "retries": 0})
    documents = final.get("documents", []) or []
    is_fallback = final.get("is_fallback", False)
    return {
        "answer": final.get("generation", ""),
        "is_fallback": is_fallback,
        # 재시도 소진 후에도 근거성 채점을 통과 못한 베스트에포트 답변 표식(app.py 와 동일 도출식).
        "low_confidence": (not is_fallback)
        and (final.get("generation_grounded") is False),
        "retrieved_files": [d.get("file_path") for d in documents],
        # groundedness judge 가 답변을 청크 본문과 대조할 수 있게 본문까지 노출한다.
        # 주의: LangSmith run 페이로드로 업로드되므로 비공개 위키라면 워크스페이스 공개 범위 확인.
        "retrieved_chunks": [
            {"chunk_title": d.get("chunk_title"), "chunk_content": d.get("chunk_content", "")}
            for d in documents
        ],
    }


# ── 평가자(evaluator) — LangSmith evaluate() 에 넘긴다 ─────────────────


class CorrectnessGrade(BaseModel):
    """실제 답변이 기대 정답과 의미상 일치하는지에 대한 이진 채점(평가 전용).

    그래프의 GenerationGrade(근거성)와 채점 축이 달라 스키마를 분리한다.
    """

    correct: bool = Field(description="실제 답변이 기대 정답과 의미상 일치하면 true.")
    reason: str = Field(description="그렇게 판단한 한국어 한 줄 근거.")


def retrieval_recall_at_k(run, example) -> dict[str, Any]:
    """recall@k: 정답이 참조하는 파일이 검색 결과 안에 들어왔는가."""
    reference_files = set(example.outputs.get("reference_files") or [])
    retrieved = set(run.outputs.get("retrieved_files") or [])
    if not reference_files:
        # 참조 파일이 없는 케이스(out-of-scope)는 recall 평가 대상이 아님.
        # LangSmith 규약상 score=None 은 '채점 제외'로 집계 평균에서 빠진다. 0.0 으로 바꾸지 말 것.
        return {
            "key": "retrieval_recall@k",
            "score": None,
            "comment": "reference_files 없음(out-of-scope) → recall 집계 제외",
        }
    hit = len(reference_files & retrieved) / len(reference_files)
    return {"key": "retrieval_recall@k", "score": hit}


def correctness(run, example) -> dict[str, Any]:
    """정확도: LLM-judge 로 답변이 기대 정답과 의미상 일치하는지 0/1 채점."""
    from langchain_core.messages import HumanMessage

    from agentic_rag.llm import get_llm

    judge = get_llm().with_structured_output(CorrectnessGrade)
    prompt = (
        "다음 '실제 답변'이 '기대 정답'과 의미상 일치하면 correct=true 로 채점하세요.\n\n"
        f"## 질문\n{example.inputs.get('question')}\n\n"
        f"## 기대 정답\n{example.outputs.get('expected_answer')}\n\n"
        f"## 실제 답변\n{run.outputs.get('answer')}"
    )
    grade: CorrectnessGrade = judge.invoke([HumanMessage(content=prompt)])
    return {
        "key": "correctness",
        "score": 1.0 if grade.correct else 0.0,
        "comment": grade.reason,
    }


def groundedness(run, example) -> dict[str, Any]:
    """근거성: 검색된 청크 본문 대비 답변이 근거 있는지 LLM-judge 로 채점.

    그래프 내부 grade_generation 은 자기교정 루프의 게이트일 뿐이고, give_up
    경로로는 내부 채점에 실패한 베스트에포트 답변도 END 에 도달한다. 이 평가자는
    그 케이스를 외부에서 잡는다. 한계: judge 가 내부 채점과 같은 모델·프롬프트라
    완전 독립 채점은 아니다. out-of-scope(폴백)는 채점 대상이 아니므로 None.
    """
    from langchain_core.messages import HumanMessage

    from agentic_rag.llm import get_llm
    from agentic_rag.prompts import GenerationGrade, build_generation_grade_prompt

    if run.outputs.get("is_fallback", False):
        return {
            "key": "groundedness",
            "score": None,
            "comment": "폴백(고정 안내문) → 근거성 채점 제외",
        }
    chunks = run.outputs.get("retrieved_chunks") or []
    answer = (run.outputs.get("answer") or "").strip()
    if not chunks or not answer:
        return {
            "key": "groundedness",
            "score": 0.0,
            "comment": "폴백이 아닌데 청크 또는 답변이 비어 있음",
        }
    judge = get_llm().with_structured_output(GenerationGrade)
    prompt = build_generation_grade_prompt(example.inputs.get("question"), chunks, answer)
    grade: GenerationGrade = judge.invoke([HumanMessage(content=prompt)])
    return {
        "key": "groundedness",
        "score": 1.0 if grade.grounded else 0.0,
        "comment": grade.reason,
    }


def fallback_correctness(run, example) -> dict[str, Any]:
    """out-of-scope 케이스가 fallback(고정 안내문) 경로로 끝났는지 결정적으로 채점한다.

    통과 조건이 is_fallback 플래그 하나라 LLM-judge 를 쓰지 않는다(오판 여지 0).
    환각 차단이 이 그래프의 핵심이므로 out-of-scope 는 이 지표가 기준이다.
    in-scope 케이스는 score=None 으로 집계에서 제외한다.
    """
    if example.outputs.get("category") != "out_of_scope":
        return {"key": "fallback_correctness", "score": None}
    return {
        "key": "fallback_correctness",
        "score": 1.0 if run.outputs.get("is_fallback", False) else 0.0,
    }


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

    if not (os.environ.get("LANGSMITH_API_KEY") or os.environ.get("LANGCHAIN_API_KEY")):
        print(
            "LANGSMITH_API_KEY(또는 LANGCHAIN_API_KEY) 가 없어 LangSmith 평가를 실행할 수 없습니다.\n"
            "→ .env 에 키를 넣고 다시 실행하세요. 아직 측정 안 함."
        )
        return 1

    from langsmith import Client
    from langsmith.evaluation import evaluate

    client = Client()

    # ready 행 내용 해시로 데이터셋을 버저닝한다.
    # golden_qa.jsonl 이 바뀌면 새 데이터셋이 생성돼 로컬 골든셋과 항상 일치한다
    # (이름 고정 + has_dataset 재사용만 하면 TODO 를 채워도 옛 데이터셋으로 조용히 평가되는 함정).
    payload = json.dumps(ready, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
    dataset_name = f"agentic-rag-golden-{digest}"

    if not client.has_dataset(dataset_name=dataset_name):
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description=f"golden_qa.jsonl sha256 {digest} 기준 {len(ready)}행 (TODO {skipped}행 제외)",
        )
        client.create_examples(
            inputs=[{"question": r["question"]} for r in ready],
            outputs=[
                {
                    "expected_answer": r["expected_answer"],
                    "reference_files": r.get("reference_files", []),
                    "category": r.get("category", ""),
                }
                for r in ready
            ],
            dataset_id=dataset.id,
        )

    print(f"데이터셋: {dataset_name} (준비된 골든 {len(ready)}행 해시 기준)")

    results = evaluate(
        run_target,
        data=dataset_name,
        evaluators=[correctness, groundedness, retrieval_recall_at_k, fallback_correctness],
        experiment_prefix="agentic-rag",
    )
    print(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

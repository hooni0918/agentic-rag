# agentic-rag

[mino-qa](https://github.com/hooni0918/mino-qa) 에서 손으로 짠 "직선" RAG 파이프라인(재작성 → 임베딩 → 검색 → 분기 → 생성)을 LangGraph `StateGraph` 로 다시 표현하고, 직선 파이프라인이 못 하던 걸 더했다: 검색 결과와 생성물을 LLM 이 채점하고, 부족하면 쿼리를 고쳐 다시 검색하는 **순환 자기교정 루프**(Corrective/Self-RAG) + LangSmith 트레이싱·평가. 인제스트나 재임베딩은 하지 않는다. mino-qa 가 이미 적재한 **같은 Supabase `wiki_chunks` 테이블 / `match_documents` RPC / 768차원 데이터를 그대로 재사용**한다.

mino-qa 는 프레임워크 없이 직접 구현해 RAG 의 원리를 익힌 결과물이고, 이 레포는 그 흐름을 LangGraph/LangChain/LangSmith 로 재구현하면서 자기교정 루프를 얹은 버전이다.

## 그래프

```mermaid
flowchart TD
    START([START]) --> RW[rewrite_query]
    RW --> RT[retrieve]
    RT --> GD[grade_documents]
    GD -->|관련 있음| GEN[generate]
    GD -->|관련 없음 · 재시도 남음| TQ[transform_query]
    GD -->|관련 없음 · 재시도 소진| FB[fallback]
    TQ --> RT
    GEN --> GG[grade_generation]
    GG -->|근거 있고 질문에 답함| END([END])
    GG -->|환각·불충분 · 재시도 남음| TQ
    GG -->|재시도 소진| END
    FB --> END
```

- `transform_query → retrieve` 가 자기교정 루프다.
- `MAX_RETRIES`(기본 2)로 루프 종료를 보장한다.
- 채점 노드(`grade_documents`, `grade_generation`)는 `llm.with_structured_output(Pydantic)` 로 yes/no + 근거를 받는다.
- 관련 문서가 0개로 끝나면 `fallback` 노드가 mino-qa 와 같은 고정 안내문을 반환한다(LLM 호출 없음 = 환각 차단).

## mino-qa(직선) ↔ agentic-rag(LangGraph) 매핑

| mino-qa (직접 구현, 직선) | agentic-rag (LangGraph, 에이전트) |
| --- | --- |
| `rewriteQuery(history, query)` | `rewrite_query` 노드 |
| `embedQuery()` + `searchSimilarChunks()` | `retrieve` 노드 (같은 `match_documents` RPC, 768 slice) |
| (없음) | `grade_documents` 노드 — 검색 결과 관련성 채점 |
| `if chunks.length === 0` → 고정 안내문 | `fallback` 노드 (그래프 종단) |
| `generateAnswer()` | `generate` 노드 |
| (없음) | `grade_generation` 노드 — 답변 근거성 채점 |
| (없음, 직선) | `transform_query → retrieve` 자기교정 루프 (Corrective/Self-RAG) |
| 평가 없음 (튜닝 상수 = 매직넘버) | LangSmith 트레이싱 + 골든셋 평가 (`eval/`) |
| 직접 `if`/`await` 글루 | `StateGraph` 노드·엣지 선언 |

상수도 mino-qa 와 맞췄다: 임베딩 `gemini-embedding-001` → 앞 768 slice, LLM `gemini-2.0-flash`, `match_threshold=0.45`, `match_count(TOP_K)=5`.

## 실행법

```bash
# 1) 환경변수
cp .env.example .env
#   GOOGLE_API_KEY(또는 GEMINI_API_KEY), SUPABASE_URL, SUPABASE_ANON_KEY 를 채운다.
#   Supabase 는 mino-qa 가 wiki_chunks 를 적재한 그 프로젝트여야 한다.

# 2) 설치 (가상환경 권장)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
#   또는: pip install -e .            (FastAPI 까지면 pip install -e ".[server]")

# 3) CLI
python -m agentic_rag "이지훈은 어떤 개발자인가요?"

# 4) (선택) FastAPI
uvicorn app:app --reload
#   POST /chat {"question": "..."} → {answer, is_fallback, retries, rewritten_query}

# 5) (선택) LangSmith 평가
#   eval/golden_qa.jsonl 의 TODO 를 실제 위키 기준 정답으로 채우고,
#   .env 에 LANGCHAIN_API_KEY 를 넣은 뒤:
python eval/run_eval.py
```

`build_graph()` 는 API 키 없이도 import·compile 된다(클라이언트는 노드 실행 시 lazy 생성). 그래프 구조만 확인하려면 키 없이 다음으로 충분하다.

```python
from agentic_rag import build_graph
graph = build_graph()  # 키 없이 컴파일됨
print(graph.get_graph().draw_mermaid())
```

## 정직 노트

- mino-qa 가 적재한 **같은 `wiki_chunks` 데이터에 의존**한다. 이 레포는 인제스트/재임베딩을 하지 않으므로, 데이터가 비어 있으면 검색 결과가 없고 `fallback` 으로 빠진다.
- 임베딩 공간 호환을 위해 mino-qa 와 **똑같이 768차원으로 slice** 한다(서버측 `output_dimensionality` 대신 직접 slice). 다르게 자르면 같은 공간이 아니게 된다.
- **골든셋·평가 점수는 아직 측정하지 않았다.** `eval/golden_qa.jsonl` 은 placeholder 다(위키 원문이 비공개라 정답을 못 채웠다). 정확도/recall@k/groundedness 수치는 실제 정답과 키·데이터를 갖춘 뒤에야 나온다.
- 자기교정 루프와 채점이 답변 품질을 올리는지는 위 평가를 돌려봐야 안다. 지금은 구조만 갖춘 상태다.

# agentic-rag

[mino-qa](https://github.com/hooni0918/mino-qa) 에서 손으로 짠 "직선" RAG 파이프라인(재작성 → 임베딩 → 검색 → 분기 → 생성)을 LangGraph `StateGraph` 로 다시 표현하고, 직선 파이프라인이 못 하던 걸 더했다: 검색 결과와 생성물을 LLM 이 채점하고, 부족하면 쿼리를 고쳐 다시 검색하는 **순환 자기교정 루프**(CRAG 계열의 재검색 + Self-RAG 계열의 답변 자기채점) + LangSmith 트레이싱·평가. 인제스트나 재임베딩은 하지 않는다. mino-qa 가 이미 적재한 **같은 Supabase `wiki_chunks` 테이블 / `match_documents` RPC / 768차원 데이터를 그대로 재사용**한다.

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
    GG -->|재시도 소진 · 저신뢰 표식| END
    FB --> END
```

- `transform_query → retrieve` 가 자기교정 루프다.
- 루프는 두 계열의 결합이다. `grade_documents` 실패 후 `transform_query` → `retrieve` 재검색은 Corrective RAG(CRAG, Yan et al. 2024)의 retrieval evaluator 계열이고, `generate` 후 `grade_generation` 의 근거성 자기채점은 Self-RAG(Asai et al. 2023)의 reflection 계열이다.
- `MAX_RETRIES`(기본 2)로 루프 종료를 보장한다. 문서 무관련/근거성 탈락 두 탈락 경로가 이 예산을 공유한다(`transform_query` 에서만 증가).
- `transform_query` 의 결과는 검색 전용 `search_query` 로만 쓴다. 키워드 보강된 검색 최적화 문자열이라 생성 프롬프트에는 넣지 않고, 생성·채점의 질문 기준은 히스토리 독립화된 `rewritten_query` 로 고정한다.
- 채점 노드(`grade_documents`, `grade_generation`)는 `llm.with_structured_output(Pydantic)` 로 yes/no + 근거를 받는다. 파싱 실패 시엔 fail-open 으로 통과시키되 warning 로그를 남긴다(채점기는 부가 안전장치라, 채점기 장애가 답변 실패로 번지지 않게).
- 단순화: `grade_documents` 는 CRAG 원형의 문서별(per-document) 채점·필터링이 아니라 top-5 를 한 프롬프트에 묶어 yes/no 1회로 채점한다(호출 1회, 무료 티어 RPM 절약). 무관 문서가 컨텍스트에 섞여 들어갈 수 있는 트레이드오프가 있고, 문서별 채점·필터링은 평가 점수로 기준선을 잡은 뒤의 개선 항목이다.
- 검색이 0건이거나 채점이 끝내 '관련 없음'으로 끝나면(재시도 소진 후) `fallback` 노드가 mino-qa 와 같은 고정 안내문을 반환한다(LLM 호출 없음 = 환각 차단). 검색이 5건을 돌려줘도 채점이 무관 판정이면 이 경로로 간다.
- 재시도 소진 시(give_up) 마지막 답변을 버리지 않고 그대로 반환하되 `low_confidence=True` 로 표식한다. 증거가 0개인 거절은 fallback 이 담당하고, "증거는 있는데 채점을 통과 못한" 답변은 폐기 대신 표식으로 판단을 호출자에게 위임하는 정책이다.

## mino-qa(직선) ↔ agentic-rag(LangGraph) 매핑

| mino-qa (직접 구현, 직선) | agentic-rag (LangGraph, 에이전트) |
| --- | --- |
| `rewriteQuery(history, query)` | `rewrite_query` 노드. `extractRecentTurns`(최근 4턴 쌍 추출)까지 미러했고, 히스토리가 비면 mino-qa 와 동일하게 LLM 호출 없이 원문 통과 |
| `embedQuery()` + `searchSimilarChunks()` | `retrieve` 노드 (같은 `match_documents` RPC, 768 slice) |
| (없음) | `grade_documents` 노드 — 검색 결과 관련성 채점 (CRAG 계열) |
| `if chunks.length === 0` → 고정 안내문 | `fallback` 노드 (그래프 종단) |
| `generateAnswer()` | `generate` 노드 |
| (없음) | `grade_generation` 노드 — 답변 근거성 채점 (Self-RAG 계열) |
| (없음, 직선) | `transform_query → retrieve` 자기교정 루프 (CRAG 계열) |
| 평가 없음 (튜닝 상수 = 매직넘버) | LangSmith 트레이싱 + 골든셋 평가 (`eval/`) |
| 직접 `if`/`await` 글루 | `StateGraph` 노드·엣지 선언 |

상수도 mino-qa 와 맞췄다: 임베딩 `gemini-embedding-001` → 앞 768 slice, LLM `gemini-2.0-flash`, `match_threshold=0.45`, `match_count(TOP_K)=5`.

## 실행법

```bash
# 1) 환경변수
cp .env.example .env
#   GOOGLE_API_KEY(또는 GEMINI_API_KEY), SUPABASE_URL, SUPABASE_ANON_KEY 를 채운다.
#   Supabase 는 mino-qa 가 wiki_chunks 를 적재한 그 프로젝트여야 한다.
#   LangSmith 트레이싱은 LANGCHAIN_TRACING_V2=true(.env.example 기본 포함)에
#   LANGCHAIN_API_KEY 만 채우면 켜진다. 없으면 트레이싱 없이 그래프만 동작.

# 2) 설치 (가상환경 권장)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
#   또는: pip install -e .            (FastAPI 까지면 pip install -e ".[server]")

# 3) CLI
python -m agentic_rag "이지훈은 어떤 개발자인가요?"

# 4) (선택) FastAPI
uvicorn app:app --reload
#   POST /chat {"question": "...", "history": [{"role": "user", "content": "..."}, ...]}
#   → {answer, is_fallback, low_confidence, retries, rewritten_query, search_query}
#   history 는 선택(생략 시 단일턴). 멀티턴이면 rewrite_query 가 최근 4턴으로 질문을 독립화한다.

# 5) (선택) LangSmith 평가
#   .env 에 LANGSMITH_API_KEY(또는 LANGCHAIN_API_KEY) 를 넣고:
python eval/run_eval.py
#   out-of-scope(환각차단) 골든 4건은 위키 원문 없이 바로 평가된다.
#   portfolio 골든 3건은 eval/golden_qa.jsonl 의 TODO 를 실제 위키 기준 정답으로
#   채워야 평가에 포함된다(그 전까진 자동 스킵).
```

CLI 출력 형식 (실제 실행 캡처 아님 — `agentic_rag/cli.py` 의 출력 포맷):

```
[질문]   <입력 질문>
[쿼리]   <rewrite_query 가 만든 독립 질문>
[검색쿼리] <transform_query 가 만든 검색 변형 (루프를 돌았을 때만)>
[재시도] N회
[폴백]   True|False
[저신뢰] True|False

[답변]
<생성 답변 또는 고정 안내문>
```

`build_graph()` 는 API 키 없이도 import·compile 된다(클라이언트는 노드 실행 시 lazy 생성). 그래프 구조만 확인하려면 키 없이 다음으로 충분하다.

```python
from agentic_rag import build_graph
graph = build_graph()  # 키 없이 컴파일됨
print(graph.get_graph().draw_mermaid())
```

## 평가 지표 (측정 예정)

`eval/run_eval.py` 가 정의하는 지표. 측정 전 수치는 적지 않는다(아래 정직 노트).

| 지표 | 측정 방식 | 값 |
| --- | --- | --- |
| `fallback_correctness` | out-of-scope 질문이 fallback(고정 안내문) 경로로 끝났는지 결정적 채점(LLM-judge 없음) | 측정 예정 |
| `correctness` | LLM-judge 가 기대 정답과 의미상 일치 여부를 0/1 채점 | 측정 예정 |
| `groundedness` | 검색된 청크 본문 대비 답변 근거성을 LLM-judge 로 0/1 채점 (폴백은 N/A) | 측정 예정 |
| `retrieval_recall@k` | 기대 정답의 reference_files 가 top-5 검색 결과에 포함된 비율 (out-of-scope 는 N/A) | 측정 예정 |

측정 절차: 키를 채우고 `python eval/run_eval.py`. out-of-scope 4건은 즉시, portfolio 3건은 골든셋 TODO 를 채운 뒤. 미측정 사유는 정직 노트 참조.

## 정직 노트

- mino-qa 가 적재한 **같은 `wiki_chunks` 데이터에 의존**한다. 이 레포는 인제스트/재임베딩을 하지 않으므로, 데이터가 비어 있으면 검색 결과가 없고 `fallback` 으로 빠진다.
- 임베딩 공간 호환을 위해 mino-qa 와 **똑같이 768차원으로 slice** 한다(서버측 `output_dimensionality` 대신 직접 slice). 다르게 자르면 같은 공간이 아니게 된다. 임베딩 SDK 는 지원 종료된 `google-generativeai` 대신 후속 `google-genai` 를 쓰는데, 클라이언트 라이브러리만 다를 뿐 같은 `embedContent` 엔드포인트·같은 모델 호출이라 임베딩 공간은 동일하다.
- **골든셋·평가 점수는 아직 측정하지 않았다.** out-of-scope(환각차단) 4건은 키만 있으면 바로 측정 가능하고, portfolio 3건은 `eval/golden_qa.jsonl` 의 TODO placeholder 를 실제 위키 기준 정답으로 채워야 한다(위키 원문이 비공개라 아직 못 채웠다).
- 자기교정 루프와 채점이 답변 품질을 올리는지는 위 평가를 돌려봐야 안다. 지금은 구조만 갖춘 상태다.
- `correctness`/`groundedness` 의 judge 는 그래프와 같은 `gemini-2.0-flash` 라 자기채점 편향 한계가 있다. 독립 평가가 필요하면 judge 모델을 분리해야 한다.
- 트레이싱·평가를 켜면 검색된 위키 청크 본문이 LangSmith 프로젝트에 업로드된다. 비공개 위키라면 워크스페이스 공개 범위에 주의해야 한다.

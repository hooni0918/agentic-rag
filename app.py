"""얇은 FastAPI 서버 (선택).

실행: uvicorn app:app --reload
의존성: pip install -e ".[server]" (또는 fastapi/uvicorn 직접 설치)

그래프/CLI 만 쓸 거면 이 파일은 없어도 된다.
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from agentic_rag.graph import build_graph

app = FastAPI(title="agentic-rag", version="0.1.0")

# 그래프는 키 없이 compile 가능 → 서버 기동 시 1회 빌드해 재사용.
_graph = build_graph()


class ChatRequest(BaseModel):
    """POST /chat 요청 바디."""

    question: str
    # 멀티턴 히스토리(선택). 각 항목: {"role": "user"|"assistant", "content": str}.
    # mino-qa /api/chat 의 history 와 같은 형태. 비어 있으면 단일턴.
    history: list[dict] = []


class ChatResponse(BaseModel):
    """POST /chat 응답 바디."""

    answer: str
    is_fallback: bool
    # 재시도 소진 후에도 근거성 채점(grade_generation)을 통과하지 못한
    # 베스트에포트 답변 여부. 폐기 대신 표식으로 판단을 호출자에게 위임한다.
    low_confidence: bool
    retries: int
    rewritten_query: str
    # transform_query 가 만든 검색 전용 쿼리(자기교정 루프를 돌았을 때만 비어 있지 않음).
    search_query: str


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    """질문 하나를 자기교정 RAG 그래프에 흘려 답변을 반환한다."""
    final = _graph.invoke(
        {"question": req.question, "history": req.history, "retries": 0}
    )
    # generate 후 fallback 으로 끝난 경로엔 stale generation_grounded=False 가
    # 남을 수 있으므로 is_fallback 가드를 먼저 건다.
    low_confidence = (not final.get("is_fallback", False)) and (
        final.get("generation_grounded") is False
    )
    return ChatResponse(
        answer=final.get("generation", ""),
        is_fallback=final.get("is_fallback", False),
        low_confidence=low_confidence,
        retries=final.get("retries", 0),
        rewritten_query=final.get("rewritten_query", req.question),
        search_query=final.get("search_query", ""),
    )

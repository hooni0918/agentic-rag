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


class ChatResponse(BaseModel):
    """POST /chat 응답 바디."""

    answer: str
    is_fallback: bool
    retries: int
    rewritten_query: str


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    """질문 하나를 자기교정 RAG 그래프에 흘려 답변을 반환한다."""
    final = _graph.invoke({"question": req.question, "retries": 0})
    return ChatResponse(
        answer=final.get("generation", ""),
        is_fallback=final.get("is_fallback", False),
        retries=final.get("retries", 0),
        rewritten_query=final.get("rewritten_query", req.question),
    )

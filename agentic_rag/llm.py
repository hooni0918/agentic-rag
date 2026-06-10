"""Gemini Flash LLM 핸들.

ChatGoogleGenerativeAI(gemini-2.0-flash) 를 lazy 로 만든다.
재작성·생성·채점 모두 같은 모델을 쓴다(mino-qa 와 동일).
"""

from __future__ import annotations

from langchain_google_genai import ChatGoogleGenerativeAI

from agentic_rag.config import LLM_MODEL, read_google_api_key


def get_llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """ChatGoogleGenerativeAI 인스턴스를 lazy 로 생성한다.

    Args:
        temperature: 샘플링 온도. 채점·재작성은 0.0(결정적), 생성도 기본 0.0.

    Returns:
        설정된 ChatGoogleGenerativeAI.
    """
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        temperature=temperature,
        google_api_key=read_google_api_key(),
    )

"""쿼리 임베딩.

mino-qa 의 embedQuery + embeddingDimension.ts 를 그대로 미러한다:
gemini-embedding-001 로 임베딩한 뒤 앞 768차원만 잘라(toEmbeddingDim) 쓴다.

왜 서버측 output_dimensionality 대신 직접 slice 인가:
gemini-embedding-001 은 Matryoshka(MRL)로 학습돼 앞 N차원만 잘라도 유효하고,
match_documents 는 cosine 거리(vector_cosine_ops)라 크기에 불변이므로 재정규화가 필요 없다.
mino-qa 가 적재한 벡터와 정확히 같은 방식이어야 같은 임베딩 공간에 놓인다.

SDK 는 google-genai 를 쓴다(google-generativeai 는 2025-11-30 지원 종료).
클라이언트 라이브러리만 바뀔 뿐 같은 embedContent 엔드포인트·같은 모델 호출이라
mino-qa 가 적재한 벡터와 같은 임베딩 공간이 유지된다.
"""

from __future__ import annotations

from google import genai
from google.genai import types

from agentic_rag.config import EMBEDDING_DIM, EMBEDDING_MODEL, read_google_api_key


def to_embedding_dim(values: list[float]) -> list[float]:
    """임베딩 벡터를 EMBEDDING_DIM(768)차원으로 잘라 반환한다(MRL 앞 slice)."""
    return values[:EMBEDDING_DIM]


def embed_query(text: str) -> list[float]:
    """쿼리 텍스트를 gemini-embedding-001 로 임베딩 후 768차원으로 잘라 반환한다.

    task_type 은 RETRIEVAL_QUERY(쿼리용). 문서는 mino-qa 인제스트가 이미
    RETRIEVAL_DOCUMENT 로 적재해 둔 것을 재사용하므로 여기선 쿼리만 다룬다.

    Args:
        text: 임베딩할 쿼리 문자열(보통 재작성된 쿼리).

    Returns:
        768차원 float 리스트.
    """
    client = genai.Client(api_key=read_google_api_key())
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    # google-genai 의 embed_content 는 EmbedContentResponse 를 반환하고 embeddings[0].values 가 벡터다.
    return to_embedding_dim(result.embeddings[0].values)

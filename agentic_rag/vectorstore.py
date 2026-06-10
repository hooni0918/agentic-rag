"""Supabase 벡터 검색 래퍼.

mino-qa 와 같은 wiki_chunks 테이블 / match_documents RPC 를 그대로 호출한다.
클라이언트는 import 시점이 아니라 호출 시점에 lazy 로 만든다.
"""

from __future__ import annotations

from supabase import Client, create_client

from agentic_rag.config import MATCH_THRESHOLD, TOP_K, read_supabase_config


def _client() -> Client:
    """Supabase 클라이언트를 lazy 로 생성한다(키는 호출 시점에 읽음)."""
    url, key = read_supabase_config()
    return create_client(url, key)


def match_documents(
    query_embedding: list[float],
    match_threshold: float = MATCH_THRESHOLD,
    match_count: int = TOP_K,
) -> list[dict]:
    """match_documents RPC 로 cosine similarity 상위 청크를 검색한다.

    mino-qa searchSimilarChunks 와 동일한 파라미터·반환 형태.
    RPC 오류 시 빈 리스트를 반환해 graceful degradation(→ fallback 노드로 흐름).

    Args:
        query_embedding: 768차원 쿼리 임베딩.
        match_threshold: 유사도 하한(기본 0.45).
        match_count: 최대 반환 개수(기본 TOP_K=5).

    Returns:
        청크 dict 리스트. 각 dict: id / file_path / chunk_title / chunk_content / similarity.
    """
    try:
        response = (
            _client()
            .rpc(
                "match_documents",
                {
                    "query_embedding": query_embedding,
                    "match_threshold": match_threshold,
                    "match_count": match_count,
                },
            )
            .execute()
        )
        return response.data or []
    except Exception as err:  # noqa: BLE001 - 검색 실패는 fallback 으로 흡수
        print(f"[agentic-rag] match_documents 실패: {err}")
        return []

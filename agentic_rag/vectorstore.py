"""Supabase 벡터 검색 래퍼.

mino-qa 와 같은 wiki_chunks 테이블 / match_documents RPC 를 그대로 호출한다.
클라이언트는 import 시점이 아니라 호출 시점에 lazy 로 만든다.
"""

from __future__ import annotations

import logging

from supabase import Client, create_client

from agentic_rag.config import MATCH_THRESHOLD, TOP_K, read_supabase_config

logger = logging.getLogger(__name__)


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
    RPC/네트워크 오류 시 빈 리스트를 반환해 fallback 으로 흐르고(graceful degradation),
    설정 누락(SUPABASE_URL/ANON_KEY)은 RuntimeError 로 그대로 전파한다.
    운영 설정 오류를 '검색 결과 없음'으로 위장하지 않기 위해서다
    (embed_query 의 키 누락 동작과 일관).

    Args:
        query_embedding: 768차원 쿼리 임베딩.
        match_threshold: 유사도 하한(기본 0.45).
        match_count: 최대 반환 개수(기본 TOP_K=5).

    Returns:
        청크 dict 리스트. 각 dict: id / file_path / chunk_title / chunk_content / similarity.
    """
    # 설정 누락 RuntimeError 는 try 밖에서 그대로 전파한다(운영 오류를 조용히 삼키지 않는다).
    client = _client()
    try:
        response = client.rpc(
            "match_documents",
            {
                "query_embedding": query_embedding,
                "match_threshold": match_threshold,
                "match_count": match_count,
            },
        ).execute()
        return response.data or []
    except Exception as err:  # noqa: BLE001 - 검색 실패는 fallback 으로 흡수
        logger.error("match_documents RPC 실패: %s", err)
        return []

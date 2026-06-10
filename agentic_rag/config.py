"""설정과 환경변수 지연 로딩.

import 시점에는 어떤 키도 요구하지 않는다. 모델/벡터스토어 클라이언트를
실제로 만드는 노드 실행 시점에 read_* 함수로 환경변수를 읽는다.
덕분에 build_graph() 는 키 없이도 import·compile 된다(스모크테스트 전제).
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

# .env 가 있으면 로드(없어도 무해). 실제 키 검증은 하지 않는다.
load_dotenv()

# ── 모델 / 검색 상수 (mino-qa 와 동일하게 맞춤) ──────────────────────
EMBEDDING_MODEL = "gemini-embedding-001"  # 네이티브 3072차원 → 앞 768 slice
LLM_MODEL = "gemini-2.0-flash"            # 재작성/생성/채점 공용
EMBEDDING_DIM = 768                       # wiki_chunks.embedding VECTOR(768)
MATCH_THRESHOLD = 0.45                    # searchSimilarChunks 와 동일
TOP_K = 5                                 # match_count = TOP_K
MAX_RETRIES = 2                           # 자기교정 루프 상한. 문서 무관련/근거성 탈락 두 경로가 공유하는 합산 예산(종료 보장)


def read_google_api_key() -> str:
    """Gemini API 키를 읽는다. GOOGLE_API_KEY 우선, 없으면 GEMINI_API_KEY.

    Raises:
        RuntimeError: 둘 다 없을 때.
    """
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(
            "GOOGLE_API_KEY 또는 GEMINI_API_KEY 가 필요합니다. .env 를 확인하세요."
        )
    return key


def read_supabase_config() -> tuple[str, str]:
    """Supabase URL 과 anon 키를 읽어 (url, key) 로 반환한다.

    Raises:
        RuntimeError: 둘 중 하나라도 없을 때.
    """
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_ANON_KEY")
    if not url or not key:
        raise RuntimeError(
            "SUPABASE_URL 과 SUPABASE_ANON_KEY 가 필요합니다. .env 를 확인하세요."
        )
    return url, key

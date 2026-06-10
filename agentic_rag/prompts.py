"""프롬프트와 채점 스키마.

mino-qa 의 buildRewritePrompt / buildPrompt(SYSTEM_INSTRUCTION) / OUT_OF_SCOPE_MESSAGE 를
그대로 미러하고, 직선 파이프라인엔 없던 문서/생성 채점 프롬프트를 추가한다.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

# ── 채점 스키마 (with_structured_output 용) ───────────────────────────


class DocumentRelevanceGrade(BaseModel):
    """검색된 문서가 질문에 관련 있는지에 대한 이진 채점."""

    relevant: bool = Field(description="문서가 질문에 답하는 데 관련이 있으면 true.")
    reason: str = Field(description="그렇게 판단한 한국어 한 줄 근거.")


class GenerationGrade(BaseModel):
    """생성된 답변이 근거 있고 질문에 답하는지에 대한 이진 채점."""

    grounded: bool = Field(
        description="답변이 제공된 Wiki 컨텍스트에만 근거하고(환각 없음) 질문에 충분히 답하면 true."
    )
    reason: str = Field(description="그렇게 판단한 한국어 한 줄 근거.")


# ── out-of-scope 고정 안내문 (mino-qa OUT_OF_SCOPE_MESSAGE 와 동일) ────

OUT_OF_SCOPE_MESSAGE = (
    "관련 정보를 찾을 수 없습니다. 다른 방식으로 질문해보시거나, "
    "이지훈의 포트폴리오와 관련된 질문을 해주세요."
)


# ── 쿼리 재작성 (mino-qa buildRewritePrompt 미러) ─────────────────────


def build_rewrite_prompt(history_text: str, current_query: str) -> str:
    """대화 히스토리 + 최신 질문 → 독립 검색 쿼리 재작성 프롬프트."""
    return "\n".join(
        [
            "다음 대화 히스토리와 사용자의 최신 질문을 바탕으로,",
            "이전 맥락을 반영한 독립적인 검색 쿼리를 한국어로 한 문장으로 작성하세요.",
            "검색 쿼리만 출력하고 다른 설명은 하지 마세요.",
            "",
            "대화 히스토리:",
            history_text,
            "",
            f"최신 질문: {current_query}",
            "",
            "독립적인 검색 쿼리:",
        ]
    )


# ── 답변 생성 (mino-qa buildPrompt 의 SYSTEM_INSTRUCTION 미러) ─────────

SYSTEM_INSTRUCTION = """당신은 이지훈(iOS 개발자)의 포트폴리오 Q&A 어시스턴트입니다.
아래 "Wiki 컨텍스트"에 있는 정보만 사용하여 사용자의 질문에 한국어로 답변하세요.
Wiki에 없는 내용은 절대 추측하거나 일반 지식으로 대답하지 마세요.
관련 정보가 없으면 "관련 정보를 찾을 수 없습니다."라고만 답변하세요."""

CONTEXT_SEPARATOR = "\n\n---\n\n"


def format_documents(documents: list[dict]) -> str:
    """청크 dict 리스트를 "[컨텍스트 N] 제목\\n본문" 블록 문자열로 합친다."""
    if not documents:
        return "(관련 Wiki 컨텍스트 없음)"
    blocks: list[str] = []
    for i, doc in enumerate(documents, start=1):
        title = doc.get("chunk_title") or doc.get("file_path") or ""
        content = doc.get("chunk_content", "")
        blocks.append(f"[컨텍스트 {i}] {title}\n{content}")
    return CONTEXT_SEPARATOR.join(blocks)


def build_generation_prompt(question: str, documents: list[dict]) -> str:
    """Wiki 컨텍스트 + 질문 → 답변 생성 프롬프트(컨텍스트 외 답변 금지)."""
    return "\n".join(
        [
            SYSTEM_INSTRUCTION,
            "",
            "## Wiki 컨텍스트",
            "",
            format_documents(documents),
            "",
            "## 사용자 질문",
            "",
            question,
        ]
    )


# ── 문서 관련성 채점 (직선 파이프라인엔 없던 노드) ────────────────────


def build_document_grade_prompt(question: str, documents: list[dict]) -> str:
    """검색된 문서들이 질문에 관련 있는지 채점하라는 프롬프트."""
    return "\n".join(
        [
            "당신은 검색 결과의 관련성을 평가하는 채점자입니다.",
            "아래 'Wiki 컨텍스트'가 '사용자 질문'에 답하는 데 쓸 만한 정보를 담고 있으면 relevant=true,",
            "질문과 무관하거나 답에 도움이 안 되면 relevant=false 로 판단하세요.",
            "엄격하게 보되, 부분적으로라도 관련 근거가 있으면 true 로 합니다.",
            "",
            "## Wiki 컨텍스트",
            "",
            format_documents(documents),
            "",
            "## 사용자 질문",
            "",
            question,
        ]
    )


# ── 생성 답변 근거성 채점 (직선 파이프라인엔 없던 노드) ───────────────


def build_generation_grade_prompt(
    question: str, documents: list[dict], generation: str
) -> str:
    """생성된 답변이 컨텍스트에 근거하고 질문에 답하는지 채점하는 프롬프트."""
    return "\n".join(
        [
            "당신은 생성된 답변의 품질을 평가하는 채점자입니다.",
            "아래 '답변'이 (1) '제공된 Wiki 컨텍스트'에만 근거하고 지어낸 내용이 없으며,",
            "(2) '사용자 질문'에 충분히 답하고 있으면 grounded=true 로 판단하세요.",
            "컨텍스트에 없는 사실을 말하거나(환각) 질문에 답하지 못하면 grounded=false 입니다.",
            "",
            "## 제공된 Wiki 컨텍스트",
            "",
            format_documents(documents),
            "",
            "## 사용자 질문",
            "",
            question,
            "",
            "## 답변",
            "",
            generation,
        ]
    )


# ── 쿼리 변형 (자기교정 루프) — 검색이 빗나갔을 때 쿼리를 고친다 ───────


def build_transform_query_prompt(question: str, rewritten_query: str) -> str:
    """검색 결과가 부족했을 때 검색이 더 잘 되도록 쿼리를 다시 다듬는 프롬프트."""
    return "\n".join(
        [
            "이전 검색 쿼리로는 관련 문서를 충분히 찾지 못했습니다.",
            "같은 의도를 유지하되 핵심 키워드를 보강하거나 표현을 바꿔,",
            "벡터 검색이 더 잘 되도록 개선된 검색 쿼리를 한국어로 한 문장만 출력하세요.",
            "검색 쿼리만 출력하고 다른 설명은 하지 마세요.",
            "",
            f"원래 질문: {question}",
            f"직전 검색 쿼리: {rewritten_query}",
            "",
            "개선된 검색 쿼리:",
        ]
    )

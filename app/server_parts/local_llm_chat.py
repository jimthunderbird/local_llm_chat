"""Three-section answers for the /local_llm_chat command.

prompts/local_llm_chat.prompt: every question gets three answers:

1. From Local Chat Model - the local model answers from its own knowledge,
   with no retrieval.
2. From Article Knowledge - one BM25-grounded answer over the learned article
   and transcript trunks in .chat/articles_cache.
3. From Book Knowledge - one BM25-grounded answer over the learned PDF book
   trunks in .chat/pdf_books/trunks.

The article corpus is the same shared global corpus used by Local mode, so a
question answered in that mode reuses the already loaded trunks and index.
The PDF book trunks are loaded lazily once and cached for the process.
"""

from __future__ import annotations

from .core import *

LOCAL_LLM_CHAT_MODEL = chat.SIMPLE_ANSWER_MODEL
local_llm_chat_model = LOCAL_LLM_CHAT_MODEL

# Keep each grounded section small: three answers are streamed for one
# question, so a broad context would multiply the wait time.
LOCAL_LLM_CHAT_DEPTH = 8
LOCAL_LLM_CHAT_CONTEXT_TOKENS = chat.MAX_CONTEXT_TOKENS

BOOK_TRUNKS_DIR = SCRIPT_DIR / ".chat" / "pdf_books" / "trunks"

ARTICLE_SECTION_TITLE = "From Article Knowledge"
BOOK_SECTION_TITLE = "From Book Knowledge"
DIRECT_SECTION_TITLE = "From Local Chat Model"

ARTICLE_PROMPT_PREFIX = (
    "### ARTICLE KNOWLEDGE\n"
    "Answer the question from the learned article and transcript paragraphs "
    "in the context below. Prefer these sources over your own knowledge. If "
    "the context does not cover part of the question, answer the supported "
    "parts and say which part was not found.\n\n"
)

BOOK_PROMPT_PREFIX = (
    "### BOOK KNOWLEDGE\n"
    "Answer the question from the learned PDF book paragraphs in the context "
    "below. Prefer these sources over your own knowledge. If the context "
    "does not cover part of the question, answer the supported parts and say "
    "which part was not found.\n\n"
)

_BOOK_CHUNKS_LOCK = threading.Lock()
_BOOK_CHUNKS: list[chat.Chunk] | None = None


def load_book_chunks() -> list[chat.Chunk]:
    """Load (once) every learned PDF book trunk into one corpus."""
    global _BOOK_CHUNKS
    if _BOOK_CHUNKS is not None:
        return _BOOK_CHUNKS
    with _BOOK_CHUNKS_LOCK:
        if _BOOK_CHUNKS is not None:
            return _BOOK_CHUNKS
        chunks: list[chat.Chunk] = []
        try:
            paths = list(BOOK_TRUNKS_DIR.glob("*.trunk"))
        except OSError:
            paths = []
        for path in paths:
            match = chat.TRUNK_FILE.fullmatch(path.name)
            if not match:
                continue
            chunks.append(
                chat.Chunk(
                    video_id=match.group("video"),
                    index=int(match.group("index")),
                    trunk_path=path,
                )
            )
        chunks.sort(key=lambda chunk: (chunk.video_id, chunk.index))
        _BOOK_CHUNKS = chunks
        return chunks


def invalidate_book_chunks() -> None:
    """Forget the cached PDF book corpus after a learn or delete."""
    global _BOOK_CHUNKS
    with _BOOK_CHUNKS_LOCK:
        _BOOK_CHUNKS = None


def load_article_chunks() -> list[chat.Chunk]:
    """Return the shared article/transcript corpus from .chat/articles_cache."""
    from .state import load_shared_global_corpus

    return load_shared_global_corpus()


def answer_direct(question: str, emit: Callable[[str], None]) -> str:
    """Answer from the local model's own knowledge, with no retrieval."""
    return chat.answer_simple_question(
        question,
        model=LOCAL_LLM_CHAT_MODEL,
        emit=emit,
    )


def answer_from_chunks(
    question: str,
    chunks: list[chat.Chunk],
    prompt_prefix: str,
    emit: Callable[[str], None],
) -> str:
    """Retrieve from ``chunks`` and stream one grounded answer."""
    answer, _sources = chat.answer(
        question,
        chunks,
        depth=LOCAL_LLM_CHAT_DEPTH,
        max_context_tokens=LOCAL_LLM_CHAT_CONTEXT_TOKENS,
        model=LOCAL_LLM_CHAT_MODEL,
        think=False,
        prompt_prefix=prompt_prefix,
        disable_filter=True,
        emit=emit,
    )
    return (answer or "").strip()


def answer_from_articles(question: str, emit: Callable[[str], None]) -> str:
    chunks = load_article_chunks()
    if not chunks:
        return "No learned article or transcript trunks were found in .chat/articles_cache."
    return answer_from_chunks(
        question, chunks, ARTICLE_PROMPT_PREFIX, emit
    )


def answer_from_books(question: str, emit: Callable[[str], None]) -> str:
    chunks = load_book_chunks()
    if not chunks:
        return (
            "No learned PDF book trunks were found in "
            ".chat/pdf_books/trunks. Learn a book with /pdf_books first."
        )
    return answer_from_chunks(question, chunks, BOOK_PROMPT_PREFIX, emit)

"""Persist a chat answer as retrievable Local-mode knowledge.

An Online answer that the reader explicitly learns is stored in the same
``.chat/articles_cache`` directory as learned news articles, using the naming
pattern required by the chat experience prompt:

    exa_knowledge_<md5 of the answer>.<offset>.trunk

The next Local-mode question reloads the shared corpus generation and can
retrieve these trunks. A small ``.title`` and ``.json`` record keep the Local
source label readable instead of treating the hash as a YouTube video id.
"""

from __future__ import annotations

from .core import *
from .state import invalidate_shared_global_corpus

EXA_KNOWLEDGE_PREFIX = "exa_knowledge_"
_LEARN_LOCK = threading.Lock()


def is_exa_knowledge_id(video_id: str) -> bool:
    return str(video_id or "").startswith(EXA_KNOWLEDGE_PREFIX)


def _knowledge_trunk(title: str, paragraph: str) -> str:
    return (
        f"<article><title>{xml_escape(title)}</title>"
        f"<paragraph>{xml_escape(paragraph)}</paragraph></article>\n"
    )


def _answer_title(answer: str, digest: str) -> str:
    """Use the first readable answer line as the learned knowledge title."""
    for raw_line in str(answer or "").splitlines():
        line = re.sub(r"^\s*#{1,6}\s*", "", raw_line).strip()
        line = re.sub(r"^\s*[-*+]\s+", "", line).strip()
        if not line or line.startswith("!["):
            continue
        line = re.sub(r"[*_`]+", "", line)
        line = " ".join(line.split())
        if line:
            return line[:140]
    return f"Learned Exa answer {digest[:8]}"


def learn_exa_answer(
    answer: str,
    *,
    title: str = "",
    source: str = "",
    question: str = "",
) -> dict:
    """Learn one Online answer as Local-mode retrieval trunks."""
    answer = str(answer or "").strip()
    if not answer:
        raise ValueError("There is no answer text to learn")
    digest = hashlib.md5(answer.encode("utf-8")).hexdigest()
    knowledge_id = f"{EXA_KNOWLEDGE_PREFIX}{digest}"
    clean_title = " ".join(str(title or "").split())
    if not clean_title:
        clean_title = _answer_title(answer, digest)

    paragraphs = [
        " ".join(paragraph.split())
        for paragraph in split_paragraphs(answer)
        if str(paragraph).strip()
    ]
    if not paragraphs:
        paragraphs = [" ".join(answer.split())]

    directory = chat.ARTICLES_DIR
    directory.mkdir(parents=True, exist_ok=True)
    learned_chunks: list[chat.Chunk] = []
    with _LEARN_LOCK:
        # A re-learn replaces the old generated trunks. Remove their SQLite
        # BM25 rows first so a second learn of the same source cannot leave
        # duplicate or stale retrievable paragraphs behind.
        old_chunks: list[chat.Chunk] = []
        for old in directory.glob(f"{knowledge_id}.*.trunk"):
            try:
                index = int(old.name[len(knowledge_id) + 1 :].split(".")[0])
            except (ValueError, IndexError):
                index = 0
            old_chunks.append(
                chat.Chunk(
                    video_id=knowledge_id, index=index, trunk_path=old
                )
            )
        if old_chunks:
            try:
                chat.delete_chunks_in_sqlite(
                    [chat.chunk_key(chunk) for chunk in old_chunks],
                    corpus_key="global",
                )
            except Exception:
                # The trunk files are still replaced below; a later index
                # rebuild can prune any row left behind.
                pass
        for old in directory.glob(f"{knowledge_id}.*.trunk"):
            try:
                old.unlink()
            except OSError:
                pass
        (directory / f"{knowledge_id}.title").write_text(
            clean_title + "\n", encoding="utf-8"
        )
        (directory / f"{knowledge_id}.json").write_text(
            json.dumps(
                {
                    "id": knowledge_id,
                    "title": clean_title,
                    "source": str(source or "").strip(),
                    "question": str(question or "").strip(),
                    "learned_at": time.time(),
                    "answer": answer,
                    "paragraphs": paragraphs,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (directory / f"{knowledge_id}.md").write_text(
            f"# {clean_title}\n\n{answer}\n", encoding="utf-8"
        )
        for offset, paragraph in enumerate(paragraphs):
            trunk_path = directory / f"{knowledge_id}.{offset}.trunk"
            trunk_path.write_text(
                _knowledge_trunk(clean_title, paragraph), encoding="utf-8"
            )
            learned_chunks.append(
                chat.Chunk(
                    video_id=knowledge_id,
                    index=offset,
                    trunk_path=trunk_path,
                )
            )

    try:
        chat.index_chunks_in_sqlite(learned_chunks, corpus_key="global")
    except Exception:
        # Disk learning succeeded; the index is rebuilt lazily if SQLite is
        # temporarily unavailable.
        pass
    try:
        chat.clear_bm25_cache()
    except Exception:
        pass
    invalidate_shared_global_corpus()
    return {
        "id": knowledge_id,
        "title": clean_title,
        "md5": digest,
        "chunks": len(learned_chunks),
    }


__all__ = [
    "EXA_KNOWLEDGE_PREFIX",
    "is_exa_knowledge_id",
    "learn_exa_answer",
]

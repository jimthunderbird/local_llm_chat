"""Learn PDF books into trunks and chat with them in the reader modal."""

from __future__ import annotations

import random

from .core import *
from .books import (
    ELECTRICIAN_BOOKS_DIR,
    ELECTRICIAN_KNOWLEDGE_DIR,
    _PDF_BOOK_READER_LOCK,
    _pdf_book_reader,
    _pdf_book_title,
    _pdf_page_glyph_codes,
    _pdf_page_paragraphs,
    pdf_book_path,
)
from .state import ChatState

PDF_BOOKS_TRUNKS_DIR = SCRIPT_DIR / ".chat" / "pdf_books" / "trunks"
PDF_CHAT_HISTORY_DIR = SCRIPT_DIR / ".chat" / "pdf_books" / "chat_history"

# prompts/electrician_university.prompt
# task.bug.pdf_book.chat.model.no_thinking: the in-reader "Chat" must answer
# with the local qwen4:35b-a3b model and must not enable its reasoning mode.
PDF_BOOK_CHAT_MODEL = "qwen4:35b-a3b"
PDF_CHAT_HISTORY_LIMIT = 500

# prompts/pdf_books.prompt task.q_and_for_book: the Q&A rail asks one
# random question about a random passage from the open book, then saves the
# generated question/answer pair to the same history as the book chat.
PDF_RANDOM_QA_PROMPT = """Create one study question from the passage below and answer it using only that passage.

Book: {title}
Page: {page}
<passage>
{passage}
</passage>

The question must be specific, self-contained, and answerable from the passage.
The answer must be one to three sentences and must not mention "the passage" or "the book".
Reply in exactly this format, with no other text:
QUESTION: <question>
ANSWER: <answer>
"""

PDF_LEARN_VERSION = 1

PDF_BOOK_STATE_LIMIT = 3

_PDF_LEARN_LOCKS: dict[str, threading.Lock] = {}
_PDF_LEARN_LOCKS_LOCK = threading.Lock()

PDF_CHAT_STATES: dict[str, ChatState] = {}
PDF_CHAT_ORDER: list[str] = []
PDF_CHAT_LOCK = threading.Lock()


def pdf_book_id(name: str) -> str:
    """Return a stable, filesystem-safe id for one PDF book."""
    path = pdf_book_path(name)
    if path is None:
        raise ValueError("PDF book not found")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem).strip("._") or "book"
    digest = hashlib.sha1(path.name.encode("utf-8")).hexdigest()[:8]
    return f"pdf_{stem[:60]}_{digest}"


def pdf_book_knowledge_dir(name: str) -> Path:
    """Return where one PDF book's learned trunks and metadata live.

    prompts/electrician_university.prompt keeps learned electrician knowledge
    in .chat/electrician_university/knowlege, separate from the general PDF
    library's .chat/pdf_books/trunks.
    """
    path = pdf_book_path(name)
    if (
        path is not None
        and path.parent.resolve() == ELECTRICIAN_BOOKS_DIR.resolve()
    ):
        return ELECTRICIAN_KNOWLEDGE_DIR
    return PDF_BOOKS_TRUNKS_DIR


def _pdf_trunk_path(
    knowledge_dir: Path, book_id: str, index: int
) -> Path:
    return knowledge_dir / f"{book_id}.{index}.trunk"


def _pdf_meta_path(knowledge_dir: Path, book_id: str) -> Path:
    return knowledge_dir / f"{book_id}.meta.json"


def _pdf_learn_lock(book_id: str) -> threading.Lock:
    with _PDF_LEARN_LOCKS_LOCK:
        lock = _PDF_LEARN_LOCKS.get(book_id)
        if lock is None:
            lock = threading.Lock()
            _PDF_LEARN_LOCKS[book_id] = lock
        return lock


def pdf_book_page_info(name: str) -> dict:
    """Return the book path, title, and page count before learning."""
    path = pdf_book_path(name)
    if path is None or not path.is_file():
        raise ValueError("PDF book not found")
    _reader, pages = _pdf_book_reader(path)
    if pages <= 0:
        raise RuntimeError("The PDF has no pages")
    return {
        "name": path.name,
        "title": _pdf_book_title(path.name),
        "pages": pages,
    }


def _pdf_clear_trunks(knowledge_dir: Path, book_id: str) -> None:
    for old in knowledge_dir.glob(f"{book_id}.*.trunk"):
        try:
            old.unlink()
        except OSError:
            pass
    try:
        _pdf_meta_path(knowledge_dir, book_id).unlink()
    except OSError:
        pass


def learn_pdf_book(name: str, progress=None) -> dict:
    """Split one PDF into paragraph trunks under its knowledge directory.

    ``progress(page, total_pages, paragraphs)`` runs after each page so an SSE
    request can report how far learning has progressed. The metadata file is
    written last; its presence marks the book as fully learned.
    """
    path = pdf_book_path(name)
    if path is None or not path.is_file():
        raise ValueError("PDF book not found")
    book_id = pdf_book_id(path.name)
    knowledge_dir = pdf_book_knowledge_dir(path.name)
    lock = _pdf_learn_lock(book_id)
    if not lock.acquire(blocking=False):
        raise RuntimeError("This PDF book is already being learned.")
    try:
        knowledge_dir.mkdir(parents=True, exist_ok=True)
        _pdf_clear_trunks(knowledge_dir, book_id)
        reader, pages = _pdf_book_reader(path)
        if pages <= 0:
            raise RuntimeError("The PDF has no pages")
        title = _pdf_book_title(path.name)
        title_xml = xml_escape(title)
        index = 0
        for page_number in range(1, pages + 1):
            with _PDF_BOOK_READER_LOCK:
                page = reader.pages[page_number - 1]
                text = page.extract_text() or ""
            glyph_codes = _pdf_page_glyph_codes(page)
            for paragraph in _pdf_page_paragraphs(text, glyph_codes):
                paragraph = " ".join(str(paragraph).split())
                if len(paragraph) < 20:
                    continue
                index += 1
                trunk = (
                    f"<article><title>{title_xml}</title>"
                    f"<paragraph>{xml_escape(paragraph)}</paragraph></article>"
                )
                _pdf_trunk_path(knowledge_dir, book_id, index).write_text(
                    trunk + "\n", encoding="utf-8"
                )
            if progress is not None:
                try:
                    progress(page_number, pages, index)
                except Exception:
                    pass
        if index == 0:
            raise RuntimeError("The PDF contains no readable text to learn")
        meta = {
            "version": PDF_LEARN_VERSION,
            "id": book_id,
            "name": path.name,
            "title": title,
            "pages": pages,
            "paragraphs": index,
            "learned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        meta_path = _pdf_meta_path(knowledge_dir, book_id)
        temporary = meta_path.with_name(meta_path.name + ".tmp")
        temporary.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(meta_path)
        forget_pdf_chat_state(path.name)
        return meta
    finally:
        lock.release()


def pdf_book_status(name: str) -> dict:
    """Return whether one PDF book has learned trunks and its metadata."""
    path = pdf_book_path(name)
    if path is None or not path.is_file():
        raise ValueError("PDF book not found")
    book_id = pdf_book_id(path.name)
    knowledge_dir = pdf_book_knowledge_dir(path.name)
    meta_path = _pdf_meta_path(knowledge_dir, book_id)
    meta: dict = {}
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            meta = raw
    except (OSError, ValueError, json.JSONDecodeError):
        meta = {}
    trunks = list(knowledge_dir.glob(f"{book_id}.*.trunk"))
    learned = (
        bool(meta)
        and int(meta.get("version") or 0) == PDF_LEARN_VERSION
        and bool(trunks)
    )
    return {
        "name": path.name,
        "id": book_id,
        "title": str(meta.get("title") or _pdf_book_title(path.name)),
        "pages": int(meta.get("pages") or 0),
        "paragraphs": int(meta.get("paragraphs") or len(trunks)),
        "learned": learned,
    }


def pdf_book_chunks(name: str) -> list[chat.Chunk]:
    """Load a learned PDF book's paragraph trunks for scoped chat."""
    book_id = pdf_book_id(name)
    if not pdf_book_status(name).get("learned"):
        return []
    knowledge_dir = pdf_book_knowledge_dir(name)
    chunks: list[chat.Chunk] = []
    pattern = re.compile(
        rf"^{re.escape(book_id)}\.(-?\d+)\.trunk$"
    )
    try:
        paths = list(knowledge_dir.glob(f"{book_id}.*.trunk"))
    except OSError:
        return []
    for path in paths:
        match = pattern.fullmatch(path.name)
        if not match:
            continue
        chunks.append(
            chat.Chunk(
                video_id=book_id,
                index=int(match.group(1)),
                trunk_path=path,
            )
        )
    chunks.sort(key=lambda chunk: chunk.index)
    return chunks


def get_pdf_chat_state(name: str) -> ChatState:
    """Return (creating if needed) the isolated chat session for one PDF."""
    path = pdf_book_path(name)
    if path is None:
        raise ValueError("PDF book not found")
    book_id = pdf_book_id(path.name)
    with PDF_CHAT_LOCK:
        session = PDF_CHAT_STATES.get(book_id)
        if session is not None:
            if book_id in PDF_CHAT_ORDER:
                PDF_CHAT_ORDER.remove(book_id)
            PDF_CHAT_ORDER.append(book_id)
            return session
        status = pdf_book_status(path.name)
        if not status.get("learned"):
            raise RuntimeError(
                "This PDF book has not been learned yet. Click Learn first, "
                "then chat about it."
            )
        chunks = pdf_book_chunks(path.name)
        if not chunks:
            raise RuntimeError(
                "No learned trunks were found for this PDF book."
            )
        session = ChatState(chunks=chunks)
        session.pdf_name = path.name
        session.global_chunks = chunks
        # The in-modal PDF chat must answer from this book only.
        session.use_scoped_corpus_mode()
        PDF_CHAT_STATES[book_id] = session
        PDF_CHAT_ORDER.append(book_id)
        while len(PDF_CHAT_ORDER) > PDF_BOOK_STATE_LIMIT:
            oldest = PDF_CHAT_ORDER.pop(0)
            PDF_CHAT_STATES.pop(oldest, None)
            gc.collect()
        return session


def pdf_chat_history_path(name: str) -> Path:
    """Return the per-book chat-history JSON path."""
    book_id = pdf_book_id(name)
    PDF_CHAT_HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    return PDF_CHAT_HISTORY_DIR / f"{book_id}.json"


def _pdf_history_entry_id(entry: dict) -> str:
    """Return a stable id for a saved PDF question thread.

    Older history files predate the id field. Deriving the id from the
    timestamp and question keeps those entries selectable and deletable
    without rewriting every file on read.
    """
    existing = str(entry.get("id") or "").strip()
    if existing:
        return existing
    raw = f"{entry.get('timestamp') or ''}\n{entry.get('question') or ''}"
    return "pdf-" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _pdf_history_follow_ups(entry: dict) -> list[dict]:
    """Return the normalized follow-up turns of one saved thread."""
    follow_ups = entry.get("follow_ups")
    if not isinstance(follow_ups, list):
        return []
    items: list[dict] = []
    for item in follow_ups:
        if not isinstance(item, dict):
            continue
        question = " ".join(str(item.get("question") or "").split())
        answer = str(item.get("answer") or "").strip()
        if not question:
            continue
        items.append(
            {
                "question": question,
                "answer": answer,
                "timestamp": str(item.get("timestamp") or ""),
            }
        )
    return items


def load_pdf_chat_history(name: str) -> list[dict]:
    """Return one PDF book's saved question/answer entries, newest first."""
    path = pdf_chat_history_path(name)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return []
    if isinstance(raw, dict):
        entries = raw.get("entries")
    elif isinstance(raw, list):
        entries = raw
    else:
        entries = None
    if not isinstance(entries, list):
        return []
    items: list[dict] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        question = " ".join(str(entry.get("question") or "").split())
        answer = str(entry.get("answer") or "").strip()
        if not question:
            continue
        items.append(
            {
                "id": _pdf_history_entry_id(entry),
                "question": question,
                "answer": answer,
                "timestamp": str(entry.get("timestamp") or ""),
                "updated_at": str(entry.get("updated_at") or ""),
                "follow_ups": _pdf_history_follow_ups(entry),
            }
        )
    items.sort(key=lambda item: item["timestamp"], reverse=True)
    return items


def _write_pdf_chat_history(name: str, items: list[dict]) -> None:
    """Atomically write the normalized history back to one book's file."""
    path = pdf_chat_history_path(name)
    book_path = pdf_book_path(name)
    payload = {
        "id": pdf_book_id(name),
        "name": book_path.name if book_path is not None else name,
        "entries": items,
    }
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    except OSError:
        pass


def append_pdf_chat_history(
    name: str,
    question: str,
    answer: str,
    history_entry_id: str = "",
    entry_id: str = "",
) -> list[dict]:
    """Append one completed PDF question/answer to its history file.

    When ``history_entry_id`` names a saved thread, the turn is stored as a
    follow-up on that thread instead of creating a new question-list entry.
    """
    question = " ".join(str(question or "").split())
    answer = str(answer or "").strip()
    if not question or not answer:
        return load_pdf_chat_history(name)
    items = load_pdf_chat_history(name)
    target_id = str(history_entry_id or "").strip()
    if target_id:
        for entry in items:
            if str(entry.get("id") or "") != target_id:
                continue
            follow_ups = entry.get("follow_ups")
            if not isinstance(follow_ups, list):
                follow_ups = []
            follow_ups.append(
                {
                    "question": question,
                    "answer": answer,
                    "timestamp": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                }
            )
            entry["follow_ups"] = follow_ups
            entry["updated_at"] = datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )
            _write_pdf_chat_history(name, items)
            return items
    new_id = str(entry_id or "").strip() or (
        f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:10]}"
    )
    items.append(
        {
            "id": new_id,
            "question": question,
            "answer": answer,
            "timestamp": datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            ),
            "updated_at": "",
            "follow_ups": [],
        }
    )
    items.sort(key=lambda item: item["timestamp"], reverse=True)
    items = items[:PDF_CHAT_HISTORY_LIMIT]
    _write_pdf_chat_history(name, items)
    return items


def delete_pdf_chat_history(name: str, entry_ids) -> int:
    """Delete saved PDF question threads by id and return how many were removed."""
    wanted = {
        str(entry_id or "").strip()
        for entry_id in (entry_ids or [])
        if str(entry_id or "").strip()
    }
    if not wanted:
        return 0
    items = load_pdf_chat_history(name)
    kept = [
        entry for entry in items
        if str(entry.get("id") or "") not in wanted
    ]
    removed = len(items) - len(kept)
    if removed:
        _write_pdf_chat_history(name, kept)
    return removed


def get_pdf_chat_history_entry(name: str, entry_id: str) -> dict | None:
    """Return one saved PDF question thread by id."""
    wanted = str(entry_id or "").strip()
    if not wanted:
        return None
    for entry in load_pdf_chat_history(name):
        if str(entry.get("id") or "") == wanted:
            return entry
    return None


def _pdf_clean_qa_field(value: object) -> str:
    """Strip markdown emphasis and list markers from a generated Q&A field."""
    text = str(value or "").strip()
    text = re.sub(r"^[\s*#>`-]+", "", text)
    text = re.sub(r"[\s*#`]+$", "", text)
    return text.strip()


def _parse_pdf_qa_reply(reply: str) -> tuple[str, str] | None:
    """Extract QUESTION/ANSWER from a model reply, tolerating markdown."""
    text = str(reply or "").strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except (TypeError, ValueError, json.JSONDecodeError):
        payload = None
    if isinstance(payload, dict):
        question = _pdf_clean_qa_field(payload.get("question"))
        answer = _pdf_clean_qa_field(payload.get("answer"))
        if question and answer:
            return question, answer
    match = re.search(
        r"QUESTION\**\s*[:：]\s*\**\s*(.*?)\s*\**\s*ANSWER\**\s*[:：]\s*\**\s*(.*)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return None
    question = " ".join(_pdf_clean_qa_field(match.group(1)).split())
    answer = _pdf_clean_qa_field(match.group(2))
    if not question or not answer:
        return None
    return question, answer


def _pdf_random_passage(
    path: Path, reader: object, pages: int
) -> tuple[int, str]:
    """Pick a random page and a substantial paragraph from that page."""
    page_numbers = list(range(1, pages + 1))
    random.shuffle(page_numbers)
    for page_number in page_numbers[: min(pages, 24)]:
        try:
            with _PDF_BOOK_READER_LOCK:
                page = reader.pages[page_number - 1]
                text = page.extract_text() or ""
        except Exception:
            continue
        paragraphs = [
            paragraph
            for paragraph in _pdf_page_paragraphs(
                text, _pdf_page_glyph_codes(page)
            )
            if len(paragraph) >= 120
        ]
        if not paragraphs:
            continue
        start = random.randrange(len(paragraphs))
        passage = " ".join(paragraphs[start:start + 2])[:3500]
        if len(passage) >= 120:
            return page_number, passage
    raise RuntimeError(
        "This book does not have enough extractable text for a random question."
    )


def random_pdf_book_qa(name: str) -> dict:
    """Generate and save one random question/answer pair for a PDF book."""
    path = pdf_book_path(name)
    if path is None or not path.is_file():
        raise ValueError("PDF book not found")
    reader, pages = _pdf_book_reader(path)
    if pages <= 0:
        raise RuntimeError("The PDF has no pages")
    page_number, passage = _pdf_random_passage(path, reader, pages)
    title = _pdf_book_title(path.name)
    prompt = PDF_RANDOM_QA_PROMPT.format(
        title=title,
        page=page_number,
        passage=passage,
    )
    question = ""
    answer = ""
    for attempt in range(2):
        try:
            reply = chat.generate_text(
                prompt,
                model=chat.ANSWER_MODEL,
                temperature=0.45 + 0.2 * attempt,
                num_predict=420,
            )
        except RuntimeError:
            if attempt:
                raise
            continue
        parsed = _parse_pdf_qa_reply(reply)
        if parsed is not None:
            question, answer = parsed
            break
    if not question or not answer:
        raise RuntimeError(
            "The local model did not return a question and answer."
        )
    items = append_pdf_chat_history(path.name, question, answer)
    timestamp = ""
    for item in items:
        if item.get("question") == question and item.get("answer") == answer:
            timestamp = str(item.get("timestamp") or "")
            break
    return {
        "name": path.name,
        "title": title,
        "page": page_number,
        "question": question,
        "answer": answer,
        "timestamp": timestamp,
        "items": items,
    }


def forget_pdf_chat_state(name: str) -> None:
    """Drop a cached PDF chat session, for example after re-learning."""
    try:
        book_id = pdf_book_id(name)
    except ValueError:
        return
    with PDF_CHAT_LOCK:
        PDF_CHAT_STATES.pop(book_id, None)
        if book_id in PDF_CHAT_ORDER:
            PDF_CHAT_ORDER.remove(book_id)

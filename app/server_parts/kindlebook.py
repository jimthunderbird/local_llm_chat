"""Learn cached Kindle books into trunks and chat with them in the reader."""

from __future__ import annotations

from .core import *
from .kindle import (
    KINDLE_DIR,
    _cached_kindle_page_count,
    _infer_kindle_book_title,
    _load_kindle_state,
    clean_kindle_page_text,
    normalize_kindle_asin,
)
from .state import ChatState

KINDLE_TRUNKS_DIR = KINDLE_DIR / "trunks"
KINDLE_CHAT_HISTORY_DIR = KINDLE_DIR / "chat_history"
KINDLE_CHAT_HISTORY_LIMIT = 500
KINDLE_LEARN_VERSION = 1
KINDLE_BOOK_STATE_LIMIT = 3
KINDLE_BACK_MATTER_HEADINGS = {
    "about the author",
    "acknowledgments",
    "appendix",
    "bibliography",
    "copyright",
    "copyright page",
    "glossary",
    "index",
    "notes",
    "references",
    "table of contents",
    "title page",
}

_KINDLE_LEARN_LOCKS: dict[str, threading.Lock] = {}
_KINDLE_LEARN_LOCKS_LOCK = threading.Lock()
KINDLE_CHAT_STATES: dict[str, ChatState] = {}
KINDLE_CHAT_ORDER: list[str] = []
KINDLE_CHAT_LOCK = threading.Lock()


def kindle_book_id(asin: str) -> str:
    return f"kindle_{normalize_kindle_asin(asin)}"


def _kindle_trunk_path(book_id: str, index: int) -> Path:
    return KINDLE_TRUNKS_DIR / f"{book_id}.{index}.trunk"


def _kindle_meta_path(book_id: str) -> Path:
    return KINDLE_TRUNKS_DIR / f"{book_id}.meta.json"


def _kindle_learn_lock(book_id: str) -> threading.Lock:
    with _KINDLE_LEARN_LOCKS_LOCK:
        lock = _KINDLE_LEARN_LOCKS.get(book_id)
        if lock is None:
            lock = threading.Lock()
            _KINDLE_LEARN_LOCKS[book_id] = lock
        return lock


def _is_kindle_heading_line(line: str) -> bool:
    value = str(line or "").strip()
    if not value:
        return False
    letters = re.sub(r"[^A-Za-z]", "", value)
    if not letters:
        return False
    if re.fullmatch(r"[0-9]{1,4}", value):
        return True
    return len(value) <= 60 and letters == letters.upper()


def _join_kindle_lines(lines: list[str]) -> str:
    result = ""
    for line in lines:
        if not result:
            result = line
        elif re.search(r"[-–—]$", result):
            result += line
        else:
            result += " " + line
    return result


def _is_kindle_back_matter_page(text: str, title: str) -> bool:
    """Whether a page starts a notes/bibliography/index-style section."""
    title_key = " ".join(str(title or "").split()).casefold().rstrip(":.")
    checked = 0
    for raw_line in str(text or "").splitlines():
        line = " ".join(raw_line.split()).strip()
        if not line:
            continue
        key = line.casefold().rstrip(":.").strip()
        if title_key and key == title_key:
            continue
        checked += 1
        if key in KINDLE_BACK_MATTER_HEADINGS:
            return True
        if checked >= 6:
            break
    return False


def _kindle_page_paragraphs(text: str, title: str) -> list[str]:
    """Reflow one OCR page into paragraphs without running headers."""
    raw_lines = [
        line.strip()
        for line in str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ]
    title_key = " ".join(str(title or "").split()).casefold().rstrip(":.")
    lines = [
        line
        for line in raw_lines
        if line
        and (
            not title_key
            or line.casefold().rstrip(":.") != title_key
        )
    ]
    if not lines:
        return []
    if any(not line for line in raw_lines):
        paragraphs: list[str] = []
        current: list[str] = []
        for line in raw_lines:
            if not line:
                if current:
                    paragraphs.append(_join_kindle_lines(current))
                    current = []
                continue
            if title_key and line.casefold().rstrip(":.") == title_key:
                continue
            current.append(line)
        if current:
            paragraphs.append(_join_kindle_lines(current))
        return [paragraph for paragraph in paragraphs if paragraph.strip()]

    headings = [_is_kindle_heading_line(line) for line in lines]
    body_lengths = sorted(
        line_len
        for line_len, heading in zip((len(line) for line in lines), headings)
        if not heading
    )
    full_width = (
        body_lengths[int(len(body_lengths) * 0.75)] if body_lengths else 0
    )

    paragraphs = []
    current = []
    for index, line in enumerate(lines):
        if headings[index]:
            if current:
                paragraphs.append(_join_kindle_lines(current))
                current = []
            continue
        current.append(line)
        next_line = lines[index + 1] if index + 1 < len(lines) else ""
        if not next_line:
            break
        if headings[index + 1]:
            paragraphs.append(_join_kindle_lines(current))
            current = []
            continue
        ends_sentence = bool(
            re.search(r"[.!?…][\"'”’)\]]?$", line)
        )
        short_line = full_width > 0 and len(line) < full_width - 5
        if ends_sentence and short_line:
            paragraphs.append(_join_kindle_lines(current))
            current = []
    if current:
        paragraphs.append(_join_kindle_lines(current))
    return [paragraph for paragraph in paragraphs if paragraph.strip()]


def _kindle_cached_pages(asin: str) -> list[tuple[int, str]]:
    pages: list[tuple[int, str]] = []
    cache_dir = KINDLE_DIR / asin
    try:
        paths = list(cache_dir.glob("page-*.txt"))
    except OSError:
        return pages
    for path in paths:
        match = re.fullmatch(r"page-(\d+)\.txt", path.name)
        if not match:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        cleaned = clean_kindle_page_text(text)
        if cleaned.strip():
            pages.append((int(match.group(1)), cleaned))
    pages.sort(key=lambda item: item[0])
    return pages


def _kindle_book_title(asin: str) -> str:
    state = _load_kindle_state(asin)
    title = str(state.get("title") or "").strip()
    if not title:
        title = _infer_kindle_book_title(asin)
    return title or f"Kindle book {asin}"


def _clear_kindle_trunks(book_id: str) -> None:
    for old in KINDLE_TRUNKS_DIR.glob(f"{book_id}.*.trunk"):
        old.unlink(missing_ok=True)
    _kindle_meta_path(book_id).unlink(missing_ok=True)


def learn_kindle_book(asin: str, progress=None) -> dict:
    """Split cached Kindle pages into paragraph trunks for scoped chat."""
    clean_asin = normalize_kindle_asin(asin)
    book_id = kindle_book_id(clean_asin)
    lock = _kindle_learn_lock(book_id)
    if not lock.acquire(blocking=False):
        raise RuntimeError("This Kindle book is already being learned.")
    try:
        pages = _kindle_cached_pages(clean_asin)
        if not pages:
            raise RuntimeError(
                "No cached Kindle pages were found. Open the book or use "
                "Load all contents first, then click Learn."
            )
        title = _kindle_book_title(clean_asin)
        title_xml = xml_escape(title)
        KINDLE_TRUNKS_DIR.mkdir(parents=True, exist_ok=True)
        _clear_kindle_trunks(book_id)
        index = 0
        total = len(pages)
        for ordinal, (page_number, text) in enumerate(pages, start=1):
            if (
                ordinal > max(3, total * 0.5)
                and _is_kindle_back_matter_page(text, title)
            ):
                # Notes/bibliography/index at the end of a book are not part
                # of the book's argument. Keeping them makes a generic
                # question such as "what is this book about?" retrieve other
                # books' titles from the bibliography instead of this book.
                break
            for paragraph in _kindle_page_paragraphs(text, title):
                paragraph = " ".join(str(paragraph).split())
                if len(paragraph) < 20:
                    continue
                index += 1
                trunk = (
                    f"<article><title>{title_xml}</title>"
                    f"<paragraph>{xml_escape(paragraph)}</paragraph></article>"
                )
                _kindle_trunk_path(book_id, index).write_text(
                    trunk + "\n", encoding="utf-8"
                )
            if progress is not None:
                try:
                    progress(ordinal, total, index)
                except Exception:
                    pass
        if index == 0:
            raise RuntimeError("The cached Kindle pages contain no readable text")
        meta = {
            "version": KINDLE_LEARN_VERSION,
            "id": book_id,
            "asin": clean_asin,
            "title": title,
            "pages": total,
            "page_numbers": [page for page, _text in pages],
            "paragraphs": index,
            "learned_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        meta_path = _kindle_meta_path(book_id)
        temporary = meta_path.with_name(meta_path.name + ".tmp")
        temporary.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(meta_path)
        forget_kindle_chat_state(clean_asin)
        return meta
    finally:
        lock.release()


def kindle_book_status(asin: str) -> dict:
    clean_asin = normalize_kindle_asin(asin)
    book_id = kindle_book_id(clean_asin)
    meta: dict = {}
    try:
        raw = json.loads(
            _kindle_meta_path(book_id).read_text(encoding="utf-8")
        )
        if isinstance(raw, dict):
            meta = raw
    except (OSError, ValueError, json.JSONDecodeError):
        meta = {}
    trunks = list(KINDLE_TRUNKS_DIR.glob(f"{book_id}.*.trunk"))
    learned = (
        bool(meta)
        and int(meta.get("version") or 0) == KINDLE_LEARN_VERSION
        and bool(trunks)
    )
    return {
        "asin": clean_asin,
        "id": book_id,
        "title": str(meta.get("title") or _kindle_book_title(clean_asin)),
        "pages": int(
            meta.get("pages") or _cached_kindle_page_count(clean_asin)
        ),
        "paragraphs": int(meta.get("paragraphs") or len(trunks)),
        "learned": learned,
    }


def kindle_book_chunks(asin: str) -> list[chat.Chunk]:
    clean_asin = normalize_kindle_asin(asin)
    book_id = kindle_book_id(clean_asin)
    if not kindle_book_status(clean_asin).get("learned"):
        return []
    chunks: list[chat.Chunk] = []
    pattern = re.compile(rf"^{re.escape(book_id)}\.(-?\d+)\.trunk$")
    try:
        paths = list(KINDLE_TRUNKS_DIR.glob(f"{book_id}.*.trunk"))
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


def get_kindle_chat_state(asin: str) -> ChatState:
    clean_asin = normalize_kindle_asin(asin)
    book_id = kindle_book_id(clean_asin)
    with KINDLE_CHAT_LOCK:
        session = KINDLE_CHAT_STATES.get(book_id)
        if session is not None:
            if book_id in KINDLE_CHAT_ORDER:
                KINDLE_CHAT_ORDER.remove(book_id)
            KINDLE_CHAT_ORDER.append(book_id)
            return session
        status = kindle_book_status(clean_asin)
        if not status.get("learned"):
            raise RuntimeError(
                "This Kindle book has not been learned yet. Click Learn first, "
                "then chat about it."
            )
        chunks = kindle_book_chunks(clean_asin)
        if not chunks:
            raise RuntimeError("No learned trunks were found for this Kindle book.")
        session = ChatState(chunks=chunks)
        session.kindle_asin = clean_asin
        session.kindle_title = str(status.get("title") or "")
        session.global_chunks = chunks
        session.use_scoped_corpus_mode()
        KINDLE_CHAT_STATES[book_id] = session
        KINDLE_CHAT_ORDER.append(book_id)
        while len(KINDLE_CHAT_ORDER) > KINDLE_BOOK_STATE_LIMIT:
            oldest = KINDLE_CHAT_ORDER.pop(0)
            KINDLE_CHAT_STATES.pop(oldest, None)
            gc.collect()
        return session


def kindle_chat_history_path(asin: str) -> Path:
    book_id = kindle_book_id(asin)
    KINDLE_CHAT_HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    return KINDLE_CHAT_HISTORY_DIR / f"{book_id}.json"


def _new_kindle_thread_id() -> str:
    return f"kthread_{uuid.uuid4().hex[:12]}"


def _normalize_kindle_thread(raw: dict) -> dict | None:
    if not isinstance(raw, dict):
        return None
    question = " ".join(str(raw.get("question") or "").split())
    answer = str(raw.get("answer") or "").strip()
    if not question:
        return None
    timestamp = str(raw.get("timestamp") or "")
    thread_id = str(raw.get("id") or "").strip()
    if not thread_id:
        digest = hashlib.sha1(
            f"{timestamp}\n{question}".encode("utf-8")
        ).hexdigest()[:12]
        thread_id = f"kthread_{digest}"
    follow_ups: list[dict] = []
    for item in raw.get("follow_ups") or []:
        if not isinstance(item, dict):
            continue
        follow_question = " ".join(
            str(item.get("question") or "").split()
        )
        if not follow_question:
            continue
        follow_ups.append(
            {
                "question": follow_question,
                "answer": str(item.get("answer") or "").strip(),
                "timestamp": str(item.get("timestamp") or ""),
            }
        )
    return {
        "id": thread_id,
        "question": question,
        "answer": answer,
        "timestamp": timestamp,
        "updated_at": str(raw.get("updated_at") or timestamp),
        "follow_ups": follow_ups,
    }


def load_kindle_chat_threads(asin: str) -> list[dict]:
    """Return one book's saved question threads, newest first."""
    path = kindle_chat_history_path(asin)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return []
    raw_threads = None
    raw_entries = None
    if isinstance(raw, dict):
        raw_threads = raw.get("threads")
        raw_entries = raw.get("entries")
    elif isinstance(raw, list):
        raw_entries = raw
    threads: list[dict] = []
    if isinstance(raw_threads, list):
        for item in raw_threads:
            thread = _normalize_kindle_thread(item)
            if thread is not None:
                threads.append(thread)
    elif isinstance(raw_entries, list):
        # Migrate the original flat question/answer entries into threads.
        for item in raw_entries:
            thread = _normalize_kindle_thread(item)
            if thread is not None:
                threads.append(thread)
    threads.sort(
        key=lambda item: item.get("updated_at") or item.get("timestamp") or "",
        reverse=True,
    )
    return threads


def load_kindle_chat_history(asin: str) -> list[dict]:
    return load_kindle_chat_threads(asin)


def get_kindle_chat_thread(asin: str, thread_id: str) -> dict | None:
    thread_id = str(thread_id or "").strip()
    if not thread_id:
        return None
    for thread in load_kindle_chat_threads(asin):
        if thread.get("id") == thread_id:
            return thread
    return None


def _save_kindle_chat_threads(asin: str, threads: list[dict]) -> None:
    path = kindle_chat_history_path(asin)
    payload = {
        "id": kindle_book_id(asin),
        "asin": normalize_kindle_asin(asin),
        "threads": threads,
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


def append_kindle_chat_turn(
    asin: str, question: str, answer: str, thread_id: str = ""
) -> tuple[list[dict], str]:
    """Append a first question or a follow-up to one Kindle chat thread."""
    question = " ".join(str(question or "").split())
    answer = str(answer or "").strip()
    clean_asin = normalize_kindle_asin(asin)
    threads = load_kindle_chat_threads(clean_asin)
    if not question or not answer:
        active = str(thread_id or "").strip()
        return threads, active
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    target = None
    for thread in threads:
        if thread.get("id") == thread_id:
            target = thread
            break
    if target is not None:
        target.setdefault("follow_ups", []).append(
            {"question": question, "answer": answer, "timestamp": now}
        )
        target["updated_at"] = now
        active_id = str(target.get("id") or "")
    else:
        active_id = _new_kindle_thread_id()
        threads.append(
            {
                "id": active_id,
                "question": question,
                "answer": answer,
                "timestamp": now,
                "updated_at": now,
                "follow_ups": [],
            }
        )
    threads.sort(
        key=lambda item: item.get("updated_at") or item.get("timestamp") or "",
        reverse=True,
    )
    threads = threads[:KINDLE_CHAT_HISTORY_LIMIT]
    _save_kindle_chat_threads(clean_asin, threads)
    return threads, active_id


def append_kindle_chat_history(
    asin: str, question: str, answer: str
) -> list[dict]:
    threads, _thread_id = append_kindle_chat_turn(asin, question, answer)
    return threads


def delete_kindle_chat_threads(asin: str, thread_ids) -> int:
    """Delete saved Kindle question threads by id and return the count."""
    clean_asin = normalize_kindle_asin(asin)
    selected = {
        str(value or "").strip()
        for value in (thread_ids or [])
        if str(value or "").strip()
    }
    if not selected:
        return 0
    threads = load_kindle_chat_threads(clean_asin)
    remaining = [
        thread for thread in threads if str(thread.get("id") or "") not in selected
    ]
    removed = len(threads) - len(remaining)
    if removed:
        _save_kindle_chat_threads(clean_asin, remaining)
    return removed


def forget_kindle_chat_threads(asin: str, thread_ids) -> None:
    """Drop the active Kindle conversation when its thread was deleted."""
    selected = {
        str(value or "").strip()
        for value in (thread_ids or [])
        if str(value or "").strip()
    }
    if not selected:
        return
    try:
        book_id = kindle_book_id(asin)
    except ValueError:
        return
    with KINDLE_CHAT_LOCK:
        session = KINDLE_CHAT_STATES.get(book_id)
        if session is None:
            return
        with session.lock:
            if str(getattr(session, "kindle_thread_id", "")) not in selected:
                return
            session.reset_conversation()
            session.cache.clear()
            session.latest_answer = None
            session.latest_sources = []
            session.latest_benchmark = None
            session.kindle_thread_id = ""


def seed_kindle_chat_thread(session: ChatState, thread: dict) -> None:
    """Load a saved thread's turns into a Kindle chat session."""
    session.reset_conversation()
    session.cache.clear()
    session.latest_answer = None
    session.latest_sources = []
    session.latest_benchmark = None
    turns: list[tuple[str, str]] = [
        (str(thread.get("question") or ""), str(thread.get("answer") or ""))
    ]
    for follow_up in thread.get("follow_ups") or []:
        if isinstance(follow_up, dict):
            turns.append(
                (
                    str(follow_up.get("question") or ""),
                    str(follow_up.get("answer") or ""),
                )
            )
    for index, (question, answer) in enumerate(turns):
        if not question:
            continue
        session.conversation.append(
            {
                "turn_id": index,
                "question": question,
                "resolved_question": question,
                "answer": answer,
                "engine": "",
                "topic_entity": "",
                "attempts": [],
                "rewrite": {},
            }
        )
    session.turn_seq = len(session.conversation)
    session.conversation_revision += 1
    session.kindle_thread_id = str(thread.get("id") or "")


def forget_kindle_chat_state(asin: str) -> None:
    try:
        book_id = kindle_book_id(asin)
    except ValueError:
        return
    with KINDLE_CHAT_LOCK:
        KINDLE_CHAT_STATES.pop(book_id, None)
        if book_id in KINDLE_CHAT_ORDER:
            KINDLE_CHAT_ORDER.remove(book_id)

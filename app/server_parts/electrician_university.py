"""NEETS electrician library for the /electrician_university command.

prompts/electrician_university.prompt asks for the twenty-four US Navy
Electricity and Electronics Training Series (NEETS) modules plus an NEC quick
reference to live in .chat/electrician_university/books, to be learned into
paragraph trunks under .chat/electrician_university/knowlege, and to be
readable and chat-able through the same PDF book modal used by /pdf_books.

The PDF reader, Learn pipeline and per-book chat history already exist in
books.py and pdfbook.py. This module only owns the catalogue, the downloads,
and a background "learn every book" pass.
"""

from __future__ import annotations

from .core import *
from .books import (
    ELECTRICIAN_BOOKS_DIR,
    ELECTRICIAN_KNOWLEDGE_DIR,
    list_pdf_books,
    pdf_book_path,
)
from .pdfbook import learn_pdf_book, pdf_book_chunks, pdf_book_status
from .state import ChatState

# The aggregate Q&A modal asks questions across the whole electrician library,
# so its chat session has a stable key that cannot collide with a real book.
ELECTRICIAN_ALL_CHAT_NAME = "__electrician_all_books__"

ELECTRICIAN_LEARN_LOG = (
    SCRIPT_DIR / ".chat" / "electrician_university_learn.log"
)
ELECTRICIAN_DOWNLOAD_TIMEOUT = 120
ELECTRICIAN_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
)

# The Navy's public NEETS index at https://legacy.maritime.org/doc/neets/
# numbers the modules 01..24. The titles are the official module titles.
NEETS_MODULES = [
    (
        1,
        "Introduction to Matter, Energy, and Direct Current",
        "Matter, energy, and direct current",
    ),
    (
        2,
        "Introduction to Alternating Current and Transformers",
        "Alternating current and transformers",
    ),
    (
        3,
        "Introduction to Circuit Protection, Control, and Measurement",
        "Circuit protection, control, and measurement",
    ),
    (
        4,
        "Introduction to Electrical Conductors, Wiring Techniques, and "
        "Schematic Reading",
        "Electrical conductors, wiring, and schematics",
    ),
    (
        5,
        "Introduction to Generators and Motors",
        "Generators and motors",
    ),
    (
        6,
        "Introduction to Electronic Emission, Tubes, and Power Supplies",
        "Electronic emission, tubes, and power supplies",
    ),
    (
        7,
        "Introduction to Solid-State Devices and Power Supplies",
        "Solid-state devices and power supplies",
    ),
    (8, "Introduction to Amplifiers", "Amplifiers"),
    (
        9,
        "Introduction to Wave-Generation and Wave-Shaping Circuits",
        "Wave generation and wave shaping",
    ),
    (
        10,
        "Introduction to Wave Propagation, Transmission Lines, and Antennas",
        "Wave propagation, transmission lines, and antennas",
    ),
    (11, "Microwave Principles", "Microwave principles"),
    (12, "Modulation Principles", "Modulation principles"),
    (
        13,
        "Introduction to Number Systems and Logic Circuits",
        "Number systems and logic circuits",
    ),
    (14, "Introduction to Microelectronics", "Microelectronics"),
    (15, "Principles of Synchros, Servos, and Gyros", "Synchros, servos, and gyros"),
    (16, "Introduction to Test Equipment", "Test equipment"),
    (17, "Radio-Frequency Communications Principles", "RF communications"),
    (18, "Radar Principles", "Radar principles"),
    (19, "The Technician's Handbook", "Technician's handbook"),
    (20, "Master Glossary", "Master glossary"),
    (21, "Test Methods and Practices", "Test methods and practices"),
    (22, "Introduction to Digital Computers", "Digital computers"),
    (23, "Magnetic Recording", "Magnetic recording"),
    (24, "Introduction to Fiber Optics", "Fiber optics"),
]

ELECTRICIAN_NEC_BOOK = (
    "NEC Quick Reference Guide.pdf",
    "NEC Quick Reference Guide",
    "https://getlicenseready.com/nec-quick-reference-guide.pdf",
)


def _neets_filename(number: int, title: str) -> str:
    """Return a readable, filesystem-safe NEETS module filename."""
    cleaned = re.sub(r'[\x00-\x1f\x7f/\\:*?"<>|]+', " ", title)
    cleaned = " ".join(cleaned.split())
    return f"NEETS Module {number:02d} - {cleaned}.pdf"


ELECTRICIAN_BOOKS = [
    {
        "name": _neets_filename(number, title),
        "title": f"NEETS Module {number:02d}: {title}",
        "short_title": short_title,
        "url": f"https://legacy.maritime.org/doc/neets/mod{number:02d}.pdf",
        "kind": "neets",
        "number": number,
    }
    for number, title, short_title in NEETS_MODULES
] + [
    {
        "name": ELECTRICIAN_NEC_BOOK[0],
        "title": ELECTRICIAN_NEC_BOOK[1],
        "short_title": "NEC quick reference",
        "url": ELECTRICIAN_NEC_BOOK[2],
        "kind": "nec",
        "number": 0,
    }
]

ELECTRICIAN_BOOKS_BY_NAME = {item["name"]: item for item in ELECTRICIAN_BOOKS}

_ELECTRICIAN_LEARN_LOCK = threading.Lock()
_ELECTRICIAN_LEARN_THREAD: threading.Thread | None = None
_ELECTRICIAN_CHAT_LOCK = threading.Lock()
_ELECTRICIAN_CHAT_STATE: ChatState | None = None
_ELECTRICIAN_CHAT_SIGNATURE = ""


def _log(log, message: str) -> None:
    """Send one progress line to an optional callback."""
    if log is None:
        return
    try:
        log(message)
    except Exception:
        pass


def _looks_like_pdf(path: Path) -> bool:
    """Check the PDF magic bytes without opening the whole file."""
    try:
        with path.open("rb") as handle:
            return handle.read(5) == b"%PDF-"
    except OSError:
        return False


def _download_pdf(url: str, target: Path) -> str:
    """Download one PDF atomically; return an error string, or '' on success."""
    temporary = target.with_name(target.name + ".part")
    try:
        response = requests.get(
            url,
            headers={
                "User-Agent": ELECTRICIAN_USER_AGENT,
                "Accept": "application/pdf,*/*",
            },
            timeout=ELECTRICIAN_DOWNLOAD_TIMEOUT,
            stream=True,
        )
        response.raise_for_status()
        content_type = str(response.headers.get("Content-Type") or "").lower()
        if "pdf" not in content_type and "octet-stream" not in content_type:
            # Some hosts mislabel PDFs, so still allow a body with %PDF- magic.
            head = b""
            chunks = []
            for chunk in response.iter_content(65536):
                if not chunk:
                    continue
                if not head:
                    head = chunk[:5]
                chunks.append(chunk)
            body = b"".join(chunks)
            if not body.startswith(b"%PDF-"):
                return (
                    "server returned "
                    f"{content_type or 'unknown content'} instead of a PDF"
                )
            temporary.write_bytes(body)
        else:
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(65536):
                    if chunk:
                        handle.write(chunk)
        if temporary.stat().st_size < 10_000 or not _looks_like_pdf(temporary):
            temporary.unlink(missing_ok=True)
            return "downloaded file is not a valid PDF"
        temporary.replace(target)
        return ""
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        return str(exc)


def ensure_electrician_books(log=None) -> dict:
    """Download every missing NEETS module and the NEC guide.

    Returns {"items": [...], "downloaded": N, "skipped": N, "errors": [...]}.
    A failed download never stops the remaining books: the NEC host in
    particular sometimes serves a Vercel security checkpoint instead of the
    PDF, and the NEETS modules should still be usable.
    """
    ELECTRICIAN_BOOKS_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    skipped = 0
    errors: list[dict] = []
    items: list[dict] = []
    for book in ELECTRICIAN_BOOKS:
        target = ELECTRICIAN_BOOKS_DIR / book["name"]
        if target.is_file() and _looks_like_pdf(target):
            skipped += 1
            items.append({**book, "downloaded": True, "error": ""})
            continue
        _log(log, f"[electrician_university: downloading {book['name']}]")
        error = _download_pdf(book["url"], target)
        if error:
            errors.append({"name": book["name"], "error": error})
            _log(
                log,
                f"[electrician_university: could not download {book['name']}: "
                f"{error}]",
            )
            items.append({**book, "downloaded": False, "error": error})
            continue
        downloaded += 1
        items.append({**book, "downloaded": True, "error": ""})
    _log(
        log,
        "[electrician_university: "
        f"{downloaded} downloaded, {skipped} already present, "
        f"{len(errors)} unavailable]",
    )
    return {
        "items": items,
        "downloaded": downloaded,
        "skipped": skipped,
        "errors": errors,
    }


def electrician_university_status() -> dict:
    """Return how many electrician books exist and are learned."""
    existing = 0
    learned = 0
    pending: list[str] = []
    for book in ELECTRICIAN_BOOKS:
        path = pdf_book_path(book["name"])
        if path is None or not path.is_file():
            continue
        existing += 1
        try:
            status = pdf_book_status(book["name"])
        except Exception:
            status = {}
        if status.get("learned"):
            learned += 1
        else:
            pending.append(book["name"])
    return {
        "total": len(ELECTRICIAN_BOOKS),
        "existing": existing,
        "learned": learned,
        "pending": pending,
    }


def _write_learn_log(message: str) -> None:
    """Append one line to the background learning log."""
    try:
        ELECTRICIAN_LEARN_LOG.parent.mkdir(parents=True, exist_ok=True)
        with ELECTRICIAN_LEARN_LOG.open("a", encoding="utf-8") as handle:
            handle.write(
                f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n"
            )
    except OSError:
        pass


def learn_electrician_books(progress=None) -> dict:
    """Learn every downloaded electrician book that has no trunks yet."""
    learned = 0
    skipped = 0
    errors: list[dict] = []
    for book in ELECTRICIAN_BOOKS:
        path = pdf_book_path(book["name"])
        if path is None or not path.is_file():
            continue
        try:
            status = pdf_book_status(book["name"])
        except Exception:
            status = {}
        if status.get("learned"):
            skipped += 1
            continue
        _write_learn_log(f"learning {book['name']}")
        try:
            meta = learn_pdf_book(book["name"], progress=progress)
            learned += 1
            _write_learn_log(
                f"learned {book['name']} ({meta.get('paragraphs', 0)} "
                "paragraphs)"
            )
        except Exception as exc:
            errors.append({"name": book["name"], "error": str(exc)})
            _write_learn_log(f"failed {book['name']}: {exc}")
    _write_learn_log(
        f"finished: {learned} learned, {skipped} already learned, "
        f"{len(errors)} failed"
    )
    return {"learned": learned, "skipped": skipped, "errors": errors}


def electrician_all_chunks() -> tuple[list[chat.Chunk], str]:
    """Return every learned electrician paragraph and a corpus signature.

    The Q&A modal uses all learned NEETS modules and the NEC guide together,
    not one book at a time. The signature lets an open modal pick up books
    that finish learning in the background without losing its conversation.
    """
    chunks: list[chat.Chunk] = []
    signature: list[str] = []
    for book in ELECTRICIAN_BOOKS:
        path = pdf_book_path(book["name"])
        if path is None or not path.is_file():
            signature.append(f"{book['name']}:missing")
            continue
        try:
            status = pdf_book_status(book["name"])
        except Exception:
            status = {}
        if not status.get("learned"):
            signature.append(f"{book['name']}:pending")
            continue
        book_chunks = pdf_book_chunks(book["name"])
        chunks.extend(book_chunks)
        signature.append(f"{book['name']}:{len(book_chunks)}")
    return chunks, "|".join(signature)


def get_electrician_chat_state() -> ChatState:
    """Return the shared Q&A session over all learned electrician books."""
    global _ELECTRICIAN_CHAT_STATE, _ELECTRICIAN_CHAT_SIGNATURE
    chunks, signature = electrician_all_chunks()
    if not chunks:
        raise RuntimeError(
            "No electrician books have been learned yet. Let the Learn pass "
            "finish, then ask again."
        )
    with _ELECTRICIAN_CHAT_LOCK:
        session = _ELECTRICIAN_CHAT_STATE
        if session is None:
            session = ChatState(chunks=chunks)
            session.pdf_name = ELECTRICIAN_ALL_CHAT_NAME
            session.global_chunks = chunks
            session.use_scoped_corpus_mode()
            _ELECTRICIAN_CHAT_STATE = session
            _ELECTRICIAN_CHAT_SIGNATURE = signature
            return session
        if signature != _ELECTRICIAN_CHAT_SIGNATURE:
            # Keep the conversation, but let new answers retrieve from books
            # that finished learning while this modal was open.
            with session.lock:
                session.chunks = chunks
                session.global_chunks = chunks
                chat.clear_bm25_cache()
            _ELECTRICIAN_CHAT_SIGNATURE = signature
        return session


def start_electrician_learning() -> bool:
    """Start one background learning pass; return False if already running."""
    global _ELECTRICIAN_LEARN_THREAD
    with _ELECTRICIAN_LEARN_LOCK:
        thread = _ELECTRICIAN_LEARN_THREAD
        if thread is not None and thread.is_alive():
            return False

        def run() -> None:
            try:
                learn_electrician_books()
            except Exception as exc:
                _write_learn_log(f"background learning failed: {exc}")

        thread = threading.Thread(
            target=run,
            name="electrician-university-learn",
            daemon=True,
        )
        _ELECTRICIAN_LEARN_THREAD = thread
        thread.start()
        return True


def electrician_book_entries() -> list[dict]:
    """Return the present electrician books in module order."""
    by_name = {
        entry["name"]: entry
        for entry in list_pdf_books(directory=ELECTRICIAN_BOOKS_DIR)
    }
    entries: list[dict] = []
    for book in ELECTRICIAN_BOOKS:
        entry = by_name.get(book["name"])
        if entry is None:
            continue
        entry = dict(entry)
        entry["title"] = book["title"]
        # NEETS PDF metadata often mislabels the running header as the
        # author; leave it blank so the reader shows "Author unknown".
        entry["author"] = ""
        entry["section"] = "electrician"
        entry["pdf"] = True
        entries.append(entry)
    return entries


__all__ = [
    "ELECTRICIAN_BOOKS",
    "ELECTRICIAN_BOOKS_DIR",
    "ELECTRICIAN_BOOKS_BY_NAME",
    "ELECTRICIAN_KNOWLEDGE_DIR",
    "ELECTRICIAN_LEARN_LOG",
    "ELECTRICIAN_ALL_CHAT_NAME",
    "electrician_all_chunks",
    "electrician_book_entries",
    "electrician_university_status",
    "ensure_electrician_books",
    "get_electrician_chat_state",
    "learn_electrician_books",
    "start_electrician_learning",
]

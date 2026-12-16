"""Kindle Cloud Reader support for the /kindle command.

The reader is driven in a real Chrome window through a small Node/DevTools
script. Amazon's sign-in and mobile verification are completed by the user in
that window; the server opens the page, screenshots every visible book page,
OCRs it with Apple's Vision framework, pastes the text into a Word document,
and deletes the screenshot immediately afterwards. ArrowRight and ArrowLeft
are sent through Chrome's trusted input events for page turns.

Each OCR'd page is cached as text under ``.chat/kindle/<ASIN>/`` and as a Word
document at ``page-<N>.docx``. A page that is already cached is returned from
its Word document without contacting Chrome; the browser is still turned so
its position stays in sync with the cached page cursor.
"""

from __future__ import annotations

from collections import Counter

from .core import *

KINDLE_DIR = chat.CHAT_DIR / "kindle"
KINDLE_SCREENSHOT_DIR = KINDLE_DIR / "screens"
KINDLE_SCRIPT = Path(__file__).with_name("kindle_reader.js")
KINDLE_OCR_SCRIPT = Path(__file__).with_name("ocr_image.swift")
KINDLE_ASIN_RE = re.compile(r"^[A-Za-z0-9]{10}$")
KINDLE_GENERIC_TITLES = {
    "",
    "amazon",
    "amazon.com",
    "amazon kindle",
    "kindle",
    "kindle cloud reader",
    "read.amazon.com",
}
KINDLE_FRONT_MATTER_TITLES = {
    "about the author",
    "begin reading",
    "contents",
    "copyright",
    "copyright page",
    "cover",
    "kindle library",
    "table of contents",
    "title page",
}
KINDLE_STATE_VERSION = 1
KINDLE_NODE_TIMEOUT = 240
KINDLE_OCR_TIMEOUT = 180
_KINDLE_LOCK = threading.Lock()


def normalize_kindle_asin(value: str) -> str:
    asin = str(value or "").strip().upper()
    if not KINDLE_ASIN_RE.fullmatch(asin):
        raise ValueError(
            "Expected a 10-character Amazon ASIN, for example /kindle B08N5WRWNW"
        )
    return asin


def _clean_kindle_book_title(value: str) -> str:
    """Normalize a browser title into a readable Kindle book title."""
    title = re.sub(r"\s+", " ", str(value or "")).strip()
    if title.casefold() in KINDLE_GENERIC_TITLES:
        return ""
    title = re.sub(
        r"^(?:amazon(?:\.com)?|kindle)\s*[:\-–—]\s*",
        "",
        title,
        flags=re.IGNORECASE,
    )
    title = re.sub(
        r"\s*(?:[|·\-–—]\s*)?"
        r"(?:kindle cloud reader|amazon(?:\.com)?|kindle)\s*$",
        "",
        title,
        flags=re.IGNORECASE,
    ).strip()
    if title.casefold() in KINDLE_GENERIC_TITLES:
        return ""
    return title[:200]


def _infer_kindle_book_title(asin: str) -> str:
    """Best-effort title from cached pages when state has no title.

    Kindle pages usually repeat the book title as a running header, so the
    most common short line across the first pages is a better title than the
    cover page's first OCR line (which may split a title such as
    "SIX MATH ESSENTIALS" across several lines).
    """
    try:
        pages = sorted(_kindle_cache_dir(asin).glob("page-*.txt"))[:40]
    except OSError:
        return ""
    counts: Counter[str] = Counter()
    first_candidate = ""
    for path in pages:
        try:
            text = clean_kindle_page_text(path.read_text(encoding="utf-8"))
        except OSError:
            continue
        seen: set[str] = set()
        for raw_line in text.splitlines():
            line = re.sub(r"\s+", " ", raw_line).strip()
            if len(line) < 3 or line.casefold() == asin.casefold():
                continue
            if re.fullmatch(r"[\W_]+", line):
                continue
            key = line.casefold().rstrip(":.")
            if key in KINDLE_FRONT_MATTER_TITLES:
                continue
            if not first_candidate:
                first_candidate = line
            if line not in seen:
                seen.add(line)
                counts[line] += 1
    for line, count in counts.most_common():
        if count >= 3:
            return line[:200]
    return first_candidate[:200]


def _set_kindle_state_title(state: dict, title: str) -> None:
    clean_title = _clean_kindle_book_title(title)
    if clean_title:
        state["title"] = clean_title


def list_kindle_books() -> list[dict]:
    """List books that already have a Kindle cache on disk."""
    books: list[dict] = []
    try:
        cache_dirs = sorted(KINDLE_DIR.iterdir())
    except OSError:
        return books
    for cache_dir in cache_dirs:
        if not cache_dir.is_dir():
            continue
        asin = cache_dir.name.upper()
        if not KINDLE_ASIN_RE.fullmatch(asin):
            continue
        state = _read_kindle_state(asin) or {}
        try:
            pages = len(list(cache_dir.glob("page-*.txt")))
        except OSError:
            pages = 0
        if not pages and not state:
            continue
        title = _clean_kindle_book_title(str(state.get("title") or ""))
        if not title:
            title = _infer_kindle_book_title(asin)
        if not title:
            title = f"Kindle book {asin}"
        try:
            page = max(1, int(state.get("current_page") or 1))
        except (TypeError, ValueError):
            page = 1
        try:
            percent = max(
                0.0, min(100.0, float(state.get("percent") or 0))
            )
        except (TypeError, ValueError):
            percent = 0.0
        books.append(
            {
                "asin": asin,
                "title": title,
                "url": f"https://read.amazon.com/?asin={asin}",
                "page": page,
                "pages_cached": pages,
                "percent": round(percent, 2),
                "complete": bool(state.get("complete")),
            }
        )
    books.sort(
        key=lambda book: (
            -float(book.get("percent") or 0),
            str(book.get("title") or "").casefold(),
        )
    )
    return books


def _parse_node_result(stdout: str) -> dict:
    for line in reversed(str(stdout or "").splitlines()):
        if not line.startswith("RESULT "):
            continue
        try:
            payload = json.loads(line[len("RESULT "):])
        except json.JSONDecodeError:
            break
        return payload if isinstance(payload, dict) else {}
    return {}


def _run_kindle_reader(
    action: str, asin: str, direction: str, steps: int = 0
) -> dict:
    node = shutil.which("node")
    if not node:
        raise RuntimeError("Node.js is not installed")
    if not KINDLE_SCRIPT.is_file():
        raise RuntimeError("The Kindle Chrome driver script is missing")
    KINDLE_SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    screenshot = KINDLE_SCREENSHOT_DIR / f"{uuid.uuid4().hex}.png"
    command = [
        node,
        str(KINDLE_SCRIPT),
        action,
        asin,
        direction,
        str(screenshot),
        str(int(steps)),
    ]
    try:
        process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=KINDLE_NODE_TIMEOUT,
        )
    except subprocess.TimeoutExpired as exc:
        screenshot.unlink(missing_ok=True)
        raise RuntimeError(
            "The Kindle Chrome driver timed out"
        ) from exc
    except OSError as exc:
        screenshot.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not start the Kindle Chrome driver: {exc}"
        ) from exc
    result = _parse_node_result(process.stdout)
    if not result:
        screenshot.unlink(missing_ok=True)
        detail = (process.stderr or process.stdout or "").strip()
        raise RuntimeError(
            "The Kindle Chrome driver returned no result"
            + (f": {detail[-500:]}" if detail else "")
        )
    if not result.get("ok"):
        screenshot.unlink(missing_ok=True)
        raise RuntimeError(
            str(result.get("error") or "The Kindle reader failed")
        )
    result["screenshot"] = str(screenshot)
    return result


def _ocr_kindle_screenshot(path: Path) -> str:
    swift = shutil.which("swift")
    if not swift:
        raise RuntimeError("Apple's swift command was not found")
    if not KINDLE_OCR_SCRIPT.is_file():
        raise RuntimeError("The screenshot OCR script is missing")
    try:
        process = subprocess.run(
            [swift, str(KINDLE_OCR_SCRIPT), str(path)],
            capture_output=True,
            text=True,
            timeout=KINDLE_OCR_TIMEOUT,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Screenshot OCR timed out") from exc
    except OSError as exc:
        raise RuntimeError(f"Could not run screenshot OCR: {exc}") from exc
    if process.returncode != 0:
        detail = (process.stderr or "").strip()
        raise RuntimeError(
            "Screenshot OCR failed"
            + (f": {detail[-500:]}" if detail else "")
        )
    return restore_kindle_math_symbols(process.stdout.strip())


def _kindle_cache_dir(asin: str) -> Path:
    return KINDLE_DIR / asin


def _kindle_state_path(asin: str) -> Path:
    return _kindle_cache_dir(asin) / "state.json"


def _kindle_page_path(asin: str, page: int) -> Path:
    return _kindle_cache_dir(asin) / f"page-{max(1, int(page)):06d}.txt"


def _read_kindle_state(asin: str) -> dict | None:
    try:
        data = json.loads(
            _kindle_state_path(asin).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _load_kindle_state(asin: str) -> dict:
    state = _read_kindle_state(asin) or {}
    try:
        current = max(1, int(state.get("current_page") or 1))
    except (TypeError, ValueError):
        current = 1
    try:
        percent = float(state.get("percent") or 0)
    except (TypeError, ValueError):
        percent = 0.0
    try:
        location = int(state["location"]) if state.get("location") else None
    except (TypeError, ValueError):
        location = None
    try:
        total = int(state["total"]) if state.get("total") else None
    except (TypeError, ValueError):
        total = None
    return {
        "version": KINDLE_STATE_VERSION,
        "asin": asin,
        "title": _clean_kindle_book_title(str(state.get("title") or "")),
        "current_page": current,
        "browser_page": max(1, int(state.get("browser_page") or current)),
        "percent": max(0.0, min(100.0, percent)),
        "location": location,
        "total": total,
        "complete": bool(state.get("complete")),
    }


def _save_kindle_state(asin: str, state: dict) -> None:
    cache_dir = _kindle_cache_dir(asin)
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        percent = max(
            0.0, min(100.0, float(state.get("percent") or 0))
        )
    except (TypeError, ValueError):
        percent = 0.0
    location = state.get("location")
    total = state.get("total")
    payload = {
        "version": KINDLE_STATE_VERSION,
        "asin": asin,
        "title": _clean_kindle_book_title(str(state.get("title") or "")),
        "current_page": max(1, int(state.get("current_page") or 1)),
        "browser_page": max(1, int(state.get("browser_page") or 1)),
        "percent": round(percent, 2),
        "location": int(location) if location is not None else None,
        "total": int(total) if total is not None else None,
        "complete": bool(state.get("complete")),
        "updated_at": int(time.time()),
    }
    _kindle_state_path(asin).write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def _read_cached_kindle_page(asin: str, page: int) -> str | None:
    path = _kindle_page_path(asin, page)
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text or None


def _write_cached_kindle_page(
    asin: str, page: int, text: str, *, update_book: bool = True
) -> None:
    cache_dir = _kindle_cache_dir(asin)
    cache_dir.mkdir(parents=True, exist_ok=True)
    _kindle_page_path(asin, page).write_text(
        text.strip() + "\n", encoding="utf-8"
    )
    _refresh_kindle_docx_cache(asin, page, text, update_book=update_book)


# OCR frequently mistakes Kindle's reader icons for CJK glyphs (贝, 仄, 悠, 〉,
# ...) and renders ASCII punctuation as full-width forms. The raw cache keeps
# the OCR text (with math symbols restored); display filtering runs on top of
# it without rewriting the cache.
KINDLE_CJK_RE = re.compile(
    r"[\u2e80-\u2eff\u2f00-\u2fdf\u3000-\u303f\u3040-\u30ff"
    r"\u3100-\u312f\u31a0-\u31bf\u3400-\u4dbf\u4e00-\u9fff"
    r"\uf900-\ufaff\ufe30-\ufe4f\uff00-\uffef]"
)
# Full-width ASCII (including +, =, <, >, ^, \, |) becomes its ASCII form;
# this preserves math operators instead of dropping them with the CJK noise.
KINDLE_FULLWIDTH_TRANSLATION = str.maketrans(
    {
        **{chr(cp): chr(cp - 0xFEE0) for cp in range(0xFF01, 0xFF5F)},
        "\u3002": ".",
        "\u3001": ",",
    }
)
KINDLE_UI_LINE_RES = (
    re.compile(r"kindle\s+library", re.IGNORECASE),
    # Vision OCR often reads "Learning reading speed" as "Learninq
    # readinq speed" (and similarly mangles the trailing letters).
    re.compile(r"^\s*lear\w*\s+read\w*\s+speed\b", re.IGNORECASE),
    re.compile(r"^\s*location\s+[\d,]+\s+of\s+[\d,]+\b", re.IGNORECASE),
)
# The reader's top toolbar OCRs as short garbage such as "=: Q Aa 0",
# "=Q Aa0", "=：Q Aa①" or plain "QAa". Match the whole line only.
KINDLE_TOOLBAR_RE = re.compile(
    r"^\s*[=:;~\-–—|]*\s*Q\s*:?\s*A\s*a\s*[:;]?\s*[0OoiI①]*\s*[:;]?\s*$",
    re.IGNORECASE,
)
# The "Back to" link may share a line with its page number ("Back to 6",
# "Backto 6") or put the number on the following line.
KINDLE_BACK_TO_RE = re.compile(r"^back\s*to(?:\s*[\d,]+)?$", re.IGNORECASE)

# Apple's Vision text recognizer has no math model: it flattens superscripts to
# the baseline, reads √ as V, π as п/r and log as 1og. These conservative
# restorations run only on lines that already look mathematical, so ordinary
# prose with a version number or a word like "v2" is left alone.
KINDLE_SUPERSCRIPT_DIGITS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
KINDLE_MATH_LINE_RE = re.compile(
    r"[=≈≤≥≠±×÷^√∛∜∫∑∞πθ°+−]|[\d)πθ]\s*~\s*(?=\d|\()|(?<!\d)\d+\s*/\s*\d+"
)
KINDLE_SAFE_LOG_RE = re.compile(r"(?<![A-Za-z])1og", re.IGNORECASE)
KINDLE_LOG_E_RE = re.compile(r"(?<![A-Za-z])loge(?![A-Za-z])")
KINDLE_LOG_E_X_RE = re.compile(r"(?<![A-Za-z])loge(?=x\b)", re.IGNORECASE)
KINDLE_SUPERSCRIPT_RE = re.compile(
    r"(?<![A-Za-z0-9])([a-z])([2-9])(?![0-9])"
)
# A flattened superscript often OCRs as ? or a curly apostrophe after a
# variable, e.g. "x?+1=" or "ax’ + bx" for x² and ax² + bx.
KINDLE_FLAT_SUPERSCRIPT_RE = re.compile(
    r"([a-z])[?’](?=\s*[+\-−=)])"
)
KINDLE_ROOT_RE = re.compile(r"(?<![A-Za-z])([Vv])(?=\d|\()")
KINDLE_CYRILLIC_PI_RE = re.compile(r"(?<![А-Яа-я])п(?![А-Яа-я])")
KINDLE_APPROX_RE = re.compile(r"(?<=[0-9)\]πθ])\s*~\s*(?=\d|\()")
KINDLE_APPROX_LEADING_RE = re.compile(r"(?<![A-Za-z0-9])~(?=\d)")
KINDLE_THETA_RE = re.compile(r"(?<![A-Za-z0-9])0(?=\s*=\s*\d+°)")
KINDLE_TRAILING_X_RE = re.compile(r"(?<=\s)×(?=\s*[.,;:!?)]|$)")


def restore_kindle_math_symbols(text: str) -> str:
    """Best-effort restoration of math notation flattened by Apple Vision.

    Vision OCR drops superscripts and reads many glyphs as look-alikes. Lines
    with a clear math signal get those look-alikes restored (x2 -> x²,
    V2 -> √2, п -> π), while prose is passed through untouched. The function is
    idempotent, so it can run on fresh OCR and again on older cached pages.
    """
    lines: list[str] = []
    for raw_line in str(text or "").splitlines():
        line = raw_line.translate(KINDLE_FULLWIDTH_TRANSLATION)
        # "1og" is never prose; "loge" is natural-log notation.
        line = KINDLE_SAFE_LOG_RE.sub("log", line)
        line = KINDLE_LOG_E_X_RE.sub("logₑ ", line)
        line = KINDLE_LOG_E_RE.sub("logₑ", line)
        if KINDLE_MATH_LINE_RE.search(line):
            line = KINDLE_ROOT_RE.sub("√", line)
            line = KINDLE_SUPERSCRIPT_RE.sub(
                lambda match: match.group(1)
                + match.group(2).translate(KINDLE_SUPERSCRIPT_DIGITS),
                line,
            )
            line = KINDLE_FLAT_SUPERSCRIPT_RE.sub(r"\1²", line)
            line = KINDLE_CYRILLIC_PI_RE.sub("π", line)
            line = line.replace("‡", "±")
            line = KINDLE_APPROX_RE.sub(" ≈ ", line)
            line = KINDLE_APPROX_LEADING_RE.sub("≈", line)
            line = KINDLE_THETA_RE.sub("θ", line)
            # A math line ending in the OCR'd italic x often becomes "×.".
            line = KINDLE_TRAILING_X_RE.sub("x", line)
        lines.append(line)
    return "\n".join(lines)


def clean_kindle_page_text(text: str) -> str:
    """Remove Kindle reader chrome and OCR'd CJK noise from page text.

    The cached ``page-*.txt`` files are never modified; callers apply this to
    the raw text they read from the cache before returning it to the UI.
    """
    text = restore_kindle_math_symbols(text)
    lines: list[str] = []
    after_back_to = False
    for raw_line in str(text or "").splitlines():
        line = (
            raw_line.translate(KINDLE_FULLWIDTH_TRANSLATION)
            .replace("\u3000", " ")
        )
        line = KINDLE_CJK_RE.sub("", line).strip()
        if not line:
            after_back_to = False
            continue
        if after_back_to and re.fullmatch(r"[\d,]+", line):
            after_back_to = False
            continue
        after_back_to = False
        if KINDLE_BACK_TO_RE.fullmatch(line):
            after_back_to = True
            continue
        if any(pattern.search(line) for pattern in KINDLE_UI_LINE_RES):
            continue
        if KINDLE_TOOLBAR_RE.fullmatch(line):
            continue
        if re.fullmatch(r"[\W_]+", line):
            continue
        lines.append(line)
    return "\n".join(lines).strip()


KINDLE_DOCX_CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" '
    'ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/word/document.xml" ContentType="application/'
    'vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
    "</Types>"
)
KINDLE_DOCX_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/'
    'relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats'
    '.org/officeDocument/2006/relationships/officeDocument" '
    'Target="word/document.xml"/></Relationships>'
)
KINDLE_DOCX_INVALID_XML_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _kindle_docx_paragraph(
    text: str, *, heading: bool = False, page_break: bool = False
) -> str:
    value = KINDLE_DOCX_INVALID_XML_RE.sub("", str(text or ""))
    value = value.replace("\t", "    ")
    properties = (
        '<w:rPr><w:b/><w:sz w:val="32"/></w:rPr>' if heading else ""
    )
    paragraph_parts: list[str] = []
    if page_break:
        paragraph_parts.append("<w:pageBreakBefore/>")
    if heading:
        paragraph_parts.append("<w:keepNext/>")
    paragraph_properties = (
        f"<w:pPr>{''.join(paragraph_parts)}</w:pPr>"
        if paragraph_parts
        else ""
    )
    return (
        "<w:p>"
        + paragraph_properties
        + "<w:r>"
        + properties
        + '<w:t xml:space="preserve">'
        + xml_escape(value)
        + "</w:t></w:r></w:p>"
    )


def _kindle_docx_document(
    pages: list[tuple[int, str]], *, headings: bool = True
) -> str:
    body: list[str] = []
    for index, (page, text) in enumerate(pages):
        if headings:
            body.append(
                _kindle_docx_paragraph(
                    f"Page {page}", heading=True, page_break=index > 0
                )
            )
        for line in text.splitlines() or [""]:
            body.append(_kindle_docx_paragraph(line))
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/'
        'wordprocessingml/2006/main"><w:body>'
        + "".join(body)
        + "<w:sectPr/></w:body></w:document>"
    )


def _write_kindle_docx(
    path: Path, pages: list[tuple[int, str]], *, headings: bool = True
) -> None:
    """Write a minimal Word document containing one or more cached pages."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            archive.writestr(
                "[Content_Types].xml", KINDLE_DOCX_CONTENT_TYPES
            )
            archive.writestr("_rels/.rels", KINDLE_DOCX_RELS)
            archive.writestr(
                "word/document.xml",
                _kindle_docx_document(pages, headings=headings),
            )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _kindle_page_docx_path(asin: str, page: int) -> Path:
    return _kindle_cache_dir(asin) / f"page-{max(1, int(page))}.docx"


def _kindle_book_docx_path(asin: str) -> Path:
    return _kindle_cache_dir(asin) / "book.docx"


def _cached_kindle_pages(asin: str) -> list[tuple[int, str]]:
    pages: list[tuple[int, str]] = []
    for path in _kindle_cache_dir(asin).glob("page-*.txt"):
        match = re.fullmatch(r"page-(\d+)\.txt", path.name)
        if not match:
            continue
        try:
            page = int(match.group(1))
            text = path.read_text(encoding="utf-8")
        except (OSError, ValueError):
            continue
        pages.append((page, clean_kindle_page_text(text)))
    pages.sort(key=lambda item: item[0])
    return pages


def _rebuild_kindle_book_docx(asin: str) -> None:
    pages = _cached_kindle_pages(asin)
    path = _kindle_book_docx_path(asin)
    if not pages:
        path.unlink(missing_ok=True)
        return
    _write_kindle_docx(path, pages)


def _refresh_kindle_docx_cache(
    asin: str, page: int, text: str, *, update_book: bool = True
) -> None:
    """Paste one page into its own Word doc and optionally refresh the book."""
    clean_text = clean_kindle_page_text(text)
    _write_kindle_docx(
        _kindle_page_docx_path(asin, page),
        [(page, clean_text)],
        headings=False,
    )
    if update_book:
        _rebuild_kindle_book_docx(asin)


def _ensure_kindle_docx_cache(asin: str, page: int, text: str) -> None:
    """Backfill Word documents for page caches written before this feature."""
    page_docx = _kindle_page_docx_path(asin, page)
    if not page_docx.is_file():
        _write_kindle_docx(
            page_docx,
            [(page, clean_kindle_page_text(text))],
            headings=False,
        )
    if not _kindle_book_docx_path(asin).is_file():
        _rebuild_kindle_book_docx(asin)


def _read_kindle_docx_text(path: Path) -> str:
    """Read the paragraph text back out of one of the generated DOCX files."""
    try:
        with zipfile.ZipFile(path) as archive:
            document = archive.read("word/document.xml")
    except (OSError, KeyError, zipfile.BadZipFile):
        return ""
    try:
        root = ElementTree.fromstring(document)
    except ElementTree.ParseError:
        return ""
    namespace = (
        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    )
    paragraphs: list[str] = []
    for paragraph in root.iter(namespace + "p"):
        paragraphs.append(
            "".join(
                node.text or ""
                for node in paragraph.iter(namespace + "t")
            )
        )
    return "\n".join(paragraphs).strip()


def _cached_kindle_display_text(
    asin: str, page: int, raw_text: str
) -> str:
    """Return the page text from its Word cache, creating it if needed."""
    _ensure_kindle_docx_cache(asin, page, raw_text)
    text = _read_kindle_docx_text(_kindle_page_docx_path(asin, page))
    if text:
        # Re-run display filtering even when the text came from a Word cache
        # written before a filter improvement, so stale reader chrome in old
        # caches is hidden without rewriting the raw page-*.txt files.
        return clean_kindle_page_text(text)
    return clean_kindle_page_text(raw_text)


def open_kindle_reader(asin: str) -> dict:
    """Open/navigate Kindle Cloud Reader and report whether sign-in is needed."""
    clean = normalize_kindle_asin(asin)
    with _KINDLE_LOCK:
        result = _run_kindle_reader("open", clean, "current")
        # Assume the reader resumes at the cached page cursor. The first open
        # starts at page 1; later opens continue where the cached reader left.
        state = _load_kindle_state(clean)
        _set_kindle_state_title(state, str(result.get("title") or ""))
        state["browser_page"] = state["current_page"]
        _save_kindle_state(clean, state)
    screenshot = Path(str(result.pop("screenshot", "")))
    screenshot.unlink(missing_ok=True)
    result["asin"] = clean
    result["page"] = state["current_page"]
    result["percent"] = state["percent"]
    result["complete"] = bool(state.get("complete"))
    return result


def read_kindle_page(
    asin: str,
    direction: str = "current",
    force_browser: bool = False,
    cached_only: bool = False,
) -> dict:
    """Return a cached Kindle page or screenshot/OCR it from the browser.

    ``force_browser`` bypasses the cache and always drives Chrome one page in
    the requested direction. Load all contents uses it so every page is
    produced by real browser simulation.
    """
    clean = normalize_kindle_asin(asin)
    turn = str(direction or "current").strip().lower()
    if turn not in {"current", "next", "previous"}:
        raise ValueError("Expected direction to be current, next, or previous")
    screenshot: Path | None = None
    with _KINDLE_LOCK:
        state = _load_kindle_state(clean)
        current = int(state["current_page"])
        browser = max(1, int(state.get("browser_page") or current))
        if turn == "next":
            target = current + 1
        elif turn == "previous":
            target = max(1, current - 1)
        else:
            target = current

        if turn == "next" and not cached_only:
            current_text = _read_cached_kindle_page(clean, current)
            if current_text is not None:
                current_loc = parse_kindle_location(current_text)
                if current_loc["at_end"]:
                    page_loc = _record_kindle_progress(state, current_text)
                    state.update(current_page=current, browser_page=browser)
                    state["percent"] = 100.0
                    state["complete"] = True
                    _save_kindle_state(clean, state)
                    clean_text = _cached_kindle_display_text(
                        clean, current, current_text
                    )
                    return {
                        "ok": True,
                        "status": "end",
                        "asin": clean,
                        "page": current,
                        "cached": True,
                        "at_end": True,
                        "next_allowed": False,
                        "percent": state["percent"],
                        "complete": True,
                        "page_percent": page_loc["percent"],
                        "location": page_loc["location"],
                        "total": page_loc["total"],
                        "text": clean_text,
                        "words": len(clean_text.split()),
                    }

        cached = (
            None if force_browser else _read_cached_kindle_page(clean, target)
        )
        if cached is not None:
            # Cache hits never touch Chrome. The browser is moved lazily only
            # when an uncached page is requested.
            page_loc = _record_kindle_progress(state, cached)
            state.update(current_page=target, browser_page=browser)
            _save_kindle_state(clean, state)
            clean_text = _cached_kindle_display_text(
                clean, target, cached
            )
            return {
                "ok": True,
                "status": "ready",
                "asin": clean,
                "page": target,
                "cached": True,
                "percent": state.get("percent", 0.0),
                "complete": bool(state.get("complete")),
                "page_percent": page_loc["percent"],
                "location": page_loc["location"],
                "total": page_loc["total"],
                "at_end": page_loc["at_end"],
                "next_allowed": not page_loc["at_end"],
                "text": clean_text,
                "words": len(clean_text.split()),
            }

        if cached_only:
            return {
                "ok": True,
                "status": "miss",
                "asin": clean,
                "page": target,
                "cached": False,
                "percent": state.get("percent", 0.0),
                "complete": bool(state.get("complete")),
            }

        # Move the browser from its real page to the requested uncached page
        # in one CDP session, then capture it. Load-all always advances one
        # real page in the requested direction.
        if force_browser:
            steps = 1 if turn == "next" else -1 if turn == "previous" else 0
        else:
            steps = target - browser
        try:
            result = _run_kindle_reader(
                "capture", clean, "current", steps=steps
            )
            screenshot_value = str(result.pop("screenshot", "") or "")
            screenshot = Path(screenshot_value) if screenshot_value else None
            if result.get("status") == "login_required":
                result["asin"] = clean
                return result
            if screenshot is None or not screenshot.is_file():
                raise RuntimeError("The Kindle screenshot was not created")
            text = _ocr_kindle_screenshot(screenshot)
            if not text:
                raise RuntimeError(
                    "No text was recognized on the Kindle page. Make sure "
                    "the book is open in the Chrome window and try again."
                )
            _write_cached_kindle_page(
                clean, target, text, update_book=not force_browser
            )
            page_loc = _record_kindle_progress(state, text)
            state.update(current_page=target, browser_page=target)
            _set_kindle_state_title(state, str(result.get("title") or ""))
            _save_kindle_state(clean, state)
            clean_text = _cached_kindle_display_text(clean, target, text)
            result.update(
                ok=True,
                status="ready",
                asin=clean,
                page=target,
                cached=False,
                percent=state.get("percent", 0.0),
                complete=bool(state.get("complete")),
                page_percent=page_loc["percent"],
                location=page_loc["location"],
                total=page_loc["total"],
                at_end=page_loc["at_end"],
                next_allowed=not page_loc["at_end"],
                text=clean_text,
                words=len(clean_text.split()),
            )
            return result
        finally:
            if screenshot is not None:
                screenshot.unlink(missing_ok=True)


KINDLE_LOCATION_RE = re.compile(
    r"Location\s+([\d,]+)\s+of\s+([\d,]+)(?:\D{0,8}(\d{1,3})\s*%)?",
    re.IGNORECASE,
)
KINDLE_LOAD_ALL_MAX_PAGES = 5_000


def parse_kindle_location(text: str) -> dict:
    """Extract Kindle's "Location N of M · P%" line from OCR text."""
    match = KINDLE_LOCATION_RE.search(str(text or ""))
    if not match:
        return {
            "location": None,
            "total": None,
            "percent": None,
            "displayed_percent": None,
            "at_end": False,
        }
    try:
        location = int(match.group(1).replace(",", ""))
        total = int(match.group(2).replace(",", ""))
    except (TypeError, ValueError):
        return {
            "location": None,
            "total": None,
            "percent": None,
            "displayed_percent": None,
            "at_end": False,
        }
    displayed = None
    if match.group(3) is not None:
        try:
            displayed = int(match.group(3))
        except ValueError:
            displayed = None
    percent = None
    if total > 0:
        percent = round(min(100.0, max(0.0, location * 100.0 / total)), 2)
    at_end = False
    if displayed is not None and displayed >= 99:
        at_end = True
    if percent is not None and percent >= 98.5:
        at_end = True
    if total > 0 and location >= max(1, total - 20):
        at_end = True
    return {
        "location": location,
        "total": total,
        "percent": percent if percent is not None else displayed,
        "displayed_percent": displayed,
        "at_end": at_end,
    }


def _record_kindle_progress(state: dict, text: str) -> dict:
    """Keep the furthest loaded location/percentage in the state file."""
    loc = parse_kindle_location(text)
    if loc["percent"] is not None:
        state["percent"] = max(
            float(state.get("percent") or 0.0), float(loc["percent"])
        )
    if loc["location"] is not None:
        state["location"] = max(
            int(state.get("location") or 0), int(loc["location"])
        )
    if loc["total"] is not None:
        state["total"] = max(
            int(state.get("total") or 0), int(loc["total"])
        )
    if (
        state.get("location") is not None
        and state.get("total")
        and int(state["location"]) >= int(state["total"])
    ):
        state["percent"] = 100.0
        state["complete"] = True
    return loc


def _cached_kindle_page_count(asin: str) -> int:
    try:
        return len(list(_kindle_cache_dir(asin).glob("page-*.txt")))
    except OSError:
        return 0


def load_all_kindle_pages(
    asin: str, on_progress: Callable[[dict], None] | None = None
) -> dict:
    """Reload the book from the beginning and walk to the end with real turns."""
    clean = normalize_kindle_asin(asin)
    progress = on_progress or (lambda _info: None)

    # Load all contents always starts by navigating the real browser to the
    # book URL and jumping to the beginning through the table of contents.
    # Every page is then produced by a simulated arrow-key turn.
    navigation = _run_kindle_reader("restart", clean, "current")
    nav_screenshot = Path(str(navigation.pop("screenshot", "")))
    nav_screenshot.unlink(missing_ok=True)
    if navigation.get("status") == "login_required":
        return navigation
    with _KINDLE_LOCK:
        # Reload from scratch: drop the previous page cache and reset the page
        # cursor to the beginning reached through the table of contents.
        cache_dir = _kindle_cache_dir(clean)
        cache_dir.mkdir(parents=True, exist_ok=True)
        for path in cache_dir.glob("page-*.txt"):
            path.unlink(missing_ok=True)
        for path in cache_dir.glob("page-*.docx"):
            path.unlink(missing_ok=True)
        _kindle_book_docx_path(clean).unlink(missing_ok=True)
        state = _load_kindle_state(clean)
        _set_kindle_state_title(state, str(navigation.get("title") or ""))
        state.update(
            current_page=1,
            browser_page=1,
            percent=0.0,
            location=0,
            total=0,
            complete=False,
        )
        _save_kindle_state(clean, state)

    last_location: int | None = None
    last_text_hash = ""
    scanned = 0
    last_page = int(state["current_page"])
    reached_end = False

    result = read_kindle_page(clean, "current", force_browser=True)
    if result.get("status") == "login_required":
        return result
    text = str(result.get("text") or "")
    if not text:
        raise RuntimeError("The current Kindle page could not be read")
    loc = parse_kindle_location(text)
    last_location = loc["location"]
    last_text_hash = hashlib.sha1(text.encode("utf-8")).hexdigest()
    last_page = int(result.get("page") or last_page)
    scanned = 1
    with _KINDLE_LOCK:
        state = _load_kindle_state(clean)
    progress(
        {
            "asin": clean,
            "page": last_page,
            "cached": False,
            "location": loc["location"],
            "total": loc["total"],
            "percent": state["percent"],
            "pages": scanned,
            "cached_pages": _cached_kindle_page_count(clean),
        }
    )
    if loc["at_end"]:
        with _KINDLE_LOCK:
            state = _load_kindle_state(clean)
            state["percent"] = 100.0
            state["complete"] = True
            _save_kindle_state(clean, state)
        _rebuild_kindle_book_docx(clean)
        return {
            "ok": True,
            "status": "done",
            "asin": clean,
            "page": last_page,
            "pages": scanned,
            "cached_pages": _cached_kindle_page_count(clean),
            "percent": state["percent"],
            "complete": True,
        }

    for _ in range(KINDLE_LOAD_ALL_MAX_PAGES):
        step = read_kindle_page(clean, "next", force_browser=True)
        if step.get("status") == "login_required":
            return step
        if step.get("status") == "end":
            with _KINDLE_LOCK:
                state = _load_kindle_state(clean)
                state["percent"] = 100.0
                state["complete"] = True
                _save_kindle_state(clean, state)
            reached_end = True
            break
        text = str(step.get("text") or "")
        if not text:
            raise RuntimeError("A Kindle page could not be read")
        page = int(step.get("page") or last_page + 1)
        loc = parse_kindle_location(text)
        text_hash = hashlib.sha1(text.encode("utf-8")).hexdigest()
        if loc["at_end"]:
            last_page = page
            last_location = loc["location"]
            last_text_hash = text_hash
            scanned += 1
            with _KINDLE_LOCK:
                state = _load_kindle_state(clean)
                state["percent"] = 100.0
                state["complete"] = True
                _save_kindle_state(clean, state)
            progress(
                {
                    "asin": clean,
                    "page": page,
                    "cached": False,
                    "location": loc["location"],
                    "total": loc["total"],
                    "percent": state["percent"],
                    "pages": scanned,
                    "cached_pages": _cached_kindle_page_count(clean),
                }
            )
            reached_end = True
            break
        duplicate = False
        if loc["location"] is not None and last_location is not None:
            duplicate = loc["location"] <= last_location
        elif text_hash == last_text_hash:
            duplicate = True
        if duplicate:
            if not step.get("cached"):
                _kindle_page_path(clean, page).unlink(missing_ok=True)
                _kindle_page_docx_path(clean, page).unlink(missing_ok=True)
                _rebuild_kindle_book_docx(clean)
            with _KINDLE_LOCK:
                state = _load_kindle_state(clean)
                state.update(current_page=last_page, browser_page=last_page)
                _save_kindle_state(clean, state)
            raise RuntimeError(
                "The Kindle page did not advance. Make sure the book is "
                "open and signed in in Chrome, then try Load all "
                "contents again."
            )

        last_page = page
        last_location = loc["location"]
        last_text_hash = text_hash
        scanned += 1
        with _KINDLE_LOCK:
            state = _load_kindle_state(clean)
        progress(
            {
                "asin": clean,
                "page": page,
                "cached": False,
                "location": loc["location"],
                "total": loc["total"],
                "percent": state["percent"],
                "pages": scanned,
                "cached_pages": _cached_kindle_page_count(clean),
            }
        )

    with _KINDLE_LOCK:
        state = _load_kindle_state(clean)
        if reached_end:
            state["percent"] = 100.0
            state["complete"] = True
        _save_kindle_state(clean, state)
        final_percent = float(state["percent"])
        final_complete = bool(state.get("complete"))
    progress(
        {
            "asin": clean,
            "page": last_page,
            "cached": False,
            "percent": final_percent,
            "pages": scanned,
            "cached_pages": _cached_kindle_page_count(clean),
            "done": True,
        }
    )
    _rebuild_kindle_book_docx(clean)
    return {
        "ok": True,
        "status": "done",
        "asin": clean,
        "page": last_page,
        "pages": scanned,
        "cached_pages": _cached_kindle_page_count(clean),
        "percent": final_percent,
        "complete": final_complete,
    }


def close_kindle_reader() -> dict:
    """Close the Kindle Chrome window; the signed-in profile is kept."""
    with _KINDLE_LOCK:
        return _run_kindle_reader("close", "", "current")


__all__ = [
    "KINDLE_ASIN_RE",
    "KINDLE_DIR",
    "KINDLE_SCREENSHOT_DIR",
    "clean_kindle_page_text",
    "close_kindle_reader",
    "list_kindle_books",
    "normalize_kindle_asin",
    "open_kindle_reader",
    "read_kindle_page",
]

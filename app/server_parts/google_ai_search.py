"""Run Google AI Mode in headless Chrome and return one relevant URL.

The command follows the chat prompt literally: it opens google.com, tries the
AI Mode control, asks AI Mode for one raw URL, captures a screenshot, and OCRs
the screenshot with Apple's Vision framework. Browser automation itself runs in
a small Node script because Node has a built-in WebSocket client for Chrome's
DevTools protocol.

There is deliberately no fallback: the URL must come from OCR of the AI Mode
screenshot. If Google returns a robot page or reports that AI Mode is
unavailable, the command says so and returns no URL. Every browser/OCR step is
reported to the chat so the user can see what happened.
"""

from __future__ import annotations

from .core import *
from .exa import ExaMCPError, exa_advanced_search, exa_result_images

GOOGLE_AI_DIR = chat.CHAT_DIR / "google_ai_search"
GOOGLE_AI_SESSION_ROOT = GOOGLE_AI_DIR / "sessions"
GOOGLE_AI_SCRIPT = Path(__file__).with_name("google_ai_search.js")
OCR_SCRIPT = Path(__file__).with_name("ocr_image.swift")
_SESSION_KEY_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_SCREENSHOT_CLEANUP_LOCK = threading.Lock()


def _session_key(session_id: str) -> str:
    """Return a safe directory key for one browser-tab session."""
    value = str(session_id or "").strip()
    return value if _SESSION_KEY_RE.fullmatch(value) else "default"


def _google_ai_root(session_id: str = "") -> Path:
    """Per-session Chrome profile/state/screenshot directory.

    The old implementation kept one global Chrome thread for the whole
    process.  A per-session directory gives each chat tab its own browser
    thread, lock, and state file so two sessions can never continue each
    other's AI Mode conversation.
    """
    return GOOGLE_AI_SESSION_ROOT / _session_key(session_id)


def _keep_screenshots() -> bool:
    return os.environ.get(
        "GOOGLE_AI_KEEP_SCREENSHOTS", "0"
    ).strip().lower() in {"1", "true", "yes", "on"}


def _cleanup_screenshots(root: Path | None = None) -> int:
    """Delete captured AI Mode screenshots after the answer is extracted."""
    if _keep_screenshots():
        return 0
    removed = 0
    with _SCREENSHOT_CLEANUP_LOCK:
        target = root or GOOGLE_AI_DIR
        for path in target.glob("*.png"):
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
    return removed

URL_PATTERN = re.compile(
    r"https?://[^\s<>\"'\]}]+", re.IGNORECASE
)
BARE_DOMAIN_PATTERN = re.compile(
    r"(?<![\w@.-])(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"(?:com|org|net|edu|gov|mil|int|io|ai|co|dev|app|xyz|info|biz|me|tv|"
    r"fm|cc|ly|so|sh|gg|to|store|shop|online|site|tech|news|blog|us|uk|"
    r"ca|au|de|fr|jp|cn|in|br|ru|es|it|nl|se|no|fi|dk|ch|at|be|nz|sg|hk|"
    r"tw|kr|mx|ar|za)(?::\d{1,5})?(?:/[^\s<>\"'\]}]*)?",
    re.IGNORECASE,
)
URL_TRAILING_PUNCT = ".,;:!?'\"”’>"
INTERNAL_HOSTS = (
    "google.com",
    "googleusercontent.com",
    "gstatic.com",
    "googleapis.com",
    "schema.org",
    "w3.org",
)


def _clean_url(value: str) -> str:
    url = str(value or "").strip().strip("<>\"'")
    url = url.rstrip(URL_TRAILING_PUNCT)
    # OCR occasionally ends a URL with an ellipsis.
    if url.endswith("..."):
        url = url[:-3]
    # Keep balanced parentheses (for example a Wikipedia title such as
    # Dune_(novel)), but drop a closing bracket that only belongs to the
    # surrounding sentence.
    pairs = {")": "(", "]": "[", "}": "{"}
    while url and url[-1] in pairs:
        close = url[-1]
        opening = pairs[close]
        if url.count(opening) >= url.count(close):
            break
        url = url[:-1].rstrip(URL_TRAILING_PUNCT)
    return url


def _is_external_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"}:
        return False
    host = parsed.netloc.lower().split(":", 1)[0]
    if not host or "." not in host:
        return False
    for internal in INTERNAL_HOSTS:
        if host == internal or host.endswith("." + internal):
            return False
    return True


def extract_urls(text: str) -> list[str]:
    """Return external http(s) URLs mentioned in OCR or page text."""
    flattened = " ".join(str(text or "").split())
    urls: list[str] = []
    seen: set[str] = set()
    for match in URL_PATTERN.finditer(flattened):
        url = _clean_url(match.group(0))
        if url and _is_external_url(url) and url not in seen:
            seen.add(url)
            urls.append(url)
    for match in BARE_DOMAIN_PATTERN.finditer(flattened):
        start = match.start()
        if start > 0 and flattened[start - 1] == "@":
            continue
        url = _clean_url("https://" + match.group(0))
        if url and _is_external_url(url) and url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


def _run_node(
    question: str,
    screenshot_path: Path,
    log: Callable[[str], None] | None = None,
    mode: str = "auto",
    image_path: str = "",
    log_prefix: str = "google_ai_search",
) -> dict:
    node = shutil.which("node")
    if not node:
        return {"ok": False, "error": "Node.js is not installed"}
    screenshot_path.parent.mkdir(parents=True, exist_ok=True)
    log = log or (lambda _text: None)
    command = [
        node,
        str(GOOGLE_AI_SCRIPT),
        question,
        str(screenshot_path),
        str(mode or "auto"),
    ]
    if image_path:
        command.append(str(image_path))
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except OSError as exc:
        return {"ok": False, "error": f"Could not start Node.js: {exc}"}

    result: dict | None = None
    output_tail: list[str] = []

    def stop_process() -> None:
        try:
            process.kill()
        except OSError:
            pass

    # A stuck Chrome/CDP command must not block the whole Online fallback
    # chain.  The Node script has its own 70s watchdog and per-command CDP
    # timeout; this is the outer safety net.
    watchdog = threading.Timer(75.0, stop_process)
    watchdog.daemon = True
    watchdog.start()
    try:
        assert process.stdout is not None
        for raw_line in process.stdout:
            line = raw_line.strip()
            if not line:
                continue
            output_tail.append(line)
            del output_tail[:-40]
            if line.startswith("STEP "):
                # Stream each browser step while Chrome is still running so
                # the chat shows what is happening instead of a silent wait.
                log(f"[{log_prefix}: {line[5:].strip()}]")
            elif line.startswith("RESULT "):
                try:
                    payload = json.loads(line[7:])
                except json.JSONDecodeError:
                    payload = None
                if isinstance(payload, dict):
                    result = payload
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            stop_process()
    finally:
        watchdog.cancel()
        try:
            process.stdout.close()
        except OSError:
            pass

    if result is None:
        detail = "\n".join(output_tail[-12:])[-1000:]
        return {
            "ok": False,
            "error": (
                "Headless Chrome produced no final result"
                + (f": {detail}" if detail else "")
            ),
        }
    return result


def _ocr_screenshot(path: Path) -> str:
    swift = shutil.which("swift")
    if not swift or not OCR_SCRIPT.is_file():
        return ""
    try:
        process = subprocess.run(
            [swift, str(OCR_SCRIPT), str(path)],
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return ""
    if process.returncode != 0:
        return ""
    return process.stdout.strip()


ANSWER_STOP_MARKERS = (
    "Would you like to",
    "What would you like to",
    "AI can make mistakes",
    "AI responses may include mistakes",
    "Are you preparing",
    "Let me know if you'd like",
    "Sponsored",
    "AI Mode response is ready",
    "Skip to previous prompt",
    "All items removed from input context",
    "People also ask",
    "Related searches",
    "Sources",
)
ANSWER_BOILERPLATE_LINES = {
    "skip to main content",
    "accessibility help",
    "ai mode",
    "all",
    "images",
    "videos",
    "news",
    "more",
    "tools",
    "short videos",
    "forums",
    "shopping",
    "sign in",
    "search results",
}
ANSWER_CITATION_LABELS = {
    "wikipedia",
    "youtube",
    "reddit",
    "quora",
    "facebook",
    "x",
    "linkedin",
    "instagram",
    "medium",
    "esquire",
    "men's health",
    "abebooks",
    "japantravel",
    "oanda",
    "navsea (.mil)",
    "日本銀行ホームページ",
    "bank of japan",
    "unesco world heritage centre",
    "japan national tourism organization",
    "fuji mountain guides",
    "worldatlas",
}
KEY_VALUE_LINE = re.compile(
    r"^(?P<label>[A-Z][A-Za-z0-9 /&()'’.-]{1,40}):\s*(?P<value>.+)$"
)
BULLET_LINE = re.compile(r"^[-*•]\s*(.+)$")
CONVERSION_WIDGET_START = re.compile(
    r"^\d+\s+[A-Za-z][A-Za-z ]{0,30}\s+equals$", re.IGNORECASE
)


def _normalized_answer_line(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


CODE_UI_LABEL_RE = re.compile(
    r"^(?:python|py|javascript|js|typescript|ts|bash|sh|shell|sql|go|golang|"
    r"rust|php|java|c|c\+\+|cpp|html|css|json|yaml|yml|ruby|rb|kotlin|swift|"
    r"scala|r|matlab|powershell)$",
    re.IGNORECASE,
)
CODE_PLACEHOLDER_MARK = "[[GOOGLE_AI_CODE_BLOCK_"


def _nearest_nonempty(lines: list[str], index: int, step: int) -> str:
    position = index + step
    while 0 <= position < len(lines):
        if lines[position]:
            return lines[position]
        position += step
    return ""


def _strip_code_ui_lines(lines: list[str]) -> list[str]:
    output: list[str] = []
    for index, line in enumerate(lines):
        normalized = line.strip().casefold()
        if (
            normalized.startswith("use code with caution")
            or normalized in {"copy", "copy code"}
        ):
            continue
        if CODE_UI_LABEL_RE.fullmatch(line.strip()):
            previous = _nearest_nonempty(lines, index, -1)
            following = _nearest_nonempty(lines, index, 1)
            if (
                CODE_PLACEHOLDER_MARK in previous
                or CODE_PLACEHOLDER_MARK in following
            ):
                continue
        output.append(line)
    return output


def _filter_widget_lines(lines: list[str]) -> list[str]:
    """Drop interactive conversion/chart widgets from the text answer."""
    filtered: list[str] = []
    skipping = False
    for line in lines:
        if skipping:
            if "disclaimer" in line.casefold():
                skipping = False
            continue
        if CONVERSION_WIDGET_START.match(line):
            skipping = True
            continue
        filtered.append(line)
    return filtered


def _strip_citation_suffix(value: str) -> str:
    text = value.strip()
    for label in sorted(ANSWER_CITATION_LABELS, key=len, reverse=True):
        suffix = " " + label
        if text.casefold().endswith(suffix):
            text = text[: -len(suffix)].rstrip()
            break
    return re.sub(r"\s+\+\d+$", "", text).strip()


def _markdown_table(rows: list[str]) -> str:
    parsed: list[list[str]] = []
    for row in rows:
        cells = [_strip_citation_suffix(cell) for cell in row.split("\t")]
        parsed.append(cells)
    width = max(len(row) for row in parsed)
    parsed = [row + [""] * (width - len(row)) for row in parsed]
    escaped = [
        [cell.replace("|", "\\|") for cell in row] for row in parsed
    ]
    header = escaped[0]
    output = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in escaped[1:]:
        output.append("| " + " | ".join(row) + " |")
    return "\n".join(output)


def _format_answer_lines(lines: list[str]) -> str:
    """Turn Google's line soup into paragraphs, bullets, and tables."""
    lines = _filter_widget_lines(lines)

    def table_start(index: int) -> bool:
        return (
            index + 1 < len(lines)
            and "\t" in lines[index]
            and "\t" in lines[index + 1]
        )

    def kv_start(index: int) -> bool:
        return (
            index + 1 < len(lines)
            and bool(KEY_VALUE_LINE.match(lines[index]))
            and bool(KEY_VALUE_LINE.match(lines[index + 1]))
        )

    def bullet_start(index: int) -> bool:
        return bool(BULLET_LINE.match(lines[index]))

    def heading_start(index: int) -> bool:
        if index + 1 >= len(lines):
            return False
        line = lines[index].strip()
        next_line = lines[index + 1].strip()
        if not line or not next_line:
            return False
        words = line.split()
        if not (2 <= len(words) <= 8):
            return False
        if line.endswith((".", "!", "?", ":", ";")):
            return False
        if not line[0].isupper():
            return False
        last_word = re.sub(r"[^a-z]", "", words[-1].casefold())
        if last_word in {
            "a", "an", "the", "and", "or", "of", "in", "on", "for", "to",
            "with", "from", "by", "at", "as", "is", "are", "was", "were",
        }:
            return False
        if len(next_line.split()) < 8:
            return False
        return not (
            table_start(index) or kv_start(index) or bullet_start(index)
        )

    blocks: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line:
            index += 1
            continue
        if table_start(index):
            rows: list[str] = []
            while index < len(lines) and "\t" in lines[index]:
                rows.append(lines[index])
                index += 1
            blocks.append(_markdown_table(rows))
            continue
        if kv_start(index):
            items: list[str] = []
            while index < len(lines) and KEY_VALUE_LINE.match(lines[index]):
                match = KEY_VALUE_LINE.match(lines[index])
                assert match is not None
                items.append(
                    f"- **{match.group('label').strip()}:** "
                    f"{_strip_citation_suffix(match.group('value'))}"
                )
                index += 1
            blocks.append("\n".join(items))
            continue
        if bullet_start(index):
            items = []
            while index < len(lines) and BULLET_LINE.match(lines[index]):
                match = BULLET_LINE.match(lines[index])
                assert match is not None
                items.append(f"- {match.group(1).strip()}")
                index += 1
            blocks.append("\n".join(items))
            continue
        if heading_start(index):
            blocks.append(f"### {line.strip()}")
            index += 1
            continue

        paragraph: list[str] = []
        while index < len(lines):
            current = lines[index]
            if not current:
                break
            if paragraph and (
                table_start(index)
                or kv_start(index)
                or bullet_start(index)
                or heading_start(index)
            ):
                break
            paragraph.append(current.replace("\t", " "))
            index += 1
        text = " ".join(paragraph)
        text = re.sub(r"\s+", " ", text).strip()
        text = _strip_citation_suffix(text)
        if text:
            blocks.append(text)
    return "\n\n".join(blocks)


def clean_ai_mode_answer(raw: str, question: str = "") -> str:
    """Strip Google chrome and format the AI Mode answer body."""
    text = str(raw or "").replace("\r\n", "\n").replace("\r", "\n")
    if question:
        text = re.sub(
            r"(?is)^AI Mode reply for\s+"
            + re.escape(question)
            + r"\s*:?\s*",
            "",
            text.strip(),
            count=1,
        )
    lines: list[str] = []
    for raw_line in text.split("\n"):
        had_highlight_marker = (
            "[Highlight start]" in raw_line or "[Highlight end]" in raw_line
        )
        line = (
            raw_line.replace("[Highlight start]", "")
            .replace("[Highlight end]", "")
            .strip()
        )
        if not line and had_highlight_marker:
            continue
        line = re.sub(r" +", " ", line)
        if re.match(r"(?i)^AI Mode reply for\b", line):
            continue
        if re.match(r"(?i)^You sent:\s*\d+\s+images?$", line):
            continue
        if re.match(r"(?i)^AI Mode Conversation$", line):
            continue
        lines.append(line)

    lines = _strip_code_ui_lines(lines)

    start = 0
    question_line = _normalized_answer_line(question)
    for index, line in enumerate(lines):
        if question_line and _normalized_answer_line(line) == question_line:
            start = index + 1
            break
    else:
        for index, line in enumerate(lines):
            if _normalized_answer_line(line) == "search results":
                start = index + 1
                break

    output: list[str] = []
    for line in lines[start:]:
        normalized = _normalized_answer_line(line)
        if any(
            normalized.startswith(_normalized_answer_line(marker))
            for marker in ANSWER_STOP_MARKERS
        ):
            break
        if not line:
            if output and output[-1] != "":
                output.append("")
            continue
        if normalized in ANSWER_BOILERPLATE_LINES:
            continue
        if normalized in ANSWER_CITATION_LABELS:
            if output and output[-1] != "":
                output.append("")
            continue
        if re.fullmatch(r"\+\d+", line):
            continue
        output.append(line)

    while output and not output[0]:
        output.pop(0)
    while output and not output[-1]:
        output.pop()
    formatted = _format_answer_lines(output)
    formatted = re.sub(r"[ \t]+([.,;:!?])", r"\1", formatted)
    return formatted.strip()


CACHE_VERSION = 11


def _normalize_code_language(value: object) -> str:
    language = re.sub(r"[^A-Za-z0-9+#._-]", "", str(value or "").lower())
    aliases = {
        "js": "javascript",
        "ts": "typescript",
        "sh": "bash",
        "shell": "bash",
        "py": "python",
        "rb": "ruby",
        "yml": "yaml",
        "c++": "cpp",
    }
    return aliases.get(language, language)


def _fenced_code_block(text: str, language: str = "") -> str:
    body = str(text or "").strip("\n")
    runs = re.findall(r"`+", body)
    longest = max((len(run) for run in runs), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{language}\n{body}\n{fence}"


def _insert_code_blocks(answer: str, code_blocks: object) -> tuple[str, int]:
    answer = str(answer or "")
    if not isinstance(code_blocks, list):
        return answer, 0
    inserted = 0
    missing: list[str] = []
    for index, block in enumerate(code_blocks):
        if not isinstance(block, dict):
            continue
        text = str(block.get("text") or "").strip("\n")
        if not text:
            continue
        placeholder = f"[[GOOGLE_AI_CODE_BLOCK_{index}]]"
        fenced = _fenced_code_block(
            text, _normalize_code_language(block.get("language"))
        )
        if placeholder in answer:
            answer = answer.replace(
                placeholder, "\n\n" + fenced + "\n\n"
            )
            inserted += 1
        else:
            missing.append(fenced)
    if missing:
        answer = (
            answer.rstrip()
            + "\n\n### Code\n\n"
            + "\n\n".join(missing)
        )
        inserted += len(missing)
    answer = re.sub(r"\[\[GOOGLE_AI_CODE_BLOCK_\d+\]\]", "", answer)
    answer = re.sub(r"\n{3,}", "\n\n", answer)
    return answer.strip(), inserted


IMAGE_REQUEST_COUNT_RE = re.compile(
    r"\b(\d+)\s+(?:images?|photos?|pictures?)\b", re.IGNORECASE
)
IMAGE_NOUN_RE = re.compile(
    r"\b(?:images?|photos?|pictures?)\b", re.IGNORECASE
)
IMAGE_ACTION_RE = re.compile(
    r"\b(?:with|show|include|display|give|find|add|need|want)\b",
    re.IGNORECASE,
)
INFO_QUESTION_RE = re.compile(
    r"^\s*(?:tell me about|what is|what are|who is|who was|describe|where is|show me)\b",
    re.IGNORECASE,
)
NON_IMAGE_QUESTION_RE = re.compile(
    r"\b(?:code|function|algorithm|python|javascript|rust|golang|php|sql|"
    r"error|stock|price|news|translate|math|equation)\b",
    re.IGNORECASE,
)


def _requested_image_count(question: str) -> int:
    match = IMAGE_REQUEST_COUNT_RE.search(question)
    if match:
        try:
            return max(1, min(int(match.group(1)), 6))
        except ValueError:
            return 3
    if IMAGE_NOUN_RE.search(question) and IMAGE_ACTION_RE.search(question):
        return 3
    if (
        INFO_QUESTION_RE.search(question)
        and not NON_IMAGE_QUESTION_RE.search(question)
    ):
        return 6
    return 0


def _image_query(question: str) -> str:
    query = re.sub(
        r"(?i)\b(?:with|including)\s+\d+\s+(?:images?|photos?|pictures?)\b",
        "",
        question,
    )
    query = re.sub(
        r"(?i)\b(?:with|including)\s+(?:images?|photos?|pictures?)\b",
        "",
        query,
    )
    query = re.sub(
        r"(?i)\b(?:show|give|include|display|add)\s+(?:me\s+)?"
        r"(?:\d+\s+)?(?:images?|photos?|pictures?)\b(?:\s+of)?",
        "",
        query,
    )
    query = IMAGE_REQUEST_COUNT_RE.sub("", query)
    query = re.sub(r"(?i)\s+with\s*$", "", query)
    query = re.sub(r"\s+", " ", query).strip(" ,.;:")
    return query or question


def _lookup_images(query: str, count: int) -> tuple[list[dict], str]:
    try:
        cards = exa_advanced_search(
            query,
            num_results=max(6, count * 2),
            search_type="auto",
        )
        return exa_result_images(cards, limit=count), ""
    except Exception as exc:
        # Image lookup is supplementary; never break the answer for it.
        return [], str(exc)


def _normalize_images(images: object, limit: int) -> list[dict]:
    if not isinstance(images, list):
        return []
    output: list[dict] = []
    seen: set[str] = set()
    for item in images:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url or not re.match(r"^https?://", url, re.IGNORECASE):
            continue
        if url in seen:
            continue
        seen.add(url)
        output.append(
            {
                "url": url,
                "title": " ".join(str(item.get("title") or "Image").split()),
                "source": str(item.get("source") or "").strip(),
            }
        )
        if len(output) >= limit:
            break
    return output


def _format_images_markdown(images: object) -> str:
    if not isinstance(images, list):
        return ""
    blocks: list[str] = []
    for item in images:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url or not re.match(r"^https?://", url, re.IGNORECASE):
            continue
        title = " ".join(str(item.get("title") or "Image").split())
        title = title.replace("[", "(").replace("]", ")")
        image_url = (
            url.replace(" ", "%20")
            .replace("(", "%28")
            .replace(")", "%29")
            .replace("[", "%5B")
            .replace("]", "%5D")
        )
        block = f"![{title}]({image_url})"
        source = str(item.get("source") or "").strip()
        if source:
            source_url = (
                source.replace(" ", "%20")
                .replace("(", "%28")
                .replace(")", "%29")
            )
            block += f"\n\n[Source: {title}]({source_url})"
        blocks.append(block)
    if not blocks:
        return ""
    return "### Images\n\n" + "\n\n".join(blocks)


def source_target_url(value: str) -> str:
    """Return the publisher URL behind a Google redirect source link."""
    url = _clean_url(value)
    try:
        parsed = urlparse(url)
    except ValueError:
        return url
    host = parsed.netloc.lower().split(":", 1)[0]
    if host in {"google.com", "www.google.com"} and parsed.path in {
        "/goto",
        "/url",
    }:
        query = parse_qs(parsed.query)
        for key in ("url", "q", "u"):
            candidates = query.get(key) or []
            for candidate in candidates:
                target = _clean_url(candidate)
                if _is_external_url(target):
                    return target
    return url


def _is_source_link(url: str) -> bool:
    """Accept direct publisher links and Google source redirectors.

    AI Mode sometimes wraps a publisher in an opaque
    ``/goto?url=<encrypted>`` redirect that cannot be decoded in Python.
    The redirect is still a valid source link (and the article fetcher can
    follow it), so keep it in the interactive source list.
    """
    if _is_external_url(url):
        return True
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    host = parsed.netloc.lower().split(":", 1)[0]
    if host not in {"google.com", "www.google.com"}:
        return False
    if parsed.path not in {"/goto", "/url"}:
        return False
    query = parse_qs(parsed.query)
    return any(query.get(key) for key in ("url", "q", "u"))


def _normalize_web_sources(sources: object) -> list[dict]:
    """Normalize AI Mode source links for the interactive source list."""
    if not isinstance(sources, list):
        return []
    items: list[dict] = []
    seen: set[str] = set()
    for item in sources:
        if not isinstance(item, dict):
            continue
        link = _clean_url(item.get("url") or item.get("link") or "")
        if not link or not _is_source_link(link):
            continue
        if link in seen:
            continue
        seen.add(link)
        title = " ".join(str(item.get("title") or "").split())
        target = source_target_url(link)
        if target != link:
            site = urlparse(target).netloc
        else:
            site = urlparse(link).netloc
        items.append(
            {
                "index": len(items) + 1,
                "title": title or site or link,
                "link": link,
                "site": site,
                "summary": "",
                "paragraphs": [],
            }
        )
        if len(items) >= 12:
            break
    return items


def _sources_from_answer(answer: str) -> list[dict]:
    """Recover the appended ``### Sources`` markdown for cached answers."""
    sources: list[dict] = []
    in_sources = False
    for raw_line in str(answer or "").splitlines():
        line = raw_line.strip()
        if line.casefold() in {"### sources", "**sources**", "sources:"}:
            in_sources = True
            continue
        if not in_sources:
            continue
        match = re.match(
            r"^[-*]\s+\[([^\]]+)\]\((https?://[^\s)]+)\)\s*$",
            line,
            re.IGNORECASE,
        )
        if not match:
            continue
        sources.append({"title": match.group(1), "url": match.group(2)})
    return _normalize_web_sources(sources)


def _format_sources_markdown(sources: object) -> str:
    if not isinstance(sources, list):
        return ""
    lines: list[str] = []
    seen: set[str] = set()
    for item in sources:
        if not isinstance(item, dict):
            continue
        title = " ".join(str(item.get("title") or "").split())
        url = str(item.get("url") or "").strip()
        if not url or not re.match(r"^https?://", url, re.IGNORECASE):
            continue
        if url in seen:
            continue
        seen.add(url)
        title = (title or "Source").replace("[", "(").replace("]", ")")
        url = (
            url.replace(" ", "%20")
            .replace("(", "%28")
            .replace(")", "%29")
        )
        lines.append(f"- [{title}]({url})")
    if not lines:
        return ""
    return "### Sources\n\n" + "\n".join(lines)


def _answer_cache_path(question: str) -> Path:
    key = hashlib.md5(question.strip().casefold().encode("utf-8")).hexdigest()
    return GOOGLE_AI_DIR / "answers" / f"{key}.json"


def _cache_ttl_seconds() -> int:
    try:
        return max(0, int(os.environ.get("GOOGLE_AI_CACHE_TTL_SECONDS", "0")))
    except ValueError:
        return 0


def _load_cached_answer(question: str) -> dict | None:
    ttl = _cache_ttl_seconds()
    if ttl <= 0:
        return None
    path = _answer_cache_path(question)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    if int(data.get("cache_version") or 0) != CACHE_VERSION:
        return None
    saved_at = float(data.get("saved_at") or 0)
    answer = str(data.get("answer") or "").strip()
    if not answer or time.time() - saved_at > ttl:
        return None
    cached_sources = _normalize_web_sources(data.get("sources"))
    if not cached_sources:
        cached_sources = _sources_from_answer(answer)
    data["sources"] = cached_sources
    return data


def _save_cached_answer(
    question: str, answer: str, sources: object = None
) -> None:
    if _cache_ttl_seconds() <= 0:
        return
    path = _answer_cache_path(question)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "cache_version": CACHE_VERSION,
                    "question": question,
                    "answer": answer,
                    "sources": _normalize_web_sources(sources),
                    "saved_at": time.time(),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    except OSError:
        return


AI_THREAD_TTL_SECONDS = 30 * 60


def _chrome_state_path(session_id: str = "") -> Path:
    return _google_ai_root(session_id) / "chrome-state.json"


def _read_chrome_state(session_id: str = "") -> dict | None:
    try:
        data = json.loads(
            _chrome_state_path(session_id).read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _write_chrome_state(session_id: str, data: dict) -> None:
    path = _chrome_state_path(session_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError:
        pass


def _active_ai_thread(session_id: str = "") -> bool:
    data = _read_chrome_state(session_id)
    thread = data.get("ai_thread") if isinstance(data, dict) else None
    if not isinstance(thread, dict) or not thread.get("active"):
        return False
    try:
        last_activity = float(thread.get("last_activity") or 0)
    except (TypeError, ValueError):
        return False
    return time.time() - last_activity < AI_THREAD_TTL_SECONDS


def _reset_ai_thread(session_id: str = "") -> None:
    data = _read_chrome_state(session_id) or {}
    data["ai_thread"] = {
        "active": False,
        "last_activity": time.time(),
    }
    _write_chrome_state(session_id, data)


def invalidate_google_ai_thread(session_id: str = "") -> None:
    """Mark this session's browser thread unusable without deleting Chrome.

    Called when the canonical conversation is reset or changes topic.  The
    detached Chrome process and profile stay warm for a future thread, but the
    page is no longer treated as the current conversation.
    """
    if not _chrome_state_path(session_id).is_file():
        return
    _reset_ai_thread(session_id)


def close_google_ai_session(session_id: str = "") -> None:
    """Stop this session's Chrome and remove its provider-side state."""
    key = _session_key(session_id)
    if key == "default":
        return
    path = _chrome_state_path(session_id)
    data = _read_chrome_state(session_id) or {}
    try:
        pid = int(data.get("pid") or 0)
    except (TypeError, ValueError):
        pid = 0
    if pid > 0:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        shutil.rmtree(_google_ai_root(session_id), ignore_errors=True)
    except OSError:
        pass


def google_ai_search(
    question: str,
    log: Callable[[str], None] | None = None,
    *,
    session_id: str = "",
    allow_native: bool = True,
) -> dict:
    """Run the /google_ai_search workflow and return the full AI Mode answer.

    ``allow_native`` is the app-owned fence.  When it is false, the caller has
    decided that the stored browser thread no longer belongs to the current
    session/turn/revision, so a fresh thread starts even if Chrome still has an
    old AI Mode page open.

    The question must already be the short, standalone question produced by the
    app's context-rewrite layer.  No conversation transcript or context prompt
    is sent to AI Mode.
    """
    question = " ".join(str(question or "").split())
    if not question:
        raise ValueError("Missing question")
    log = log or (lambda _text: None)
    steps: list[str] = []

    def add_step(message: str) -> None:
        steps.append(message)
        log(f"[google_ai_search: {message}]")

    force_new = False
    reset_only = False
    new_match = re.match(r"(?i)^(?:--new|new)[:\s]+(.+)$", question)
    if new_match:
        force_new = True
        question = new_match.group(1).strip()
    elif question.casefold() in {"new", "reset"}:
        reset_only = True

    if reset_only:
        _reset_ai_thread(session_id)
        add_step("Reset the current Google AI Mode thread.")
        return {
            "answer": (
                "Started a new Google AI Mode thread. Ask your next question "
                "with /google_ai_search <question>."
            ),
            "screenshot": "",
            "ai_mode_available": True,
            "blocked": False,
            "cached": False,
            "complete": True,
            "steps": steps,
        }

    native_available = bool(
        allow_native and not force_new and _active_ai_thread(session_id)
    )
    if force_new:
        add_step("Starting a new Google AI Mode thread as requested.")
    elif native_available:
        add_step("An active AI Mode thread exists; continuing it for this question.")
    elif not allow_native:
        add_step(
            "The canonical session fence changed; starting a new Google AI "
            "Mode thread instead of continuing the previous one."
        )

    cached = (
        None
        if force_new or native_available
        else _load_cached_answer(question)
    )
    if cached is not None:
        add_step("Found a cached AI Mode answer for this question.")
        add_step("Returning the cached answer without starting Chrome.")
        return {
            "answer": str(cached.get("answer") or ""),
            "screenshot": "",
            "ai_mode_available": True,
            "blocked": False,
            "cached": True,
            "complete": True,
            "images": [],
            "sources": list(cached.get("sources") or []),
            "steps": steps,
        }

    digest = hashlib.md5(question.encode("utf-8")).hexdigest()[:16]
    storage_root = _google_ai_root(session_id)
    screenshot_path = storage_root / f"{digest}.png"
    screenshot_path.parent.mkdir(parents=True, exist_ok=True)

    add_step("Launching headless Chrome for Google AI Mode.")
    result = _run_node(
        question,
        screenshot_path,
        log=log,
        mode="new" if force_new or not native_available else "auto",
    )
    removed_screenshots = _cleanup_screenshots(storage_root)
    if removed_screenshots:
        add_step(
            f"Cleaned up {removed_screenshots} AI Mode screenshot(s) after "
            "capturing the answer."
        )
        result["screenshot"] = ""

    if not result.get("ok"):
        reason = str(result.get("error") or "Headless Chrome failed")
        add_step(f"Stopped without an answer: {reason}.")
        _reset_ai_thread(session_id)
        return {
            "answer": "",
            "reason": reason,
            "screenshot": str(result.get("screenshot") or ""),
            "steps": steps,
        }

    if result.get("blocked"):
        reason = str(
            result.get("reason")
            or "Google returned a robot/unusual-traffic page."
        )
        add_step(f"Stopped without an answer: {reason}")
        _reset_ai_thread(session_id)
        return {
            "answer": "",
            "reason": reason,
            "screenshot": str(result.get("screenshot") or ""),
            "steps": steps,
        }

    if result.get("ai_mode_available") is False:
        reason = str(
            result.get("reason")
            or "Google AI Mode is not currently available."
        )
        add_step(f"Stopped without an answer: {reason}")
        _reset_ai_thread(session_id)
        return {
            "answer": "",
            "reason": reason,
            "screenshot": str(result.get("screenshot") or ""),
            "steps": steps,
        }

    raw_answer = str(result.get("answer_text") or "")
    add_step(f"Received {len(raw_answer)} characters of raw AI Mode page text.")
    answer = clean_ai_mode_answer(raw_answer, question)
    if not answer:
        reason = "AI Mode did not return any answer text."
        add_step(f"Stopped without an answer: {reason}")
        _reset_ai_thread(session_id)
        return {
            "answer": "",
            "reason": reason,
            "screenshot": str(result.get("screenshot") or ""),
            "steps": steps,
        }

    add_step(f"Cleaned the AI Mode answer to {len(answer)} characters.")
    answer, inserted_code_blocks = _insert_code_blocks(
        answer, result.get("code_blocks")
    )
    if inserted_code_blocks:
        add_step(
            f"Inserted {inserted_code_blocks} fenced code block(s)."
        )
    requested_images = _requested_image_count(question)
    images: list[dict] = []
    if requested_images:
        add_step(
            f"Question asked for {requested_images} image(s); preparing carousel."
        )
        images = _normalize_images(
            result.get("carousel_images"), requested_images
        )
        if images:
            add_step(
                f"Captured {len(images)} carousel image(s) from Google AI Mode."
            )
        else:
            add_step(
                "Google AI Mode exposed no carousel images; looking up images."
            )
            fallback_images, image_error = _lookup_images(
                _image_query(question), requested_images
            )
            images = _normalize_images(fallback_images, requested_images)
            if images:
                add_step(
                    f"Prepared {len(images)} image(s) for the carousel."
                )
            else:
                add_step(
                    "No images were found"
                    + (f": {image_error}" if image_error else ".")
                )

    sources_markdown = _format_sources_markdown(result.get("sources"))
    if sources_markdown:
        answer = answer.rstrip() + "\n\n" + sources_markdown
        source_count = sources_markdown.count("\n- ")
        add_step(f"Appended {source_count} clickable source link(s).")
    web_sources = _normalize_web_sources(result.get("sources"))
    if not web_sources:
        web_sources = _sources_from_answer(answer)
    if web_sources:
        add_step(
            f"Prepared {len(web_sources)} source(s) for the learnable "
            "source list."
        )
    answer_complete = result.get("answer_complete") is not False
    is_followup = bool(result.get("followup"))
    cache_enabled = _cache_ttl_seconds() > 0
    if not answer_complete:
        add_step(
            "Skipped caching because the AI Mode completion marker was not "
            "detected; the answer may be incomplete."
        )
    elif is_followup:
        add_step(
            "Skipped caching the thread-dependent follow-up answer."
        )
    elif cache_enabled:
        _save_cached_answer(question, answer, web_sources)
        add_step("Cached the answer for future identical questions.")
    else:
        add_step(
            "Answer cache is disabled; not caching "
            "(set GOOGLE_AI_CACHE_TTL_SECONDS to enable)."
        )
    add_step("Returning the full AI Mode answer text.")
    return {
        "answer": answer,
        "cached": False,
        "complete": answer_complete,
        "followup": bool(result.get("followup")),
        "native_thread": native_available,
        "session_id": session_id,
        "images": images,
        "sources": web_sources,
        "screenshot": str(result.get("screenshot") or ""),
        "ai_mode_available": True,
        "blocked": False,
        "steps": steps,
    }

def google_ai_image_search(
    image_path: str,
    question: str = "",
    log: Callable[[str], None] | None = None,
    *,
    session_id: str = "",
) -> dict:
    """Upload one local image to Google AI Mode and return its answer."""
    path = Path(str(image_path or "")).expanduser()
    if not path.is_file():
        raise ValueError(f"Image file not found: {path}")
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        raise ValueError(
            "Supported image formats are PNG, JPEG, WebP, and GIF."
        )
    question = " ".join(str(question or "").split())
    log = log or (lambda _text: None)
    steps: list[str] = []

    def add_step(message: str) -> None:
        steps.append(message)
        log(f"[google_ai_image_search: {message}]")

    add_step(f"Preparing to upload {path.name} to Google AI Mode.")
    if question:
        add_step("A chat question will be submitted with the image.")
    try:
        stat = path.stat()
        key = f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    except OSError as exc:
        raise ValueError(f"Could not read the image: {exc}") from exc
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()[:16]
    storage_root = _google_ai_root(session_id)
    screenshot_path = storage_root / f"image-{digest}.png"
    screenshot_path.parent.mkdir(parents=True, exist_ok=True)

    add_step("Launching headless Chrome for Google AI Mode image search.")
    result = _run_node(
        question,
        screenshot_path,
        log=log,
        mode="new",
        image_path=str(path),
        log_prefix="google_ai_image_search",
    )
    removed_screenshots = _cleanup_screenshots(storage_root)
    if removed_screenshots:
        add_step(
            f"Cleaned up {removed_screenshots} AI Mode screenshot(s) after "
            "capturing the answer."
        )
        result["screenshot"] = ""

    if not result.get("ok"):
        reason = str(result.get("error") or "Headless Chrome failed")
        add_step(f"Stopped without an answer: {reason}.")
        _reset_ai_thread(session_id)
        return {
            "answer": "",
            "reason": reason,
            "screenshot": str(result.get("screenshot") or ""),
            "steps": steps,
            "image_path": str(path),
        }

    if result.get("blocked"):
        reason = str(
            result.get("reason")
            or "Google returned a robot/unusual-traffic page."
        )
        add_step(f"Stopped without an answer: {reason}")
        _reset_ai_thread(session_id)
        return {
            "answer": "",
            "reason": reason,
            "screenshot": str(result.get("screenshot") or ""),
            "steps": steps,
            "image_path": str(path),
        }

    if result.get("ai_mode_available") is False:
        reason = str(
            result.get("reason")
            or "Google AI Mode is not currently available."
        )
        add_step(f"Stopped without an answer: {reason}")
        _reset_ai_thread(session_id)
        return {
            "answer": "",
            "reason": reason,
            "screenshot": str(result.get("screenshot") or ""),
            "steps": steps,
            "image_path": str(path),
        }

    raw_answer = str(result.get("answer_text") or "")
    add_step(f"Received {len(raw_answer)} characters of raw AI Mode page text.")
    answer = clean_ai_mode_answer(raw_answer, question)
    if not answer:
        reason = "AI Mode did not return any answer text for the image."
        add_step(f"Stopped without an answer: {reason}")
        _reset_ai_thread(session_id)
        return {
            "answer": "",
            "reason": reason,
            "screenshot": str(result.get("screenshot") or ""),
            "steps": steps,
            "image_path": str(path),
        }

    add_step(f"Cleaned the AI Mode image answer to {len(answer)} characters.")
    answer, inserted_code_blocks = _insert_code_blocks(
        answer, result.get("code_blocks")
    )
    if inserted_code_blocks:
        add_step(f"Inserted {inserted_code_blocks} fenced code block(s).")
    sources_markdown = _format_sources_markdown(result.get("sources"))
    if sources_markdown:
        answer = answer.rstrip() + "\n\n" + sources_markdown
        source_count = sources_markdown.count("\n- ")
        add_step(f"Appended {source_count} clickable source link(s).")
    web_sources = _normalize_web_sources(result.get("sources"))
    if not web_sources:
        web_sources = _sources_from_answer(answer)
    add_step("Returning the Google AI Mode image-search answer.")
    return {
        "answer": answer,
        "images": [],
        "sources": web_sources,
        "screenshot": str(result.get("screenshot") or ""),
        "complete": result.get("answer_complete") is not False,
        "followup": False,
        "native_thread": False,
        "session_id": session_id,
        "steps": steps,
        "image_path": str(path),
    }


__all__ = [
    "clean_ai_mode_answer",
    "google_ai_image_search",
    "google_ai_search",
]

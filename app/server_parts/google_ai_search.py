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

GOOGLE_AI_DIR = chat.CHAT_DIR / "google_ai_search"
GOOGLE_AI_SCRIPT = Path(__file__).with_name("google_ai_search.js")
OCR_SCRIPT = Path(__file__).with_name("ocr_image.swift")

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
) -> dict:
    node = shutil.which("node")
    if not node:
        return {"ok": False, "error": "Node.js is not installed"}
    screenshot_path.parent.mkdir(parents=True, exist_ok=True)
    log = log or (lambda _text: None)
    try:
        process = subprocess.Popen(
            [node, str(GOOGLE_AI_SCRIPT), question, str(screenshot_path)],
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

    watchdog = threading.Timer(160.0, stop_process)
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
                log(f"[google_ai_search: {line[5:].strip()}]")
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
    "Would you like to explore:",
    "AI can make mistakes",
    "AI responses may include mistakes",
    "Are you preparing",
    "Let me know if you'd like",
    "Sponsored",
    "AI Mode response is ready",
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
        lines.append(line)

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


CACHE_VERSION = 5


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
        return max(0, int(os.environ.get("GOOGLE_AI_CACHE_TTL_SECONDS", "21600")))
    except ValueError:
        return 21600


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
    return data


def _save_cached_answer(question: str, answer: str) -> None:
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


def google_ai_search(
    question: str, log: Callable[[str], None] | None = None
) -> dict:
    """Run the /google_ai_search workflow and return the full AI Mode answer."""
    question = " ".join(str(question or "").split())
    if not question:
        raise ValueError("Missing question")
    log = log or (lambda _text: None)
    steps: list[str] = []

    def add_step(message: str) -> None:
        steps.append(message)
        log(f"[google_ai_search: {message}]")

    cached = _load_cached_answer(question)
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
            "steps": steps,
        }

    digest = hashlib.md5(question.encode("utf-8")).hexdigest()[:16]
    screenshot_path = GOOGLE_AI_DIR / f"{digest}.png"
    screenshot_path.parent.mkdir(parents=True, exist_ok=True)

    add_step("Launching headless Chrome for Google AI Mode.")
    result = _run_node(question, screenshot_path, log=log)

    if not result.get("ok"):
        reason = str(result.get("error") or "Headless Chrome failed")
        add_step(f"Stopped without an answer: {reason}.")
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
        return {
            "answer": "",
            "reason": reason,
            "screenshot": str(result.get("screenshot") or ""),
            "steps": steps,
        }

    add_step(f"Cleaned the AI Mode answer to {len(answer)} characters.")
    sources_markdown = _format_sources_markdown(result.get("sources"))
    if sources_markdown:
        answer = answer.rstrip() + "\n\n" + sources_markdown
        source_count = sources_markdown.count("\n- ")
        add_step(f"Appended {source_count} clickable source link(s).")
    answer_complete = result.get("answer_complete") is not False
    if answer_complete:
        _save_cached_answer(question, answer)
        add_step("Cached the answer for future identical questions.")
    else:
        add_step(
            "Skipped caching because the AI Mode completion marker was not "
            "detected; the answer may be incomplete."
        )
    add_step("Returning the full AI Mode answer text.")
    return {
        "answer": answer,
        "cached": False,
        "complete": answer_complete,
        "screenshot": str(result.get("screenshot") or ""),
        "ai_mode_available": True,
        "blocked": False,
        "steps": steps,
    }

__all__ = ["clean_ai_mode_answer", "google_ai_search"]

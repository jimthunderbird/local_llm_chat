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
    "Sponsored",
    "AI Mode response is ready",
    "People also ask",
    "Show more",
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
}


def _normalized_answer_line(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().casefold()


def clean_ai_mode_answer(raw: str, question: str = "") -> str:
    """Strip Google chrome and return the AI Mode answer body."""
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
        lines.append(re.sub(r"[ \t]+", " ", line))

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
            continue
        if re.fullmatch(r"\+\d+", line):
            continue
        output.append(line)

    while output and not output[0]:
        output.pop(0)
    while output and not output[-1]:
        output.pop()
    cleaned = "\n".join(output)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned)
    return cleaned.strip()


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
    _save_cached_answer(question, answer)
    add_step("Cached the answer for future identical questions.")
    add_step("Returning the full AI Mode answer text.")
    return {
        "answer": answer,
        "cached": False,
        "screenshot": str(result.get("screenshot") or ""),
        "ai_mode_available": True,
        "blocked": False,
        "steps": steps,
    }

__all__ = ["clean_ai_mode_answer", "google_ai_search"]

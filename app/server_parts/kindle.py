"""Kindle Cloud Reader support for the /kindle command.

The reader is driven in a real Chrome window through a small Node/DevTools
script. Amazon's sign-in and mobile verification are completed by the user in
that window; the server only opens the page, reports whether the reader is
ready, screenshots the visible book page, OCRs it with Apple's Vision
framework, and deletes the screenshot immediately afterwards. ArrowRight and
ArrowLeft are sent through Chrome's trusted input events for page turns.
"""

from __future__ import annotations

from .core import *

KINDLE_DIR = chat.CHAT_DIR / "kindle"
KINDLE_SCREENSHOT_DIR = KINDLE_DIR / "screens"
KINDLE_SCRIPT = Path(__file__).with_name("kindle_reader.js")
KINDLE_OCR_SCRIPT = Path(__file__).with_name("ocr_image.swift")
KINDLE_ASIN_RE = re.compile(r"^[A-Za-z0-9]{10}$")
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


def _run_kindle_reader(action: str, asin: str, direction: str) -> dict:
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
    return process.stdout.strip()


def open_kindle_reader(asin: str) -> dict:
    """Open/navigate Kindle Cloud Reader and report whether sign-in is needed."""
    clean = normalize_kindle_asin(asin)
    with _KINDLE_LOCK:
        result = _run_kindle_reader("open", clean, "current")
    screenshot = Path(str(result.pop("screenshot", "")))
    screenshot.unlink(missing_ok=True)
    result["asin"] = clean
    return result


def read_kindle_page(asin: str, direction: str = "current") -> dict:
    """Capture and OCR the current Kindle page after optionally turning a page."""
    clean = normalize_kindle_asin(asin)
    turn = str(direction or "current").strip().lower()
    if turn not in {"current", "next", "previous"}:
        raise ValueError("Expected direction to be current, next, or previous")
    screenshot: Path | None = None
    try:
        with _KINDLE_LOCK:
            result = _run_kindle_reader("capture", clean, turn)
        screenshot = Path(str(result.pop("screenshot", "")))
        if result.get("status") == "login_required":
            result["asin"] = clean
            return result
        if not screenshot.is_file():
            raise RuntimeError("The Kindle screenshot was not created")
        text = _ocr_kindle_screenshot(screenshot)
        if not text:
            raise RuntimeError(
                "No text was recognized on the Kindle page. Make sure the "
                "book is open in the Chrome window and try again."
            )
        result.update(
            ok=True,
            status="ready",
            asin=clean,
            text=text,
            words=len(text.split()),
        )
        return result
    finally:
        if screenshot is not None:
            screenshot.unlink(missing_ok=True)


def close_kindle_reader() -> dict:
    """Close the Kindle Chrome window; the signed-in profile is kept."""
    with _KINDLE_LOCK:
        return _run_kindle_reader("close", "", "current")


__all__ = [
    "KINDLE_ASIN_RE",
    "KINDLE_DIR",
    "KINDLE_SCREENSHOT_DIR",
    "close_kindle_reader",
    "normalize_kindle_asin",
    "open_kindle_reader",
    "read_kindle_page",
]

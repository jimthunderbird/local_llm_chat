"""Google Gemini API search and daily free-tier usage tracking.

The /gemini_search command sends a question to Gemini 2.5 Flash-Lite through
the Gemini Developer API's streamed generateContent endpoint. API keys live in
``.chat/gemini_search/gemini_api_key.json`` and are keyed by the Google Cloud
project/app name. Every request is counted per Pacific calendar day, matching
the Gemini free-tier quota reset, and the counts are kept in the same folder.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from .core import *

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover - Python < 3.9
    ZoneInfo = None  # type: ignore[assignment]

GEMINI_SEARCH_DIR = SCRIPT_DIR / ".chat" / "gemini_search"
GEMINI_API_KEY_PATH = GEMINI_SEARCH_DIR / "gemini_api_key.json"
GEMINI_USAGE_PATH = GEMINI_SEARCH_DIR / "usage.json"

GEMINI_MODEL = os.environ.get(
    "GEMINI_SEARCH_MODEL", "gemini-2.5-flash-lite"
).strip() or "gemini-2.5-flash-lite"

GEMINI_FALLBACK_MODELS = tuple(
    model.strip()
    for model in os.environ.get(
        "GEMINI_SEARCH_FALLBACK_MODELS",
        "gemini-3.5-flash-lite",
    ).split(",")
    if model.strip()
)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

# Gemini 2.5 Flash-Lite's free tier is commonly 1,000 requests per day. The
# exact value is shown in AI Studio and can change, so keep it configurable.
try:
    GEMINI_DAILY_LIMIT = max(
        1, int(os.environ.get("GEMINI_DAILY_LIMIT", "1000") or "1000")
    )
except ValueError:
    GEMINI_DAILY_LIMIT = 1000

GEMINI_USAGE_HISTORY_DAYS = 30

_GEMINI_USAGE_LOCK = threading.Lock()

_KEY_LINE_RE = re.compile(
    r'"([^"]+)"\s*:\s*"*([^"\s,{}]+)"*'
)

class GeminiSearchError(RuntimeError):
    """A Gemini configuration, transport, quota, or response error."""


class GeminiModelUnavailable(GeminiSearchError):
    """The configured model cannot serve this API key; try the next model."""


def gemini_timezone():
    """Return the calendar timezone used by the Gemini daily quota."""
    if ZoneInfo is not None:
        try:
            return ZoneInfo("America/Los_Angeles")
        except Exception:
            pass
    return timezone.utc


def gemini_today() -> str:
    return datetime.now(gemini_timezone()).date().isoformat()


def _parse_api_keys_loosely(text: str) -> dict[str, str]:
    """Parse the key file even when a value has an accidental extra quote."""
    keys: dict[str, str] = {}
    for line in str(text or "").splitlines():
        match = _KEY_LINE_RE.search(line)
        if not match:
            continue
        name = match.group(1).strip()
        value = match.group(2).strip()
        if name and value:
            keys[name] = value
    return keys


def load_gemini_api_keys() -> dict[str, str]:
    try:
        text = GEMINI_API_KEY_PATH.read_text(encoding="utf-8")
    except OSError as exc:
        raise GeminiSearchError(
            "Gemini API key file is missing: "
            f"{GEMINI_API_KEY_PATH} ({exc})"
        ) from exc
    keys: dict[str, str] = {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict):
        for name, value in data.items():
            if isinstance(value, str) and value.strip():
                keys[str(name)] = value.strip()
    if not keys:
        keys = _parse_api_keys_loosely(text)
    if not keys:
        raise GeminiSearchError(
            "Gemini API key file has no usable app/key entry: "
            f"{GEMINI_API_KEY_PATH}"
        )
    return keys


def gemini_api_key(app_name: str = "") -> tuple[str, str]:
    """Return the selected (app_name, api_key)."""
    keys = load_gemini_api_keys()
    requested = str(app_name or os.environ.get("GEMINI_APP_NAME") or "").strip()
    if requested:
        if requested not in keys:
            raise GeminiSearchError(
                f"Gemini API key file has no entry for app {requested!r}"
            )
        return requested, keys[requested]
    name = next(iter(keys))
    return name, keys[name]


def _read_usage() -> dict:
    data: dict = {}
    try:
        if GEMINI_USAGE_PATH.is_file():
            loaded = json.loads(GEMINI_USAGE_PATH.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
    except (OSError, json.JSONDecodeError):
        data = {}
    days = data.get("days")
    if not isinstance(days, dict):
        # Accept an older flat {"YYYY-MM-DD": count} file as well.
        days = {
            str(key): value
            for key, value in data.items()
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(key))
        }
    clean_days: dict[str, int] = {}
    for key, value in days.items():
        date = str(key)
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            continue
        try:
            count = int(value)
        except (TypeError, ValueError):
            continue
        clean_days[date] = max(0, count)
    return {
        "version": 1,
        "days": clean_days,
        "updated_at": float(data.get("updated_at") or 0),
    }


def _write_usage(data: dict) -> None:
    GEMINI_SEARCH_DIR.mkdir(parents=True, exist_ok=True)
    data["version"] = 1
    data["updated_at"] = time.time()
    temporary = GEMINI_USAGE_PATH.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(GEMINI_USAGE_PATH)


def gemini_usage_today() -> tuple[int, int, str]:
    """Return (requests_used, daily_limit, date)."""
    today = gemini_today()
    with _GEMINI_USAGE_LOCK:
        data = _read_usage()
        used = int(data["days"].get(today, 0))
    return used, GEMINI_DAILY_LIMIT, today


def _reserve_usage_slot() -> tuple[int, int, str]:
    """Count one request before sending it so concurrent calls cannot exceed."""
    today = gemini_today()
    with _GEMINI_USAGE_LOCK:
        data = _read_usage()
        used = int(data["days"].get(today, 0))
        if used >= GEMINI_DAILY_LIMIT:
            raise GeminiSearchError(
                f"daily Gemini search limit reached: {used}/"
                f"{GEMINI_DAILY_LIMIT} on {today} (Pacific Time)"
            )
        used += 1
        data["days"][today] = used
        _write_usage(data)
    return used, GEMINI_DAILY_LIMIT, today


def _release_usage_slot(today: str) -> None:
    """Undo a reservation when no request reached the Gemini API."""
    with _GEMINI_USAGE_LOCK:
        data = _read_usage()
        used = int(data["days"].get(today, 0))
        if used > 0:
            data["days"][today] = used - 1
            _write_usage(data)


def gemini_usage_report(history_days: int = GEMINI_USAGE_HISTORY_DAYS) -> str:
    """Return a human-readable daily usage report."""
    today = gemini_today()
    with _GEMINI_USAGE_LOCK:
        data = _read_usage()
    days = data["days"]
    used_today = int(days.get(today, 0))
    lines = [
        "Gemini search usage (Pacific Time):",
        f"  Today ({today}): {used_today}/{GEMINI_DAILY_LIMIT}",
    ]
    history = sorted(days.items(), reverse=True)[: max(1, history_days)]
    if history:
        lines.append("  Daily history:")
        for date, count in history:
            lines.append(f"    {date}: {count}/{GEMINI_DAILY_LIMIT}")
    else:
        lines.append("  No Gemini searches recorded yet.")
    return "\n".join(lines)


def _gemini_error_detail(response: requests.Response) -> str:
    detail = ""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            error = payload.get("error")
            if isinstance(error, dict):
                detail = str(error.get("message") or "")
            elif error:
                detail = str(error)
    except (ValueError, json.JSONDecodeError):
        detail = " ".join((response.text or "").split())
    detail = " ".join(detail.split())[:500]
    return detail or f"HTTP {response.status_code}"


def _extract_text(event: dict) -> str:
    pieces: list[str] = []
    for candidate in event.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        content = candidate.get("content")
        if not isinstance(content, dict):
            continue
        for part in content.get("parts") or []:
            if isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str) and text:
                    pieces.append(text)
    return "".join(pieces)


def _stream_gemini_answer(
    model: str,
    api_key: str,
    payload: dict,
    emit: Callable[[str], None] | None,
) -> str:
    url = f"{GEMINI_API_BASE}/models/{model}:streamGenerateContent"
    answer_parts: list[str] = []
    with requests.post(
        url,
        params={"alt": "sse"},
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        json=payload,
        stream=True,
        timeout=(10, 300),
    ) as response:
        if response.status_code >= 400:
            detail = _gemini_error_detail(response)
            lowered = detail.casefold()
            if (
                "no longer available" in lowered
                or "not found" in lowered
                or ("model" in lowered and "not support" in lowered)
            ):
                raise GeminiModelUnavailable(
                    f"Gemini model {model!r} is unavailable: {detail}"
                )
            raise GeminiSearchError(f"Gemini API error: {detail}")
        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = str(raw_line).strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if not data or data == "[DONE]":
                continue
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue
            if event.get("error"):
                error = event.get("error")
                detail = (
                    error.get("message")
                    if isinstance(error, dict)
                    else str(error)
                )
                raise GeminiSearchError(f"Gemini API error: {detail}")
            text = _extract_text(event)
            if text:
                answer_parts.append(text)
                if emit is not None:
                    emit(text)
    return "".join(answer_parts).strip()


def gemini_search(
    question: str,
    *,
    emit: Callable[[str], None] | None = None,
    app_name: str = "",
) -> dict:
    """Stream one Gemini answer and record one daily request."""
    question = " ".join(str(question or "").split())
    if not question:
        raise ValueError("Missing question")
    key_name, api_key = gemini_api_key(app_name)
    used, limit, today = _reserve_usage_slot()
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": question}],
            }
        ],
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": 4096,
        },
    }
    models: list[str] = []
    for model in (GEMINI_MODEL, *GEMINI_FALLBACK_MODELS):
        if model and model not in models:
            models.append(model)
    last_error: Exception | None = None
    for model in models:
        try:
            answer = _stream_gemini_answer(
                model, api_key, payload, emit
            )
        except GeminiModelUnavailable as exc:
            last_error = exc
            continue
        except requests.RequestException as exc:
            _release_usage_slot(today)
            raise GeminiSearchError(
                "Could not reach the Gemini API. Check the network connection "
                f"and API key ({type(exc).__name__})."
            ) from exc
        if not answer:
            last_error = GeminiSearchError(
                f"{model} returned no answer text"
            )
            continue
        return {
            "answer": answer,
            "model": model,
            "app_name": key_name,
            "used": used,
            "limit": limit,
            "date": today,
        }
    if last_error is not None:
        raise GeminiSearchError(str(last_error))
    raise GeminiSearchError("Gemini returned no answer text")


__all__ = [
    "GEMINI_DAILY_LIMIT",
    "GEMINI_MODEL",
    "GEMINI_SEARCH_DIR",
    "GeminiSearchError",
    "gemini_api_key",
    "gemini_search",
    "gemini_today",
    "gemini_usage_report",
    "gemini_usage_today",
    "load_gemini_api_keys",
]

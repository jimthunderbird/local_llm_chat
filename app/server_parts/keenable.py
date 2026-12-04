"""Keenable MCP web search for the /keenable command.

Keenable (https://keenable.ai) exposes a remote MCP server with two web tools:

* ``search_web_pages``    -- ranked web results with snippets and dates.
* ``fetch_page_content``  -- clean Markdown for up to 20 URLs.

Authentication uses the ``X-API-Key`` header, with the key stored in
``.chat/keenable/api_key`` or supplied through ``KEENABLE_API_KEY``. This
module mirrors the Parallel AI integration: it reuses the repository's small
streamable-HTTP MCP client, normalizes search results into source cards, and
builds a grounded answer prompt.
"""

from __future__ import annotations

import json
import shlex

from .core import *

KEENABLE_MCP_DEFAULT_URL = "https://api.keenable.ai/mcp"
KEENABLE_MCP_TIMEOUT = 120.0
KEENABLE_SEARCH_RESULTS = 5
# prompts/chatgpt_like_experience.prompt task (do not get 5 sources): the direct
# Online chat path sends the question to Keenable and uses only its top result.
KEENABLE_CHAT_SEARCH_RESULTS = 1
KEENABLE_CONTEXT_CHARS = 24_000
KEENABLE_CONFIG_FILE = SCRIPT_DIR / ".chat" / "keenable_mcp.json"
KEENABLE_API_KEY_FILE = SCRIPT_DIR / ".chat" / "keenable" / "api_key"

KEENABLE_ANSWER_MODEL = chat.EXA_ANSWER_MODEL

# Keep a warm streamable-HTTP session so repeated questions do not pay for
# initialize + notifications/initialized on every search.
KEENABLE_CLIENT_POOL_LIMIT = 2
KEENABLE_CLIENT_IDLE_TTL = 300.0
_KEENABLE_CLIENT_POOL: list[tuple[float, object]] = []
_KEENABLE_CLIENT_POOL_LOCK = threading.Lock()

KEENABLE_SETUP_HELP = (
    "Keenable MCP is unavailable. Add your key to "
    f"{KEENABLE_API_KEY_FILE}, set KEENABLE_API_KEY, or add "
    '{"url": "<mcp url>", "api_key": "<key>"} to .chat/keenable_mcp.json. '
    f"The default endpoint is {KEENABLE_MCP_DEFAULT_URL}."
)

KEENABLE_ANSWER_PROMPT = """You are a research assistant answering with fresh Keenable web search results.

Use the search result excerpts below as your evidence. Prefer specific,
current facts from the results, and mention the source domain or title when it
helps the reader verify a claim. Do not invent facts that the results do not
support. If the results are insufficient, say what is missing.

Be concise and direct: aim for roughly 120-220 words, using short paragraphs or
bullet points. Do not restate the question. If the question asks for an
explanation, give the key points and the most important details rather than an
exhaustive survey.

<conversation_context>
{memory}
</conversation_context>

<search_results>
{context}
</search_results>

Question: {question}

Answer:"""


class KeenableMCPError(RuntimeError):
    """A configuration, transport, or tool error from the Keenable MCP server."""


def _read_keenable_key_file() -> str:
    try:
        return KEENABLE_API_KEY_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def keenable_mcp_config() -> dict:
    """Resolve the Keenable MCP transport and API key."""
    path = Path(
        os.environ.get("KEENABLE_MCP_CONFIG") or KEENABLE_CONFIG_FILE
    ).expanduser()
    data: dict = {}
    try:
        if path.is_file():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
    except (OSError, ValueError):
        data = {}

    url = (
        os.environ.get("KEENABLE_MCP_URL")
        or str(data.get("url") or "").strip()
        or KEENABLE_MCP_DEFAULT_URL
    )
    command = data.get("command") or []
    if isinstance(command, str):
        command = shlex.split(command)
    command = [str(part) for part in command if str(part)]

    api_key = (
        os.environ.get("KEENABLE_API_KEY")
        or os.environ.get("KEENABLE_MCP_API_KEY")
        or str(data.get("api_key") or "").strip()
        or _read_keenable_key_file()
    )
    headers = {
        str(key): str(value)
        for key, value in dict(data.get("headers") or {}).items()
        if str(key).strip() and value is not None
    }
    if api_key:
        headers.setdefault("X-API-Key", api_key)
    return {
        "url": url,
        "token": "",
        "headers": headers,
        "command": command,
        "env": dict(data.get("env") or os.environ),
        "config_path": str(path),
        "credentials_missing": [],
        "has_api_key": bool(api_key),
    }


def _new_keenable_client(*, fast: bool = True):
    # Imported at call time so feature modules keep the repository's shared
    # client dependency direction explicit.
    from .robinhood import _RobinhoodMCPClient

    return _RobinhoodMCPClient(
        keenable_mcp_config(),
        timeout=KEENABLE_MCP_TIMEOUT,
        label="Keenable",
        error_type=KeenableMCPError,
        setup_help=lambda _path, _missing: KEENABLE_SETUP_HELP,
        allow_no_token=True,
        # A fast session skips tools/list and notifications/initialized. The
        # tool names are known, and a failed call retries with a fully
        # initialized session.
        list_tools=not fast,
        notify_initialized=not fast,
    )


def _take_keenable_client():
    now = time.monotonic()
    stale = []
    with _KEENABLE_CLIENT_POOL_LOCK:
        while _KEENABLE_CLIENT_POOL:
            used_at, client = _KEENABLE_CLIENT_POOL.pop()
            if now - used_at <= KEENABLE_CLIENT_IDLE_TTL:
                return client
            stale.append(client)
    for client in stale:
        _close_keenable_client(client)
    return None


def _return_keenable_client(client) -> None:
    with _KEENABLE_CLIENT_POOL_LOCK:
        if len(_KEENABLE_CLIENT_POOL) < KEENABLE_CLIENT_POOL_LIMIT:
            _KEENABLE_CLIENT_POOL.append((time.monotonic(), client))
            return
    _close_keenable_client(client)


def _close_keenable_client(client) -> None:
    try:
        client.close()
    except Exception:
        pass


def _keenable_call_tool(name: str, arguments: dict) -> dict:
    """Call a Keenable tool, reusing a warm MCP session when possible."""
    cached = _take_keenable_client()
    if cached is not None:
        try:
            result = cached.call_tool(name, arguments)
        except KeenableMCPError:
            _close_keenable_client(cached)
        except Exception as exc:
            _close_keenable_client(cached)
            last_error: KeenableMCPError | None = KeenableMCPError(
                f"Keenable MCP {name} failed: {exc}"
            )
        else:
            _return_keenable_client(cached)
            return result
    else:
        last_error = None

    for fast in (True, False):
        client = _new_keenable_client(fast=fast)
        try:
            client.connect()
            result = client.call_tool(name, arguments)
        except KeenableMCPError as exc:
            last_error = exc
            _close_keenable_client(client)
        except Exception as exc:
            last_error = KeenableMCPError(
                f"Keenable MCP {name} failed: {exc}"
            )
            _close_keenable_client(client)
        else:
            _return_keenable_client(client)
            return result
    assert last_error is not None
    if "401" in str(last_error) or "403" in str(last_error):
        raise KeenableMCPError(
            f"{KEENABLE_SETUP_HELP} Server response: {last_error}"
        )
    raise last_error


def _content_text(result: dict) -> str:
    content = result.get("content") if isinstance(result, dict) else None
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if str(block.get("type") or "") != "text":
            continue
        text = str(block.get("text") or "").strip()
        if text:
            parts.append(text)
    return "\n".join(parts).strip()


def _parse_search_payload(text: str, limit: int) -> list[dict]:
    """Normalize Keenable's JSON search response into source cards."""
    text = str(text or "").strip()
    if not text:
        return []
    payload = None
    if text.startswith(("{", "[")):
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None
    raw_results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(raw_results, list):
        return []

    cards: list[dict] = []
    seen: set[str] = set()
    for raw in raw_results:
        if not isinstance(raw, dict):
            continue
        link = str(
            raw.get("url")
            or raw.get("canonical_url")
            or raw.get("source_url")
            or raw.get("link")
            or ""
        ).strip()
        if not link or link in seen:
            continue
        seen.add(link)
        snippet = str(raw.get("snippet") or raw.get("description") or "").strip()
        details = str(
            raw.get("content")
            or raw.get("text")
            or snippet
        ).strip()
        cards.append(
            {
                "title": " ".join(
                    str(raw.get("title") or link).split()
                ),
                "link": link,
                "site": urlparse(link).netloc,
                "published": str(
                    raw.get("published_at")
                    or raw.get("published")
                    or raw.get("date")
                    or ""
                ).strip(),
                "summary": " ".join((snippet or details).split()),
                "details": details,
                "acquired": str(raw.get("acquired_at") or "").strip(),
            }
        )
        if len(cards) >= limit:
            break
    return cards


def keenable_web_search(
    question: str,
    num_results: int | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> list[dict]:
    """Search the web through Keenable's ``search_web_pages`` tool.

    When ``num_results`` is omitted, the request does not send a
    ``max_results`` value and Keenable decides how many sources to return.
    """
    question = " ".join(str(question or "").split())
    if not question:
        return []
    # Keenable accepts 1-50; keep the parser ready for all of them when the
    # caller lets the server decide.
    parse_limit = 50
    arguments = {
        "query": question,
        "output_format": "json",
    }
    if num_results is not None:
        parse_limit = max(1, min(int(num_results), 50))
        arguments["max_results"] = parse_limit
    if on_progress is not None:
        on_progress(
            f"[keenable: searching the web for {question!r} with "
            "search_web_pages]"
        )
    try:
        result = _keenable_call_tool("search_web_pages", arguments)
    except KeenableMCPError:
        raise
    except Exception as exc:
        raise KeenableMCPError(
            f"Keenable MCP search failed: {exc}"
        ) from exc

    if result.get("isError"):
        message = _content_text(result) or "Keenable MCP returned an error."
        raise KeenableMCPError(message)
    text = _content_text(result)
    cards = _parse_search_payload(text, parse_limit)
    if not cards:
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            cards = _parse_search_payload(
                json.dumps(structured, ensure_ascii=False), parse_limit
            )
    if on_progress is not None:
        on_progress(f"[keenable: received {len(cards)} source(s)]")
    return cards


def keenable_fetch_page_content(
    urls: list[str] | tuple[str, ...],
    *,
    max_chars: int = 20_000,
    prompt: str = "",
    max_age_hours: float | None = None,
) -> dict:
    """Read up to 20 URLs as clean Markdown through Keenable MCP."""
    cleaned: list[str] = []
    for url in urls:
        value = str(url or "").strip()
        if value and value not in cleaned:
            cleaned.append(value)
    if not cleaned:
        raise KeenableMCPError("provide at least one URL")
    arguments: dict = {
        "urls": cleaned[:20],
        "max_chars": max(1, int(max_chars)),
        "output_format": "json",
    }
    if prompt:
        arguments["prompt"] = prompt
    if max_age_hours is not None:
        arguments["max_age_hours"] = max(-1, min(float(max_age_hours), 720))
    try:
        result = _keenable_call_tool("fetch_page_content", arguments)
    except KeenableMCPError:
        raise
    except Exception as exc:
        raise KeenableMCPError(
            f"Keenable MCP page read failed: {exc}"
        ) from exc
    if result.get("isError"):
        message = _content_text(result) or "Keenable MCP returned an error."
        raise KeenableMCPError(message)
    text = _content_text(result)
    if text.startswith(("{", "[")):
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None
        else:
            return payload if isinstance(payload, dict) else {"results": payload}
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured
    return {"content": text}


def keenable_answer_prompt(
    question: str, cards: list[dict], memory: str = ""
) -> str:
    """Build a grounded answer prompt from Keenable search cards."""
    blocks: list[str] = []
    used = 0
    for index, card in enumerate(cards, 1):
        block = (
            f"[{index}] {card.get('title', '')}\n"
            f"URL: {card.get('link', '')}\n"
            f"Site: {card.get('site', '')}\n"
            f"Published: {card.get('published', '') or 'unknown'}\n"
            f"Excerpt: {card.get('details') or card.get('summary', '')}"
        )
        if used + len(block) > KEENABLE_CONTEXT_CHARS:
            break
        blocks.append(block)
        used += len(block)
    return KEENABLE_ANSWER_PROMPT.format(
        context="\n\n".join(blocks) or "(no search results)",
        question=question,
        memory=str(memory or "").strip() or "(none)",
    )

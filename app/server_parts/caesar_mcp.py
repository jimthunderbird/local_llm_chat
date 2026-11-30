"""Caesar MCP web search for the /caesar_mcp_search command.

Caesar (https://trycaesar.com) is a web-search and page-reading API built for
AI agents. Its remote MCP server exposes two tools used here:

* ``web_search`` -- ranked web results with snippets, passages, and ``doc_id``
  handles for follow-up reads.
* ``web_fetch``  -- clean Markdown for a URL or a ``doc_id`` returned by search.

The web-search profile is documented at
``https://mcp.trycaesar.com/mcp?profile=web-search``. This module mirrors the
Parallel AI integration: it reuses the repository's small streamable-HTTP MCP
client, normalizes the structured search payload into source cards, and builds
a grounded answer prompt.
"""

from __future__ import annotations

import json
import re
import shlex

from .core import *

CAESAR_MCP_CANONICAL_URL = "https://mcp.trycaesar.com/mcp?profile=web-search"

# The canonical origin is rolling out gradually; the alpha API host serves the
# same MCP endpoint today. Keep it as a fallback for default configurations.
CAESAR_MCP_ALPHA_URL = "https://alpha.api.trycaesar.com/mcp?profile=web-search"

CAESAR_MCP_DEFAULT_URL = CAESAR_MCP_CANONICAL_URL
CAESAR_MCP_TIMEOUT = 120.0
CAESAR_MCP_SEARCH_RESULTS = 5
CAESAR_MCP_CONTEXT_CHARS = 24_000
CAESAR_MCP_CONFIG_FILE = SCRIPT_DIR / ".chat" / "caesar_mcp.json"

CAESAR_MCP_ANSWER_MODEL = chat.EXA_ANSWER_MODEL

# Keep a warm streamable-HTTP session so repeated questions do not pay for
# initialize + notifications/initialized on every search.
CAESAR_MCP_CLIENT_POOL_LIMIT = 2
CAESAR_MCP_CLIENT_IDLE_TTL = 300.0
_CAESAR_MCP_CLIENT_POOL: list[tuple[float, object]] = []
_CAESAR_MCP_CLIENT_POOL_LOCK = threading.Lock()

CAESAR_MCP_SETUP_HELP = (
    "Caesar MCP is unavailable. Set CAESAR_API_KEY for an authenticated "
    f"connection (canonical endpoint {CAESAR_MCP_CANONICAL_URL}; alpha host "
    f"{CAESAR_MCP_ALPHA_URL}), or add "
    '{"url": "<mcp url>", "token": "<api key>"} to .chat/caesar_mcp.json. '
    "CAESAR_MCP_URL and CAESAR_MCP_TOKEN override the config file."
)

CAESAR_MCP_ANSWER_PROMPT = """You are a research assistant answering with fresh Caesar web search results.

Use the search result excerpts below as your evidence. Prefer specific,
current facts from the results, and mention the source domain or title when it
helps the reader verify a claim. Do not invent facts that the results do not
support. If the results are insufficient, say what is missing.

Be concise and direct: aim for roughly 120-220 words, using short paragraphs or
bullet points. Do not restate the question. If the question asks for an
explanation, give the key points and the most important details rather than an
exhaustive survey.

<search_results>
{context}
</search_results>

Question: {question}

Answer:"""


class CaesarMCPError(RuntimeError):
    """A configuration, transport, or tool error from the Caesar MCP server."""


def caesar_mcp_config() -> dict:
    """Resolve the Caesar MCP transport and optional API key."""
    path = Path(
        os.environ.get("CAESAR_MCP_CONFIG") or CAESAR_MCP_CONFIG_FILE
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
        os.environ.get("CAESAR_MCP_URL")
        or str(data.get("url") or "").strip()
        or CAESAR_MCP_DEFAULT_URL
    )
    command = data.get("command") or []
    if isinstance(command, str):
        command = shlex.split(command)
    command = [str(part) for part in command if str(part)]
    token = (
        os.environ.get("CAESAR_API_KEY")
        or os.environ.get("CAESAR_MCP_TOKEN")
        or str(data.get("token") or "").strip()
    )
    return {
        "url": url,
        "token": token,
        "command": command,
        "env": dict(data.get("env") or os.environ),
        "config_path": str(path),
        "credentials_missing": [],
        "using_default_url": url == CAESAR_MCP_DEFAULT_URL,
    }


def _new_caesar_client(*, fast: bool = True, url: str | None = None):
    # Imported at call time so feature modules keep the repository's shared
    # client dependency direction explicit.
    from .robinhood import _RobinhoodMCPClient

    config = caesar_mcp_config()
    if url:
        config["url"] = url
    return _RobinhoodMCPClient(
        config,
        timeout=CAESAR_MCP_TIMEOUT,
        label="Caesar",
        error_type=CaesarMCPError,
        setup_help=lambda _path, _missing: CAESAR_MCP_SETUP_HELP,
        allow_no_token=True,
        # A fast session skips tools/list and notifications/initialized. The
        # tool names are known, and a failed call retries with a fully
        # initialized session.
        list_tools=not fast,
        notify_initialized=not fast,
    )


def _take_caesar_client():
    now = time.monotonic()
    stale = []
    with _CAESAR_MCP_CLIENT_POOL_LOCK:
        while _CAESAR_MCP_CLIENT_POOL:
            used_at, client = _CAESAR_MCP_CLIENT_POOL.pop()
            if now - used_at <= CAESAR_MCP_CLIENT_IDLE_TTL:
                return client
            stale.append(client)
    for client in stale:
        _close_caesar_client(client)
    return None


def _return_caesar_client(client) -> None:
    with _CAESAR_MCP_CLIENT_POOL_LOCK:
        if len(_CAESAR_MCP_CLIENT_POOL) < CAESAR_MCP_CLIENT_POOL_LIMIT:
            _CAESAR_MCP_CLIENT_POOL.append((time.monotonic(), client))
            return
    _close_caesar_client(client)


def _close_caesar_client(client) -> None:
    try:
        client.close()
    except Exception:
        pass


def _caesar_call_tool(name: str, arguments: dict) -> dict:
    """Call a Caesar tool, reusing a warm MCP session when possible."""
    cached = _take_caesar_client()
    if cached is not None:
        try:
            result = cached.call_tool(name, arguments)
        except CaesarMCPError:
            _close_caesar_client(cached)
        except Exception as exc:
            _close_caesar_client(cached)
            last_error: CaesarMCPError | None = CaesarMCPError(
                f"Caesar MCP {name} failed: {exc}"
            )
        else:
            _return_caesar_client(cached)
            return result
    else:
        last_error = None

    config = caesar_mcp_config()
    urls = [config["url"]]
    if config.get("using_default_url") and not config.get("command"):
        urls.append(CAESAR_MCP_ALPHA_URL)

    for url in urls:
        for fast in (True, False):
            client = _new_caesar_client(fast=fast, url=url)
            try:
                client.connect()
                result = client.call_tool(name, arguments)
            except CaesarMCPError as exc:
                last_error = exc
                _close_caesar_client(client)
            except Exception as exc:
                last_error = CaesarMCPError(
                    f"Caesar MCP {name} failed: {exc}"
                )
                _close_caesar_client(client)
            else:
                _return_caesar_client(client)
                return result
    assert last_error is not None
    if "401" in str(last_error):
        # The shared MCP client has no Caesar-specific credential hint, so
        # replace its generic auth error with actionable setup help.
        raise CaesarMCPError(
            f"{CAESAR_MCP_SETUP_HELP} Server response: {last_error}"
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


def _payload_from_result(result: dict) -> dict:
    """Return Caesar's JSON search envelope from an MCP tool result."""
    text = _content_text(result)
    if text:
        if text.startswith(("{", "[")):
            try:
                payload = json.loads(text)
            except ValueError:
                payload = None
            else:
                if isinstance(payload, dict):
                    return payload
        # Some proxies return the JSON inside a Markdown fence.
        fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
        if fenced:
            try:
                payload = json.loads(fenced.group(1))
            except ValueError:
                payload = None
            if isinstance(payload, dict):
                return payload
    structured = result.get("structuredContent") if isinstance(result, dict) else None
    if isinstance(structured, dict):
        return structured
    return {}


def _passage_text(value) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("text", "content", "passage", "snippet", "excerpt"):
            text = str(value.get(key) or "").strip()
            if text:
                return text
    return ""


def _parse_search_payload(text: str, limit: int) -> list[dict]:
    """Normalize Caesar's JSON search result into source cards."""
    text = str(text or "").strip()
    if not text:
        return []
    payload = None
    if text.startswith(("{", "[")):
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None
    if not isinstance(payload, dict):
        fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
        if fenced:
            try:
                payload = json.loads(fenced.group(1))
            except ValueError:
                payload = None
    raw_results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(raw_results, list):
        return []

    search_id = str(payload.get("search_id") or "").strip()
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

        passages = raw.get("passages")
        details_parts: list[str] = []
        if isinstance(passages, list):
            details_parts.extend(
                text
                for text in (_passage_text(item) for item in passages)
                if text
            )
        snippet = str(raw.get("snippet") or "").strip()
        if snippet:
            details_parts.insert(0, snippet)
        details = "\n\n".join(details_parts)
        summary = " ".join((snippet or details).split())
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
                "summary": summary,
                "details": details,
                "doc_id": str(raw.get("doc_id") or "").strip(),
                "search_id": search_id,
            }
        )
        if len(cards) >= limit:
            break
    return cards


def caesar_mcp_web_search(
    question: str,
    num_results: int = CAESAR_MCP_SEARCH_RESULTS,
    on_progress: Callable[[str], None] | None = None,
) -> list[dict]:
    """Search the web through Caesar's ``web_search`` MCP tool."""
    question = " ".join(str(question or "").split())
    if not question:
        return []
    num_results = max(1, min(int(num_results), 10))
    if on_progress is not None:
        on_progress(
            f"[caesar_mcp_search: searching the web for {question!r} with "
            f"web_search]"
        )
    try:
        result = _caesar_call_tool(
            "web_search",
            {
                "query": question,
                "max_results": num_results,
                # ``standard`` adds up to two quotable passages per result,
                # which gives the answer model better evidence than compact
                # snippets while staying inside Caesar's response cap.
                "response_format": "standard",
            },
        )
    except CaesarMCPError:
        raise
    except Exception as exc:
        raise CaesarMCPError(
            f"Caesar MCP search failed: {exc}"
        ) from exc

    if result.get("isError"):
        message = _content_text(result) or "Caesar MCP returned an error."
        raise CaesarMCPError(message)
    text = _content_text(result)
    cards = _parse_search_payload(text, num_results)
    if not cards:
        # The client can expose structuredContent instead of a JSON text block.
        payload = _payload_from_result(result)
        if payload:
            cards = _parse_search_payload(
                json.dumps(payload, ensure_ascii=False), num_results
            )
    if on_progress is not None:
        on_progress(f"[caesar_mcp_search: received {len(cards)} source(s)]")
    return cards


def caesar_mcp_web_fetch(
    target: str,
    *,
    query: str = "",
    max_chars: int = 12_000,
    start_char: int = 0,
) -> dict:
    """Read a URL or Caesar ``doc_id`` as clean Markdown."""
    target = str(target or "").strip()
    if not target:
        raise CaesarMCPError("provide either a URL or a Caesar doc_id")
    arguments: dict = {"max_chars": max(1, min(int(max_chars), 50_000))}
    if target.startswith(("http://", "https://")):
        arguments["url"] = target
    else:
        arguments["doc_id"] = target
    if query:
        arguments["query"] = query
    if start_char > 0:
        arguments["start_char"] = start_char
    try:
        result = _caesar_call_tool("web_fetch", arguments)
    except CaesarMCPError:
        raise
    except Exception as exc:
        raise CaesarMCPError(
            f"Caesar MCP page read failed: {exc}"
        ) from exc
    if result.get("isError"):
        message = _content_text(result) or "Caesar MCP returned an error."
        raise CaesarMCPError(message)
    payload = _payload_from_result(result)
    if not payload:
        text = _content_text(result)
        if text:
            return {"content": text, "truncated": False}
    return payload


def caesar_mcp_answer_prompt(question: str, cards: list[dict]) -> str:
    """Build a grounded answer prompt from Caesar search cards."""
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
        if used + len(block) > CAESAR_MCP_CONTEXT_CHARS:
            break
        blocks.append(block)
        used += len(block)
    return CAESAR_MCP_ANSWER_PROMPT.format(
        context="\n\n".join(blocks) or "(no search results)",
        question=question,
    )

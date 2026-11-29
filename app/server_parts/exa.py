"""Exa MCP web search for the /exa chat mode.

The hosted Exa MCP server exposes ``web_search_exa`` (and ``web_fetch_exa``).
This module reuses the small stdio/HTTP MCP client already used by the
Robinhood/Zillow integrations, parses the search tool's text result into result
cards, and builds a prompt for answering a question from fresh web results.
"""

from __future__ import annotations

import json
import shlex

from .core import *

EXA_MCP_DEFAULT_URL = "https://mcp.exa.ai/mcp"
EXA_MCP_CONFIG_FILE = SCRIPT_DIR / ".chat" / "exa_mcp.json"
EXA_MCP_TIMEOUT = 90.0
EXA_SEARCH_RESULTS = 5
EXA_ANSWER_MODEL = chat.ANSWER_MODEL
EXA_CONTEXT_CHARS = 24_000

EXA_SETUP_HELP = (
    "Exa MCP is unavailable. The hosted server is "
    f"{EXA_MCP_DEFAULT_URL} and works anonymously with rate limits. "
    "For higher limits, set EXA_API_KEY or add "
    '{"api_key": "<key>"} to .chat/exa_mcp.json. '
    "You can also set EXA_MCP_URL/EXA_MCP_TOKEN or point EXA_MCP_CONFIG "
    "at another MCP configuration."
)

EXA_ANSWER_PROMPT = """You are a research assistant answering with fresh Exa web search results.

Use the search result excerpts below as your evidence. Prefer specific,
current facts from the results, and mention the source domain or title when it
helps the reader verify a claim. Do not invent facts that the results do not
support. If the results are insufficient, say what is missing.

<search_results>
{context}
</search_results>

Question: {question}

Answer:"""


class ExaMCPError(RuntimeError):
    """A configuration, transport, or tool error from the Exa MCP server."""


def _exa_mcp_config() -> dict:
    """Resolve the Exa MCP transport and optional credentials."""
    path = Path(
        os.environ.get("EXA_MCP_CONFIG") or EXA_MCP_CONFIG_FILE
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
        os.environ.get("EXA_MCP_URL")
        or str(data.get("url") or "").strip()
        or EXA_MCP_DEFAULT_URL
    )
    token = (
        os.environ.get("EXA_MCP_TOKEN")
        or str(data.get("token") or "").strip()
    )
    api_key = (
        os.environ.get("EXA_API_KEY")
        or str(data.get("api_key") or "").strip()
        or str(data.get("exa_api_key") or "").strip()
    )
    if api_key and "exaApiKey=" not in url:
        separator = "&" if "?" in url else "?"
        url = f"{url}{separator}exaApiKey={quote_plus(api_key)}"

    command = data.get("command") or []
    if isinstance(command, str):
        command = shlex.split(command)
    command = [str(part) for part in command if str(part)]
    return {
        "url": url,
        "token": token,
        "command": command,
        "env": dict(data.get("env") or os.environ),
        "config_path": str(path),
        "credentials_missing": [],
    }


def _exa_client():
    # Imported at call time so the feature modules keep the repository's
    # shared-client dependency direction explicit.
    from .robinhood import _RobinhoodMCPClient

    return _RobinhoodMCPClient(
        _exa_mcp_config(),
        timeout=EXA_MCP_TIMEOUT,
        label="Exa",
        error_type=ExaMCPError,
        setup_help=lambda _path, _missing: EXA_SETUP_HELP,
        allow_no_token=True,
    )


def _exa_text_content(result: dict) -> str:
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


def _exa_parse_search_text(text: str, limit: int) -> list[dict]:
    """Parse Exa's formatted search text into normalized result cards."""
    text = str(text or "").strip()
    if not text:
        return []

    # Some server versions return JSON instead of the formatted text result.
    if text.startswith(("{", "[")):
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None
        raw_results = (
            payload.get("results") if isinstance(payload, dict) else None
        )
        if isinstance(raw_results, list):
            cards: list[dict] = []
            for raw in raw_results:
                if not isinstance(raw, dict):
                    continue
                link = str(raw.get("url") or raw.get("link") or "").strip()
                if not link:
                    continue
                highlights = raw.get("highlights")
                details = (
                    "\n".join(str(item) for item in highlights if item)
                    if isinstance(highlights, list)
                    else str(raw.get("text") or raw.get("summary") or "")
                )
                cards.append(
                    {
                        "title": str(raw.get("title") or link).strip(),
                        "link": link,
                        "summary": " ".join(details.split()),
                        "details": details.strip(),
                        "published": str(
                            raw.get("publishedDate")
                            or raw.get("published")
                            or ""
                        ).strip(),
                        "site": urlparse(link).netloc,
                    }
                )
                if len(cards) >= limit:
                    break
            return cards

    # Skip Exa's leading "Note: ..." lines before the first result block.
    lines = text.splitlines()
    while lines and (not lines[0].strip() or lines[0].startswith("Note:")):
        lines.pop(0)
    cleaned = "\n".join(lines)
    blocks = re.split(r"\n\s*---\s*\n", cleaned)
    cards = []
    seen: set[str] = set()
    for block in blocks:
        fields: dict[str, list[str]] = {}
        current = ""
        for raw_line in block.splitlines():
            line = raw_line.rstrip()
            match = re.match(
                r"^(Title|URL|Published|Author|Highlights|Text):\s*(.*)$",
                line,
            )
            if match:
                current = match.group(1).lower()
                fields.setdefault(current, [])
                if match.group(2).strip():
                    fields[current].append(match.group(2).strip())
                continue
            if current:
                # Keep blank lines in Highlights/Text so the place modal can
                # render the original headings and paragraph breaks.
                fields.setdefault(current, []).append(line.strip())
        link = " ".join(fields.get("url", [])).strip()
        if not link or link in seen:
            continue
        seen.add(link)
        title = " ".join(fields.get("title", [])).strip() or link
        detail_lines = fields.get("highlights") or fields.get("text") or []
        details = "\n".join(detail_lines).strip()
        cards.append(
            {
                "title": title,
                "link": link,
                "summary": " ".join(details.split()),
                "details": details,
                "published": " ".join(fields.get("published", [])).strip(),
                "site": urlparse(link).netloc,
            }
        )
        if len(cards) >= limit:
            break
    return cards


def exa_web_search(
    keyword: str,
    num_results: int = EXA_SEARCH_RESULTS,
    objective: str = "",
) -> list[dict]:
    """Search the web through Exa's ``web_search_exa`` MCP tool."""
    keyword = " ".join(str(keyword or "").split())
    if not keyword:
        return []
    num_results = max(1, min(int(num_results), 10))
    objective = " ".join(str(objective or "").split())
    if not objective:
        objective = (
            "Find authoritative, current web pages that directly answer: "
            f"{keyword}"
        )
    try:
        with _exa_client() as client:
            result = client.call_tool(
                "web_search_exa",
                {
                    "query": keyword,
                    "numResults": num_results,
                    "objective": objective,
                },
            )
    except ExaMCPError:
        raise
    except Exception as exc:
        raise ExaMCPError(f"Exa MCP search failed: {exc}") from exc

    if result.get("isError"):
        message = _exa_text_content(result) or "Exa MCP returned an error."
        raise ExaMCPError(message)
    text = _exa_text_content(result)
    if not text:
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            text = json.dumps(structured, ensure_ascii=False)
    return _exa_parse_search_text(text, num_results)


def exa_answer_prompt(question: str, cards: list[dict]) -> str:
    """Build a grounded answer prompt from Exa search result cards."""
    blocks: list[str] = []
    used = 0
    for index, card in enumerate(cards, 1):
        block = (
            f"[{index}] {card.get('title', '')}\n"
            f"URL: {card.get('link', '')}\n"
            f"Site: {card.get('site', '')}\n"
            f"Published: {card.get('published', '') or 'unknown'}\n"
            f"Excerpt: {card.get('summary', '')}"
        )
        if used + len(block) > EXA_CONTEXT_CHARS:
            break
        blocks.append(block)
        used += len(block)
    return EXA_ANSWER_PROMPT.format(
        context="\n\n".join(blocks) or "(no search results)",
        question=question,
    )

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
EXA_MCP_TOOLS = (
    "web_search_exa,web_fetch_exa,web_search_advanced_exa"
)
EXA_MCP_CONFIG_FILE = SCRIPT_DIR / ".chat" / "exa_mcp.json"
EXA_MCP_TIMEOUT = 90.0
EXA_SEARCH_RESULTS = 5
# Exa answers use the main chat answer model in chat.py, so the resident answer
# model handles both local chat and web-grounded answers.
EXA_ANSWER_MODEL = chat.EXA_ANSWER_MODEL
EXA_CONTEXT_CHARS = 24_000

# Speed path for answer generation. Exa's "lite" search type serves cached
# content with much lower latency than "auto"; highlights give the model the
# facts it needs without downloading full pages. If lite cannot serve the
# request (or returns no sources) the code escalates to "auto" and finally to
# web_search_exa, so slower searches are only used when they are needed.
EXA_FAST_SEARCH_TYPE = "lite"
EXA_FAST_HIGHLIGHTS_MAX_CHARS = 2_500
EXA_FAST_TEXT_MAX_CHARS = 0

# Reuse initialized MCP sessions across searches. The HTTP transport keeps a
# session id, so a second search only pays for the tools/call request instead
# of initialize + notifications/initialized + tools/list on every question.
EXA_CLIENT_POOL_LIMIT = 2
EXA_CLIENT_IDLE_TTL = 300.0
_EXA_CLIENT_POOL: list[tuple[float, object]] = []
_EXA_CLIENT_POOL_LOCK = threading.Lock()

# These errors affect every Exa tool and every retry. Escalating from lite to
# auto or from advanced search to web_search_exa would only spend more time
# and more of the anonymous rate allowance before showing the same message.
_EXA_NON_RETRYABLE_MARKERS = (
    "rate limit",
    "rate-limit",
    "quota",
    "too many requests",
    "payment",
    "credit",
    "401",
    "403",
    "unauthorized",
    "forbidden",
    "api key",
    "exa_api_key",
)

# A limit error is different from a bad key or a forbidden request. When the
# anonymous daily allowance is exhausted, the chat should keep working by
# falling back to /research_with_the_news instead of showing an Exa error.
EXA_LIMIT_MARKERS = (
    "rate limit",
    "rate-limit",
    "too many requests",
    "quota",
    "429",
    "daily limit",
    "daily usage",
    "usage limit",
    "limit reached",
    "limit exceeded",
    "exceeded your",
    "out of credits",
    "free tier",
)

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

Be concise and direct: aim for roughly 120-220 words, using short paragraphs or
bullet points. Do not restate the question. If the question asks for an
explanation, give the key points and the most important details rather than an
exhaustive survey. If the question asks about products on Amazon, name the
specific products that appear in the Amazon result titles instead of only
describing the category.

<conversation_context>
{memory}
</conversation_context>

<search_results>
{context}
</search_results>

Question: {question}

Answer:"""


class ExaMCPError(RuntimeError):
    """A configuration, transport, or tool error from the Exa MCP server."""


# Amazon product questions are searched inside Amazon so the answer can cite
# real product pages instead of generic review articles. The intent words keep
# a company question such as "what is Amazon's stock price" from being forced
# into Amazon's product catalogue.
AMAZON_DOMAINS = ("amazon.com", "www.amazon.com")
AMAZON_PRODUCT_PATTERN = re.compile(r"\bamazon(?:\.(?:com|co\.uk|ca|de|co\.jp|fr|it|es))?\b", re.IGNORECASE)
AMAZON_PRODUCT_INTENT_PATTERN = re.compile(
    r"\b(?:products?|buy|buying|purchase|purchasing|price|prices|pricing|"
    r"best|recommend|recommendations?|review|reviews|deal|deals|cheap|"
    r"cheapest|shop|shopping|order|orders|gift|gifts|under|budget|top|"
    r"compare|sale|link|links|where\s+to\s+buy|show|list|find|give|"
    r"suggest|options?|choices?|items?|models?|gear|looking\s+for|need|"
    r"want)\b",
    re.IGNORECASE,
)
AMAZON_PRODUCT_LINK_PATTERN = re.compile(
    r"https?://(?:www\.)?amazon\.[^/\s]+/(?:[^\s]*/)?(?:dp|gp/product)/",
    re.IGNORECASE,
)
AMAZON_NON_PRODUCT_PATTERN = re.compile(
    r"\b(?:stock|stocks|share|shares|ticker|nasdaq|revenue|earnings|"
    r"profit|market\s+cap|valuation|invest(?:ment|or|ing)?|company|"
    r"ceo|founder|employees?|headquarters|lawsuit|antitrust|aws|"
    r"cloud|prime\s+video|history|who\s+owns|business)\b",
    re.IGNORECASE,
)

def is_amazon_product_question(text: str) -> bool:
    """Whether a question asks for Amazon products rather than company facts."""
    value = " ".join(str(text or "").split())
    if AMAZON_NON_PRODUCT_PATTERN.search(value):
        return False
    return bool(
        AMAZON_PRODUCT_PATTERN.search(value)
        and AMAZON_PRODUCT_INTENT_PATTERN.search(value)
    )

def _amazon_product_link(card: dict) -> str:
    link = str(card.get("link") or "").strip()
    if not link:
        return ""
    parsed = urlparse(link)
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    if not (host == "amazon.com" or host.startswith("amazon.")):
        return ""
    return link

def amazon_product_links(cards: list[dict], query: str) -> list[dict]:
    """Return real Amazon product-page links from search cards.

    Prefer canonical ``/dp/`` and ``/gp/product/`` product pages. If the
    search only returned Amazon category or search pages, they are still
    better than no Amazon link at all.
    """
    product: list[dict] = []
    other: list[dict] = []
    seen: set[str] = set()
    for card in cards or []:
        link = _amazon_product_link(card)
        if not link or link in seen:
            continue
        seen.add(link)
        item = {
            "title": " ".join(str(card.get("title") or "").split())
            or link,
            "link": link,
        }
        if AMAZON_PRODUCT_LINK_PATTERN.search(link):
            product.append(item)
        else:
            other.append(item)
    links = product or other
    if links:
        return links[:6]
    keyword = " ".join(str(query or "").split()) or "products"
    return [
        {
            "title": f'Search Amazon for "{keyword}"',
            "link": "https://www.amazon.com/s?k=" + quote_plus(keyword),
            "search": True,
        }
    ]


IMAGE_NOUN_PATTERN = re.compile(
    r"\b(?:images?|photos?|pictures?|pics?|photographs?|illustrations?|"
    r"drawings?|wallpapers?|galleries|gallery|visuals?)\b",
    re.IGNORECASE,
)
IMAGE_REQUEST_PATTERN = re.compile(
    r"\b(?:show|find|give|see|view|display|fetch|look\s+(?:at|for)|get)\b",
    re.IGNORECASE,
)
IMAGE_TECHNICAL_PATTERN = re.compile(
    r"\b(?:images?|photos?|pictures?)\s+(?:processing|recognition|"
    r"classification|segmentation|compression|generation|editing|"
    r"analysis|format|resolution|quality|models?|encoder|decoder|"
    r"synthesis|filters?|codecs?)\b",
    re.IGNORECASE,
)
IMAGE_LOOK_LIKE_PATTERN = re.compile(
    r"\bwhat\s+(?:does|do|did)\b.+?\blook\s+like\b",
    re.IGNORECASE,
)
IMAGE_MARKDOWN_PATTERN = re.compile(
    r"!\[[^\]]*\]\((https?://[^)\s]+)\)", re.IGNORECASE
)
IMAGE_HTML_PATTERN = re.compile(
    r"<img\b[^>]*?\bsrc=[\"'](https?://[^\"']+)[\"']",
    re.IGNORECASE,
)
IMAGE_IGNORE_PATTERN = re.compile(
    r"(?:favicon|sprite(?:sheet)?|tracking[_-]?pixel)[^/]*$",
    re.IGNORECASE,
)

def is_image_question(text: str) -> bool:
    """Whether a question asks to see, find, or describe pictures."""
    value = " ".join(str(text or "").split())
    if not value:
        return False
    if IMAGE_LOOK_LIKE_PATTERN.search(value):
        return True
    if IMAGE_TECHNICAL_PATTERN.search(value) and not re.search(
        r"\b(?:photos?|pictures?|pics?)\b", value, re.IGNORECASE
    ):
        return False
    return bool(
        IMAGE_NOUN_PATTERN.search(value)
        and IMAGE_REQUEST_PATTERN.search(value)
    )

def exa_result_images(cards: list[dict], limit: int = 6) -> list[dict]:
    """Extract image URLs from Exa result cards and their excerpts."""
    images: list[dict] = []
    seen: set[str] = set()

    def add(url: object, card: dict) -> None:
        value = html.unescape(str(url or "").strip())
        if not value or value in seen:
            return
        if not re.match(r"^https?://", value, re.IGNORECASE):
            return
        if IMAGE_IGNORE_PATTERN.search(value):
            return
        seen.add(value)
        source = str(card.get("link") or "").strip()
        images.append(
            {
                "url": value,
                "title": " ".join(str(card.get("title") or "").split())
                or "Image",
                "source": source,
            }
        )

    for card in cards or []:
        if len(images) >= limit:
            break
        add(card.get("image"), card)
        details = str(card.get("details") or card.get("summary") or "")
        for match in IMAGE_MARKDOWN_PATTERN.finditer(details):
            add(match.group(1), card)
            if len(images) >= limit:
                break
        if len(images) >= limit:
            break
        for match in IMAGE_HTML_PATTERN.finditer(details):
            add(match.group(1), card)
            if len(images) >= limit:
                break
    return images


YOUTUBE_DOMAINS = ("youtube.com", "www.youtube.com", "youtu.be")
YOUTUBE_QUESTION_PATTERN = re.compile(r"\byoutube\b", re.IGNORECASE)
YOUTUBE_VIDEO_NOUN_PATTERN = re.compile(
    r"\b(?:videos?|clips?|shorts?|footage)\b", re.IGNORECASE
)
VIDEO_REQUEST_PATTERN = re.compile(
    r"\b(?:show|find|give|see|watch|list|recommend|search|"
    r"looking\s+for|best|top|good)\b",
    re.IGNORECASE,
)
VIDEO_TECHNICAL_PATTERN = re.compile(
    r"\b(?:videos?)\s+(?:codecs?|encoders?|decoders?|encoding|"
    r"decoding|compression|processing|editing|formats?|resolution|"
    r"quality|players?|streaming|conferencing|generation|synthesis|"
    r"recognition|analytics?|surveillance)\b",
    re.IGNORECASE,
)
YOUTUBE_VIDEO_ID_PATTERN = re.compile(
    r"(?:youtube\.com/(?:watch\?(?:[^#\s]*&)?v=|"
    r"shorts/|embed/|live/)|youtu\.be/)([A-Za-z0-9_-]{11})",
    re.IGNORECASE,
)

def is_youtube_video_question(text: str) -> bool:
    """Whether a question asks to see videos.

    Any request for videos is treated as a YouTube request, even when the
    question does not spell out "YouTube". Technical video topics such as
    codecs, encoding, or video processing are excluded unless YouTube is
    named explicitly.
    """
    value = " ".join(str(text or "").split())
    if not YOUTUBE_VIDEO_NOUN_PATTERN.search(value):
        return False
    if YOUTUBE_QUESTION_PATTERN.search(value):
        return True
    if VIDEO_TECHNICAL_PATTERN.search(value):
        return False
    return bool(VIDEO_REQUEST_PATTERN.search(value))

def _youtube_video_id(value: object) -> str:
    match = YOUTUBE_VIDEO_ID_PATTERN.search(str(value or ""))
    return match.group(1) if match else ""

def exa_result_videos(cards: list[dict], limit: int = 6) -> list[dict]:
    """Extract YouTube video cards from Exa search results."""
    videos: list[dict] = []
    seen: set[str] = set()
    for card in cards or []:
        if len(videos) >= limit:
            break
        link = str(card.get("link") or "")
        video_id = _youtube_video_id(link)
        if not video_id:
            details = str(card.get("details") or card.get("summary") or "")
            video_id = _youtube_video_id(details)
        if not video_id or video_id in seen:
            continue
        seen.add(video_id)
        title = " ".join(str(card.get("title") or "").split())
        thumbnail = str(card.get("image") or "").strip()
        videos.append(
            {
                "id": video_id,
                "title": title or f"YouTube video {video_id}",
                "duration": 0,
                "channel": "",
                "thumbnail": thumbnail,
                "upload_date": "",
                "published": "",
                "published_text": "",
                "url": f"https://www.youtube.com/watch?v={video_id}",
            }
        )
    return videos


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
    if "tools=" not in url and "mcp.exa.ai" in url:
        separator = "&" if "?" in url else "?"
        url = f"{url}{separator}tools={EXA_MCP_TOOLS}"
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


def _new_exa_client(*, fast: bool = True):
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
        # The fast path already knows the Exa tool names. Skipping tool
        # discovery saves a full HTTP round trip on a cold session; skipping
        # the initialized notification saves another. A normal (spec-
        # compliant) connect is retried automatically if the fast call fails.
        list_tools=not fast,
        notify_initialized=not fast,
    )


def _exa_client(*, fast: bool = True):
    """Create an unconnected Exa MCP client."""
    return _new_exa_client(fast=fast)


def _take_exa_client():
    """Pop a warm client from the pool, discarding sessions past their TTL."""
    now = time.monotonic()
    stale = []
    with _EXA_CLIENT_POOL_LOCK:
        while _EXA_CLIENT_POOL:
            used_at, client = _EXA_CLIENT_POOL.pop()
            if now - used_at <= EXA_CLIENT_IDLE_TTL:
                return client
            stale.append(client)
    for client in stale:
        _close_exa_client(client)
    return None


def _return_exa_client(client) -> None:
    with _EXA_CLIENT_POOL_LOCK:
        if len(_EXA_CLIENT_POOL) < EXA_CLIENT_POOL_LIMIT:
            _EXA_CLIENT_POOL.append((time.monotonic(), client))
            return
    _close_exa_client(client)


def _close_exa_client(client) -> None:
    try:
        client.close()
    except Exception:
        pass


def _exa_error_is_global(exc: Exception) -> bool:
    """Whether an Exa error applies to every tool, so retries cannot help."""
    message = str(exc).lower()
    return any(marker in message for marker in _EXA_NON_RETRYABLE_MARKERS)


def is_exa_limit_error(exc: Exception) -> bool:
    """Whether an Exa failure is a rate/quota/daily-limit error."""
    message = str(exc).lower()
    return any(marker in message for marker in EXA_LIMIT_MARKERS)


def _exa_call_tool(name: str, arguments: dict) -> dict:
    """Call an Exa tool, reusing a warm MCP session when possible.

    A pooled session may have expired server-side; in that case the client is
    discarded and the same tool call is retried with a fresh fast session and
    then with a fully initialized session.
    """
    cached = _take_exa_client()
    if cached is not None:
        try:
            result = cached.call_tool(name, arguments)
        except ExaMCPError as exc:
            _close_exa_client(cached)
            if _exa_error_is_global(exc):
                raise
        except Exception as exc:
            _close_exa_client(cached)
            last_error: ExaMCPError | None = ExaMCPError(
                f"Exa MCP {name} failed: {exc}"
            )
        else:
            _return_exa_client(cached)
            return result
    else:
        last_error = None

    for fast in (True, False):
        client = _new_exa_client(fast=fast)
        try:
            client.connect()
            result = client.call_tool(name, arguments)
        except ExaMCPError as exc:
            last_error = exc
            _close_exa_client(client)
            if _exa_error_is_global(exc):
                raise
        except Exception as exc:
            last_error = ExaMCPError(f"Exa MCP {name} failed: {exc}")
            _close_exa_client(client)
        else:
            _return_exa_client(client)
            return result
    assert last_error is not None
    raise last_error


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
                        "image": str(
                            raw.get("image")
                            or raw.get("imageUrl")
                            or ""
                        ).strip(),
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
                r"^(Title|URL|Published|Author|Image|Highlights|Text):\s*(.*)$",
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
                "image": " ".join(fields.get("image", [])).strip(),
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
        result = _exa_call_tool(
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


def exa_advanced_search(
    question: str,
    num_results: int = EXA_SEARCH_RESULTS,
    text_max_characters: int = EXA_FAST_TEXT_MAX_CHARS,
    search_type: str = EXA_FAST_SEARCH_TYPE,
    on_progress: Callable[[str], None] | None = None,
    on_source: Callable[[dict], None] | None = None,
    include_domains: list[str] | tuple[str, ...] | None = None,
) -> list[dict]:
    """Ask Exa's advanced web search tool and return normalized cards.

    ``search_type="lite"`` (the default) uses Exa's low-latency cached search
    with highlights instead of full page text. If lite is unsupported for the
    request or returns no sources, the call automatically retries with the
    slower ``auto`` type. ``on_progress`` receives status lines; ``on_source``
    receives each parsed source card as soon as the result is available.
    """
    question = " ".join(str(question or "").split())
    if not question:
        return []
    num_results = max(1, min(int(num_results), 10))
    attempts: list[str] = []
    for candidate in (str(search_type or "").strip().lower(), "auto"):
        if candidate and candidate not in attempts:
            attempts.append(candidate)

    last_error: ExaMCPError | None = None
    for attempt_type in attempts:
        arguments: dict = {
            "query": question,
            "numResults": num_results,
            "type": attempt_type,
            "enableHighlights": True,
            "highlightsMaxCharacters": EXA_FAST_HIGHLIGHTS_MAX_CHARS,
        }
        if include_domains:
            arguments["includeDomains"] = list(include_domains)
        if text_max_characters > 0:
            arguments["textMaxCharacters"] = max(
                500, int(text_max_characters)
            )
        if on_progress is not None:
            label = "fast lite" if attempt_type == "lite" else attempt_type
            on_progress(f"[exa: {label} search…]")
        try:
            result = _exa_call_tool("web_search_advanced_exa", arguments)
        except ExaMCPError as exc:
            last_error = exc
            if _exa_error_is_global(exc):
                raise
            continue
        except Exception as exc:
            last_error = ExaMCPError(f"Exa advanced search failed: {exc}")
            continue

        if result.get("isError"):
            last_error = ExaMCPError(
                _exa_text_content(result)
                or "Exa advanced search returned an error."
            )
            if _exa_error_is_global(last_error):
                raise last_error
            continue

        text = _exa_text_content(result)
        if not text:
            structured = result.get("structuredContent")
            if isinstance(structured, dict):
                text = json.dumps(structured, ensure_ascii=False)
        cards = _exa_parse_search_text(text, num_results)
        last_error = None
        if not cards:
            continue
        if on_progress is not None:
            on_progress(
                f"[exa: received {len(cards)} source(s) from "
                f"{attempt_type} search]"
            )
        if on_source is not None:
            for card in cards:
                on_source(card)
        return cards

    if last_error is not None:
        raise last_error
    return []


def exa_answer_search(
    question: str,
    num_results: int = EXA_SEARCH_RESULTS,
    objective: str = "",
    on_progress: Callable[[str], None] | None = None,
    on_source: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Fastest source-gathering path for an answer.

    Try the low-latency advanced search first (lite, then auto as needed).
    Only when both return no usable sources does it fall back to
    ``web_search_exa``. This keeps the common case fast while preserving a
    second, differently-ranked source when advanced search is unavailable.
    """
    last_error: ExaMCPError | None = None
    image_question = is_image_question(question)
    youtube_question = is_youtube_video_question(question)
    if is_amazon_product_question(question):
        include_domains: list[str] | None = list(AMAZON_DOMAINS)
    elif youtube_question:
        include_domains = list(YOUTUBE_DOMAINS)
    else:
        include_domains = None
    # Image questions need result metadata that lite searches sometimes omit,
    # so use the full search type and ask for a few more pages to gather a
    # useful set of pictures.
    if image_question:
        num_results = max(num_results, 8)
    try:
        cards = exa_advanced_search(
            question,
            num_results=num_results,
            search_type="auto" if image_question else EXA_FAST_SEARCH_TYPE,
            on_progress=on_progress,
            on_source=on_source,
            include_domains=include_domains,
        )
    except ExaMCPError as exc:
        if _exa_error_is_global(exc):
            raise
        cards = []
        last_error = exc
    if cards:
        return cards

    if on_progress is not None:
        on_progress("[exa: advanced search had no sources; trying web_search_exa…]")
    try:
        cards = exa_web_search(
            question,
            num_results=num_results,
            objective=objective,
        )
    except ExaMCPError:
        if last_error is not None:
            raise last_error
        raise
    if cards and on_source is not None:
        for card in cards:
            on_source(card)
    return cards


def exa_answer_prompt(
    question: str, cards: list[dict], memory: str = ""
) -> str:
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
        memory=str(memory or "").strip() or "(none)",
    )

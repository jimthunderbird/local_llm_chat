"""Fetch MCP web page reader for /web_fetch_mcp.

The official Fetch MCP server (``mcp-server-fetch``) converts a web page to
Markdown. This module runs it over stdio, follows the server's paginated
truncation notes, and shapes the result into the reader item used by the
existing article modal.
"""

from __future__ import annotations

from .core import *

WEB_FETCH_MCP_TIMEOUT = 180.0
WEB_FETCH_PAGE_CHARS = 200_000
WEB_FETCH_MAX_CHUNKS = 5
WEB_FETCH_MCP_COMMAND = [
    "uvx",
    "mcp-server-fetch",
    # The user explicitly asks to fetch this page; Medium and similar sites
    # otherwise refuse autonomous readers through robots.txt.
    "--ignore-robots-txt",
    "--timeout-ms",
    "60000",
]

WEB_FETCH_TRUNCATION_RE = re.compile(
    r"<error>Content truncated\. Call the fetch tool with a start_index "
    r"of (\d+) to get more content\.</error>"
)
WEB_FETCH_IMAGE_RE = re.compile(
    r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)"
)

# Medium custom publication domains look like ordinary hosts to a plain
# reader. These are common ones; content markers below catch the rest.
WEB_FETCH_MEDIUM_HOSTS = (
    "medium.com",
    "plainenglish.io",
    "towardsdatascience.com",
    "betterprogramming.pub",
    "uxdesign.cc",
    "devgenius.io",
    "gitconnected.com",
    "blog.devgenius.io",
    "levelup.gitconnected.com",
    "stackademic.com",
)
WEB_FETCH_MEDIUM_MARKERS = (
    "miro.medium.com",
    "cdn-client.medium.com",
    "medium.com/@",
    "press enter or click to view image in full size",
)
WEB_FETCH_MEDIUM_MIRROR = "https://freedium-mirror.cfd/{url}"


class WebFetchMCPError(RuntimeError):
    """A configuration, transport, or tool error from the Fetch MCP server."""


def _new_web_fetch_client():
    # Imported at call time so the feature module depends on the shared MCP
    # client without adding another module-level import cycle.
    from .robinhood import _RobinhoodMCPClient

    return _RobinhoodMCPClient(
        {
            "command": list(WEB_FETCH_MCP_COMMAND),
            "env": dict(os.environ),
        },
        timeout=WEB_FETCH_MCP_TIMEOUT,
        label="Fetch MCP",
        error_type=WebFetchMCPError,
        allow_no_token=True,
    )


def _content_text(result: dict) -> str:
    content = result.get("content") if isinstance(result, dict) else None
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        text = block.get("text")
        if isinstance(text, str) and text.strip():
            parts.append(text)
    return "\n".join(parts).strip()


def _strip_contents_prefix(text: str) -> str:
    """Remove the MCP server's ``Contents of <url>:`` header line."""
    lines = str(text or "").splitlines()
    if (
        lines
        and lines[0].startswith("Contents of ")
        and lines[0].rstrip().endswith(":")
    ):
        return "\n".join(lines[1:])
    return str(text or "")


def _fetch_markdown_with_client(client, url: str) -> str:
    """Fetch one URL with an already-connected Fetch MCP client."""
    chunks: list[str] = []
    start_index = 0
    truncated = False
    for _ in range(WEB_FETCH_MAX_CHUNKS):
        try:
            result = client.call_tool(
                "fetch",
                {
                    "url": url,
                    "max_length": WEB_FETCH_PAGE_CHARS,
                    "start_index": start_index,
                    "raw": False,
                    "timeout_ms": 60000,
                },
            )
        except Exception as exc:
            raise WebFetchMCPError(
                f"Fetch MCP call failed: {exc}"
            ) from exc
        if not isinstance(result, dict):
            raise WebFetchMCPError("Fetch MCP returned an invalid result.")
        text = _content_text(result)
        if result.get("isError"):
            raise WebFetchMCPError(
                text or "Fetch MCP could not fetch this page."
            )
        text = _strip_contents_prefix(text)
        match = WEB_FETCH_TRUNCATION_RE.search(text)
        if match:
            truncated = True
            text = text[: match.start()].rstrip()
            next_index = int(match.group(1))
        else:
            truncated = False
            next_index = 0
        chunks.append(text)
        if not truncated or next_index <= start_index:
            break
        start_index = next_index
    markdown = "".join(chunks).strip()
    if truncated:
        markdown += (
            "\n\n[Content truncated by /web_fetch_mcp after "
            f"{len(markdown):,} characters.]"
        )
    return markdown


def _medium_host(url: str) -> bool:
    host = (urlparse(str(url or "")).netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return any(
        host == domain or host.endswith("." + domain)
        for domain in WEB_FETCH_MEDIUM_HOSTS
    )


def _medium_mirror_url(url: str) -> str:
    host = (urlparse(str(url or "")).netloc or "").lower()
    if host.endswith("freedium-mirror.cfd") or host.endswith("freedium.cfd"):
        return ""
    return WEB_FETCH_MEDIUM_MIRROR.format(url=str(url or "").strip())


def _looks_like_medium(url: str, markdown: str) -> bool:
    if _medium_host(url):
        return True
    lowered = str(markdown or "").lower()
    return any(marker in lowered for marker in WEB_FETCH_MEDIUM_MARKERS)


def fetch_web_page_markdown(url: str) -> str:
    """Fetch one URL through the Fetch MCP server and return its Markdown.

    The server returns a truncation note with the next ``start_index`` when a
    page is longer than one response. Follow those notes so the reader gets
    the whole page, up to a bounded number of chunks.

    Medium serves only a preview to a plain reader even when robots are
    ignored. When the page looks like Medium, retry the same MCP fetch against
    the freedium mirror, which renders the complete story.
    """
    value = str(url or "").strip()
    if not re.match(r"^https?://", value, re.IGNORECASE):
        raise ValueError("Missing or invalid web URL")

    client = _new_web_fetch_client()
    try:
        client.connect()
        try:
            markdown = _fetch_markdown_with_client(client, value)
        except WebFetchMCPError:
            mirror_url = _medium_mirror_url(value)
            if not mirror_url or not _medium_host(value):
                raise
            markdown = _fetch_markdown_with_client(client, mirror_url)

        if _looks_like_medium(value, markdown):
            mirror_url = _medium_mirror_url(value)
            if mirror_url:
                try:
                    mirrored = _fetch_markdown_with_client(client, mirror_url)
                except WebFetchMCPError:
                    mirrored = ""
                if mirrored and len(mirrored) > len(markdown):
                    markdown = mirrored
        return markdown
    finally:
        client.close()


def _strip_inline_markdown(text: str) -> str:
    """Reduce inline Markdown to readable plain text."""
    value = str(text or "")
    value = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", value)
    value = re.sub(r"`([^`]*)`", r"\1", value)
    value = re.sub(r"\*\*([^*]+)\*\*", r"\1", value)
    value = re.sub(r"__([^_]+)__", r"\1", value)
    value = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"\1", value)
    value = re.sub(r"(?<!\w)_([^_\n]+)_(?!\w)", r"\1", value)
    value = re.sub(r"~~([^~]+)~~", r"\1", value)
    value = re.sub(r"<[^>]+>", "", value)
    value = value.replace("|", " ")
    value = value.replace("&nbsp;", " ")
    try:
        value = html.unescape(value)
    except Exception:
        pass
    return " ".join(value.split()).strip()


def markdown_title(markdown: str, url: str) -> str:
    """Use the first Markdown heading as the title, with a URL-slug fallback."""
    for line in str(markdown or "").splitlines():
        match = re.match(r"^[ \t]{0,3}#{1,6}[ \t]+(.+)$", line)
        if match:
            title = _strip_inline_markdown(match.group(1))
            if title:
                return title
    parsed = urlparse(str(url or ""))
    slug = unquote(parsed.path.rstrip("/").rsplit("/", 1)[-1])
    slug = re.sub(r"\.(?:html?|php|aspx?)$", "", slug, flags=re.IGNORECASE)
    slug = re.sub(r"[-_+]+", " ", slug).strip()
    if slug:
        return slug[:1].upper() + slug[1:]
    return parsed.netloc or "Web page"


def markdown_plain_paragraphs(markdown: str) -> list[str]:
    """Extract plain-text paragraphs for translation, read-aloud, and learning."""
    text = str(markdown or "")
    text = re.sub(r"<error>.*?</error>", "", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"```[^\n]*\n(.*?)(?:```|$)", r"\1", text, flags=re.S)
    text = re.sub(r"^[ \t]{0,3}#{1,6}[ \t]*", "", text, flags=re.M)
    text = re.sub(r"^[ \t]*[-*+][ \t]+", "", text, flags=re.M)
    text = re.sub(r"^[ \t]*\d+[.)][ \t]+", "", text, flags=re.M)
    text = re.sub(r"^[ \t]*>[ \t]?", "", text, flags=re.M)
    text = re.sub(r"^[ \t]*\|?(?:[ \t]*:?-{3,}:?[ \t]*\|)+[ \t]*$", "", text, flags=re.M)
    paragraphs: list[str] = []
    for raw in re.split(r"\n\s*\n+", text):
        clean = _strip_inline_markdown(raw)
        if clean:
            paragraphs.append(clean)
    return paragraphs


def markdown_images(markdown: str, limit: int = 8) -> list[str]:
    images: list[str] = []
    for match in WEB_FETCH_IMAGE_RE.finditer(str(markdown or "")):
        url = match.group(2).strip()
        if url and url not in images:
            images.append(url)
        if len(images) >= limit:
            break
    return images


def build_web_fetch_item(url: str, markdown: str) -> dict:
    """Shape a fetched page into the article-reader item shape."""
    value = str(url or "").strip()
    paragraphs = markdown_plain_paragraphs(markdown)
    parsed = urlparse(value)
    host = (parsed.netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    summary = paragraphs[0][:400] if paragraphs else ""
    title = markdown_title(markdown, value)
    return {
        "title": title,
        "link": value,
        "source": host or "Web",
        "section": "",
        "published": "",
        "summary": summary,
        "paragraphs": paragraphs,
        "images": markdown_images(markdown),
        "article_blocks": [
            {
                "type": "markdown",
                "text": str(markdown or "").strip(),
                "plain_text": "\n\n".join(paragraphs),
            }
        ],
        "complete": True,
        "learnable": True,
        "findable": True,
        "learn_noun": "page",
    }

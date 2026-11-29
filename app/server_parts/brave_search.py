"""Brave Search result fetching for the /brave_search command."""

from __future__ import annotations

from .core import *

BRAVE_SEARCH_URL = "https://search.brave.com/search"
BRAVE_BASE_URL = "https://search.brave.com"
BRAVE_SOURCE_LABEL = "Brave Search"
BRAVE_RESULT_LIMIT = 10
BRAVE_RESULT_TYPES = {
    "web",
    "news",
    "faq",
    "video",
    "videos",
    "discussion",
    "discussions",
    "infobox",
    "recipe",
    "product",
}
BRAVE_HEADERS = {
    **chat.HTTP_HEADERS,
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}
_BRAVE_BLOCKED_MARKERS = (
    "captcha",
    "challenge-platform",
    "just a moment...",
    "unusual traffic",
)
_BRAVE_CACHE_TTL_SECONDS = 10 * 60
_BRAVE_CACHE: dict[tuple[str, int], tuple[float, list[dict]]] = {}
_BRAVE_CACHE_LOCK = threading.Lock()


def _brave_clean_text(value: object) -> str:
    text = html.unescape(re.sub(r"<[^>]*>", " ", str(value or "")))
    return " ".join(text.split())


def _brave_classes(attributes: dict[str, str]) -> set[str]:
    return set(attributes.get("class", "").split())


class _BraveSearchHTMLParser(HTMLParser):
    """Collect web-result cards from a Brave Search results page."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._depth = 0
        self._result: dict | None = None
        self._result_depth = 0
        self._snippet_depth: int | None = None
        self._title_depth: int | None = None
        self._url_depth: int | None = None
        self._site_depth: int | None = None
        self.results: list[dict] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        self._depth += 1
        attributes = {
            name.lower(): (value or "") for name, value in attrs
        }
        tokens = _brave_classes(attributes)
        data_type = attributes.get("data-type", "").lower()
        if (
            self._result is None
            and tag == "div"
            and "snippet" in tokens
            and data_type in BRAVE_RESULT_TYPES
            and attributes.get("data-pos")
        ):
            self._result = {
                "href": "",
                "anchor_title": "",
                "title_parts": [],
                "snippet_parts": [],
                "url_parts": [],
                "site_parts": [],
            }
            self._result_depth = self._depth
            self._snippet_depth = None
            self._title_depth = None
            self._url_depth = None
            self._site_depth = None
        if self._result is None:
            return

        if tag == "a" and not self._result["href"]:
            self._result["href"] = attributes.get("href", "").strip()
            self._result["anchor_title"] = attributes.get("title", "").strip()
        elif tag == "div" and "generic-snippet" in tokens:
            self._snippet_depth = self._depth
        elif tag == "div" and "search-snippet-title" in tokens:
            self._title_depth = self._depth
            if not self._result["anchor_title"]:
                self._result["anchor_title"] = attributes.get("title", "").strip()
        elif (
            tag == "div"
            and "title" in tokens
            and not self._result["title_parts"]
            and self._title_depth is None
        ):
            self._title_depth = self._depth
            if not self._result["anchor_title"]:
                self._result["anchor_title"] = attributes.get("title", "").strip()
        elif tag == "cite" and "snippet-url" in tokens:
            self._url_depth = self._depth
        elif tag == "div" and "site-name-content" in tokens:
            self._site_depth = self._depth

    def handle_data(self, data: str) -> None:
        if self._result is None:
            return
        if self._snippet_depth is not None and self._depth >= self._snippet_depth:
            self._result["snippet_parts"].append(data)
        elif self._url_depth is not None and self._depth >= self._url_depth:
            self._result["url_parts"].append(data)
        elif self._title_depth is not None and self._depth >= self._title_depth:
            self._result["title_parts"].append(data)
        elif self._site_depth is not None and self._depth >= self._site_depth:
            self._result["site_parts"].append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._result is not None:
            if tag == "div" and (
                self._snippet_depth is not None
                and self._depth == self._snippet_depth
            ):
                self._snippet_depth = None
            if tag == "div" and (
                self._title_depth is not None
                and self._depth == self._title_depth
            ):
                self._title_depth = None
            if tag == "cite" and (
                self._url_depth is not None
                and self._depth == self._url_depth
            ):
                self._url_depth = None
            if tag == "div" and (
                self._site_depth is not None
                and self._depth == self._site_depth
            ):
                self._site_depth = None
            if tag == "div" and self._depth == self._result_depth:
                self._finish_result()
        self._depth -= 1

    def _finish_result(self) -> None:
        result = self._result
        self._result = None
        if result is None:
            return
        title = _brave_clean_text(" ".join(result["title_parts"]))
        if not title:
            title = _brave_clean_text(result["anchor_title"])
        snippet = _brave_clean_text(" ".join(result["snippet_parts"]))
        site = _brave_clean_text(" ".join(result["site_parts"]))
        raw_url = _brave_clean_text("".join(result["url_parts"]))
        segments = [part.strip() for part in raw_url.split("›") if part.strip()]
        displayed_url = "/".join(segments)
        if displayed_url and not displayed_url.startswith(("http://", "https://")):
            displayed_url = "https://" + displayed_url
        reliable_display = bool(segments) and all(
            not re.search(r"\s", segment) for segment in segments
        )
        href = str(result["href"] or "").strip()
        if href.startswith(("http://", "https://")):
            link = href
        elif reliable_display and displayed_url:
            link = displayed_url
        elif href.startswith("/"):
            link = BRAVE_BASE_URL + href
        else:
            link = ""
        if not title and not snippet:
            return
        self.results.append(
            {
                "title": title or site or "(untitled)",
                "href": href,
                "link": link,
                "site": site,
                "summary": snippet,
                "displayed_url": displayed_url,
            }
        )


def _brave_fetch_html(url: str) -> str:
    """Fetch a Brave page, preferring an HTTP/2 browser-like curl request.

    Brave returns HTTP 429 to ordinary HTTP/1.1 ``requests`` traffic (and to
    curl_cffi in this environment), while the system curl succeeds when it
    negotiates HTTP/2. Keep a requests fallback for machines without curl.
    """
    try:
        result = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--http2",
                "--compressed",
                "--max-time",
                "30",
                "-A",
                BRAVE_HEADERS["User-Agent"],
                "-H",
                f"Accept: {BRAVE_HEADERS['Accept']}",
                "-H",
                f"Accept-Language: {BRAVE_HEADERS['Accept-Language']}",
                url,
            ],
            capture_output=True,
            timeout=35,
            check=False,
        )
        if result.returncode == 0 and result.stdout:
            return result.stdout.decode("utf-8", errors="replace")
    except (OSError, subprocess.SubprocessError):
        pass

    try:
        response = requests.get(
            url,
            headers=BRAVE_HEADERS,
            timeout=(10, 30),
        )
        response.raise_for_status()
        return response.text
    except requests.RequestException as exc:
        raise RuntimeError(f"Brave Search failed: {exc}") from exc


def search_brave_web(
    keyword: str, limit: int = BRAVE_RESULT_LIMIT
) -> list[dict]:
    """Search search.brave.com and return normalized result cards."""
    keyword = " ".join(str(keyword or "").split())
    if not keyword:
        return []
    cache_key = (keyword.casefold(), max(1, int(limit)))
    now = time.time()
    with _BRAVE_CACHE_LOCK:
        cached = _BRAVE_CACHE.get(cache_key)
        if cached is not None and now - cached[0] < _BRAVE_CACHE_TTL_SECONDS:
            return [dict(item) for item in cached[1]]
    page = _brave_fetch_html(
        f"{BRAVE_SEARCH_URL}?q={quote_plus(keyword)}&source=web"
    )
    parser = _BraveSearchHTMLParser()
    try:
        parser.feed(page)
    except Exception as exc:
        raise RuntimeError(f"Could not parse Brave Search results: {exc}") from exc

    lowered = page.casefold()
    if not parser.results and any(
        marker in lowered for marker in _BRAVE_BLOCKED_MARKERS
    ):
        raise RuntimeError(
            "Brave Search returned a bot challenge instead of results."
        )

    results: list[dict] = []
    seen: set[str] = set()
    for item in parser.results:
        title = item.get("title", "").strip()
        href = item.get("href", "").strip()
        if not title or not href:
            continue
        key = href or title
        if key in seen:
            continue
        seen.add(key)
        results.append(item)
        if len(results) >= max(1, int(limit)):
            break

    cards = [
        {
            "title": item["title"],
            "link": item.get("link", ""),
            "summary": item.get("summary", ""),
            "site": item.get("site", ""),
        }
        for item in results
    ]
    with _BRAVE_CACHE_LOCK:
        _BRAVE_CACHE[cache_key] = (now, [dict(item) for item in cards])
        while len(_BRAVE_CACHE) > 64:
            _BRAVE_CACHE.pop(next(iter(_BRAVE_CACHE)))
    return cards

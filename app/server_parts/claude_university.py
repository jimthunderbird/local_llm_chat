"""claude.com and academy.claude.com search for /claude_university."""

from __future__ import annotations

from .core import *

CLAUDE_UNIVERSITY_BASE = "https://claude.com/"
CLAUDE_UNIVERSITY_SITEMAP_URL = "https://claude.com/sitemap.xml"
CLAUDE_UNIVERSITY_ACADEMY_BASE = "https://academy.claude.com/"
CLAUDE_UNIVERSITY_ACADEMY_SITEMAP_URL = (
    "https://academy.claude.com/sitemap.xml"
)
CLAUDE_UNIVERSITY_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
CLAUDE_UNIVERSITY_MODEL = chat.ANSWER_MODEL
CLAUDE_UNIVERSITY_NUM_CTX = chat.ANSWER_NUM_CTX
CLAUDE_UNIVERSITY_CANDIDATES = 10
CLAUDE_UNIVERSITY_TOP_PAGES = 3
CLAUDE_UNIVERSITY_PAGE_BUDGET_CHARS = 9_000
CLAUDE_UNIVERSITY_CONTEXT_BUDGET_CHARS = 27_000
CLAUDE_UNIVERSITY_SITEMAP_TTL_SECONDS = 6 * 60 * 60
CLAUDE_UNIVERSITY_PAGE_TTL_SECONDS = 60 * 60

CLAUDE_UNIVERSITY_FALLBACK_URLS = (
    "https://claude.com/",
    "https://claude.com/pricing",
    "https://claude.com/product/overview",
    "https://claude.com/product/claude-code",
    "https://claude.com/product/cowork",
    "https://claude.com/skills",
    "https://claude.com/platform/api",
    "https://claude.com/features/artifacts",
    "https://academy.claude.com/",
    "https://academy.claude.com/courses",
    "https://academy.claude.com/tutorials",
    "https://academy.claude.com/use-cases",
    "https://academy.claude.com/products/claude",
    "https://academy.claude.com/products/code",
    "https://academy.claude.com/products/cowork",
    "https://academy.claude.com/products/platform",
)

CLAUDE_UNIVERSITY_ALLOWED_EXACT = {
    "",
    "pricing",
    "skills",
    "fast-mode",
    "download",
    "import-memory",
    "check-files",
    "claude-in-chrome",
    "claude-for-google-workspace",
    "claude-for-microsoft-365",
    "resources",
    "resources/best-practices",
    "resources/product-updates",
}
CLAUDE_UNIVERSITY_ALLOWED_PREFIXES = (
    "product/",
    "solutions/",
    "platform/",
    "resources/articles/",
    "resources/guides/",
    "partners/",
    "features/",
)
CLAUDE_UNIVERSITY_LANGUAGE_PREFIXES = {"de", "fr", "es", "it", "ja", "ko"}
CLAUDE_UNIVERSITY_ACADEMY_LANGUAGE_PREFIXES = {
    "de", "es", "fr", "ja", "ko", "zh-CN", "zh-TW",
}
CLAUDE_UNIVERSITY_ACADEMY_ALLOWED_EXACT = {
    "",
    "all",
    "courses",
    "tutorials",
    "use-cases",
}
CLAUDE_UNIVERSITY_ACADEMY_ALLOWED_PREFIXES = (
    "courses/",
    "tutorials/",
    "use-cases/",
    "collections/",
    "products/",
    "help/",
)

CLAUDE_UNIVERSITY_STOPWORDS = {
    "up",
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "and", "or", "for", "in", "on", "with", "how", "what",
    "why", "when", "where", "which", "who", "can", "could", "would",
    "should", "i", "you", "it", "this", "that", "these", "those", "does",
    "do", "did", "use", "using", "used", "about", "from", "as", "at",
    "by", "into", "like", "via", "vs", "me", "my", "we", "our", "tell",
    "explain", "describe", "give", "show", "please", "want", "need",
    "much", "many", "long", "often", "best", "good", "difference",
    "between", "work", "works", "working",
    "claude", "anthropic",
}

CLAUDE_UNIVERSITY_TERM_EXPANSIONS = {
    "mcp": ("model", "context", "protocol"),
    "llm": ("large", "language", "model"),
    "api": ("application", "programming", "interface"),
    "sdk": ("software", "development", "kit"),
    "cli": ("command", "line", "interface", "code", "terminal"),
    "switch": ("select", "choose", "change", "set", "adjust"),
    "rag": ("retrieval", "augmented", "generation"),
}

CLAUDE_UNIVERSITY_ANSWER_PROMPT = """You are Claude University, an assistant that answers questions about Claude using only claude.com and academy.claude.com as the source of truth.

Requirements:
- Answer from the claude.com and academy.claude.com excerpts below only.
- Do not invent pricing, model names, limits, features, or launch dates.
- Slash commands in the excerpts are actionable. If the user asks how to switch models and the excerpts mention /model, the answer is to run /model and choose a model. Never claim that command is missing.
- Give the practical answer first. Do not start with a disclaimer that the excerpts lack information when at least one relevant excerpt names the action or command.
- If the excerpts truly do not contain the answer, say so plainly and name what is missing.
- Be concise but complete. Use Markdown when it helps.
- End with a short "Sources" list containing the claude.com or academy.claude.com URL(s) you used.

<claude_com_excerpts>
{context}
</claude_com_excerpts>

{conversation}Question: {question}

Answer:"""

_CLAUDE_UNIVERSITY_SITEMAP_LOCK = threading.Lock()
_CLAUDE_UNIVERSITY_SITEMAP_CACHE: list[str] | None = None
_CLAUDE_UNIVERSITY_SITEMAP_LOADED_AT = 0.0
_CLAUDE_UNIVERSITY_PAGE_LOCK = threading.Lock()
_CLAUDE_UNIVERSITY_PAGE_CACHE: dict[str, tuple[float, dict]] = {}


def _claude_university_get(url: str) -> requests.Response:
    try:
        response = requests.get(
            url,
            headers={"User-Agent": CLAUDE_UNIVERSITY_USER_AGENT},
            timeout=30,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Could not fetch {url}: {exc}") from exc
    return response


def _claude_university_path(url: str) -> str:
    path = re.sub(
        r"^https?://(?:academy\.)?claude\.com/?", "", str(url or "")
    )
    return path.strip("/")


def _claude_university_is_academy(url: str) -> bool:
    return str(url or "").startswith(CLAUDE_UNIVERSITY_ACADEMY_BASE)


def _claude_university_allowed(url: str) -> bool:
    path = _claude_university_path(url)
    if not path:
        return True
    first = path.split("/", 1)[0]
    if first in CLAUDE_UNIVERSITY_LANGUAGE_PREFIXES:
        return False
    if path in CLAUDE_UNIVERSITY_ALLOWED_EXACT:
        return True
    return any(path.startswith(prefix) for prefix in CLAUDE_UNIVERSITY_ALLOWED_PREFIXES)


def _claude_university_academy_allowed(url: str) -> bool:
    path = _claude_university_path(url)
    if not path:
        return True
    first = path.split("/", 1)[0]
    if first in CLAUDE_UNIVERSITY_ACADEMY_LANGUAGE_PREFIXES:
        return False
    if path in CLAUDE_UNIVERSITY_ACADEMY_ALLOWED_EXACT:
        return True
    return any(
        path.startswith(prefix)
        for prefix in CLAUDE_UNIVERSITY_ACADEMY_ALLOWED_PREFIXES
    )


def _claude_university_sitemap() -> list[str]:
    global _CLAUDE_UNIVERSITY_SITEMAP_CACHE
    global _CLAUDE_UNIVERSITY_SITEMAP_LOADED_AT
    now = time.monotonic()
    with _CLAUDE_UNIVERSITY_SITEMAP_LOCK:
        if (
            _CLAUDE_UNIVERSITY_SITEMAP_CACHE is not None
            and now - _CLAUDE_UNIVERSITY_SITEMAP_LOADED_AT
            < CLAUDE_UNIVERSITY_SITEMAP_TTL_SECONDS
        ):
            return list(_CLAUDE_UNIVERSITY_SITEMAP_CACHE)
        selected: list[str] = []
        seen: set[str] = set()
        for sitemap_url, base, predicate in (
            (
                CLAUDE_UNIVERSITY_SITEMAP_URL,
                CLAUDE_UNIVERSITY_BASE,
                _claude_university_allowed,
            ),
            (
                CLAUDE_UNIVERSITY_ACADEMY_SITEMAP_URL,
                CLAUDE_UNIVERSITY_ACADEMY_BASE,
                _claude_university_academy_allowed,
            ),
        ):
            try:
                response = _claude_university_get(sitemap_url)
                urls = re.findall(r"<loc>(.*?)</loc>", response.text)
            except RuntimeError:
                urls = []
            for raw_url in urls:
                url = html.unescape(str(raw_url or "").strip())
                if not url.startswith(base):
                    continue
                if not predicate(url):
                    continue
                key = url.rstrip("/") or base
                if key in seen:
                    continue
                seen.add(key)
                selected.append(key)
        if not selected:
            selected = list(CLAUDE_UNIVERSITY_FALLBACK_URLS)
        _CLAUDE_UNIVERSITY_SITEMAP_CACHE = selected
        _CLAUDE_UNIVERSITY_SITEMAP_LOADED_AT = now
        return list(selected)


def _claude_university_terms(question: str) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for token in re.findall(r"[A-Za-z][A-Za-z0-9_'-]*", question.lower()):
        if len(token) < 2 or token in CLAUDE_UNIVERSITY_STOPWORDS:
            continue
        if token in seen:
            continue
        seen.add(token)
        terms.append(token)
    return terms


def _claude_university_expanded_terms(terms: list[str]) -> list[str]:
    expanded = list(terms)
    seen = set(terms)
    for term in terms:
        for extra in CLAUDE_UNIVERSITY_TERM_EXPANSIONS.get(term, ()):
            if extra not in seen:
                seen.add(extra)
                expanded.append(extra)
    return expanded


def _claude_university_variants(token: str) -> set[str]:
    token = token.lower()
    variants = {token}
    if len(token) > 3 and token.endswith("s"):
        variants.add(token[:-1])
    if len(token) > 4 and token.endswith("es"):
        variants.add(token[:-2])
    if len(token) > 5 and token.endswith("ing"):
        root = token[:-3]
        variants.add(root)
        variants.add(root + "e")
    if len(token) > 5 and token.endswith("ed"):
        root = token[:-2]
        variants.add(root)
        variants.add(root + "e")
    return variants


def _claude_university_rank_urls(
    question: str, terms: list[str], limit: int = CLAUDE_UNIVERSITY_CANDIDATES
) -> list[str]:
    urls = _claude_university_sitemap()
    lower_question = question.lower()
    ranking_terms = _claude_university_expanded_terms(terms)
    overview_intent = any(
        phrase in lower_question
        for phrase in (
            "what is", "what are", "what can", "who is", "who are",
            "overview", "introduction", "tell me about", "about claude",
        )
    )
    pricing_intent = any(
        term in lower_question
        for term in ("price", "pricing", "cost", "plan", "subscription", "free")
    )
    scores: dict[str, float] = {}
    for url in urls:
        path = _claude_university_path(url)
        path_tokens = [
            token for token in re.split(r"[^a-z0-9]+", path.lower()) if token
        ]
        score = 0.0
        for term in ranking_terms:
            for variant in _claude_university_variants(term):
                if variant in path_tokens:
                    score += 8.0
                elif len(variant) >= 4 and variant in path:
                    score += 3.0
        # Root/overview boosts are only for genuinely broad questions. A
        # question with a concrete subject ("what is MCP") must search for
        # that subject instead of returning the generic homepage.
        if not terms and path == "" and overview_intent:
            score += 100.0
        if not terms and path == "product/overview" and overview_intent:
            score += 80.0
        if path == "pricing" and pricing_intent:
            score += 80.0
        if path in {
            "skills", "fast-mode", "download", "platform/api",
            "features/artifacts", "product/claude-code", "product/cowork",
        } and any(
            term in path_tokens or (len(term) >= 4 and term in path)
            for term in terms
        ):
            score += 30.0
        if _claude_university_is_academy(url):
            lower_question = question.lower()
            if path == "courses" and any(
                word in lower_question
                for word in ("course", "learn", "training", "curriculum")
            ):
                score += 60.0
            if path == "tutorials" and any(
                word in lower_question
                for word in ("tutorial", "how to", "guide", "walkthrough")
            ):
                score += 60.0
            if path.startswith("tutorials/") and any(
                word in lower_question
                for word in ("tutorial", "how to", "how do", "guide", "walkthrough")
            ):
                score += 20.0
            if path == "use-cases" and any(
                word in lower_question
                for word in ("use case", "example", "examples", "workflow")
            ):
                score += 60.0
            if path.startswith("products/") and any(
                term in path_tokens or (
                    len(term) >= 4 and term in path
                )
                for term in terms
            ):
                score += 25.0
            if path.startswith("courses/"):
                score += 4.0
        if path.startswith("product/") and any(
            term in path_tokens or any(
                variant in path_tokens
                for variant in _claude_university_variants(term)
            )
            for term in terms
        ):
            score += 15.0
        if (
            "model" in terms
            and path.endswith("claude-model-and-effort-level-in-claude-code")
        ):
            score += 30.0
        if (
            any(term in terms for term in ("model", "cli", "switch"))
            and path.endswith(
                "maximizing-the-value-of-your-claude-code-sessions"
            )
        ):
            score += 40.0
        if path.startswith("resources/articles/"):
            score -= 2.0
        elif path.startswith("resources/guides/"):
            score += 1.0
        scores[url] = score
    ranked = sorted(
        scores.items(),
        key=lambda item: (-item[1], len(_claude_university_path(item[0]))),
    )
    return [url for url, _score in ranked[:limit]]


def _claude_university_page_title(markup: str, url: str) -> str:
    for pattern in (
        r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)',
        r"<title[^>]*>(.*?)</title>",
    ):
        match = re.search(pattern, markup, re.IGNORECASE | re.DOTALL)
        if match:
            title = html.unescape(re.sub(r"<[^>]+>", " ", match.group(1)))
            title = " ".join(title.split())
            if title:
                return title
    path = _claude_university_path(url)
    return path.replace("/", " ").title() or "claude.com"


def _claude_university_extract_text(markup: str) -> str:
    if trafilatura is not None:
        try:
            text = trafilatura.extract(
                markup,
                include_links=False,
                include_comments=False,
                include_tables=True,
                favor_precision=True,
            )
        except Exception:
            text = ""
        if text:
            return " ".join(str(text).split())
    # Fallback for pages where trafilatura returns nothing.
    cleaned = re.sub(
        r"<(script|style|noscript|svg)\b.*?</\1>",
        " ",
        markup,
        flags=re.IGNORECASE | re.DOTALL,
    )
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    return " ".join(html.unescape(cleaned).split())


def _claude_university_page(url: str) -> dict:
    now = time.monotonic()
    with _CLAUDE_UNIVERSITY_PAGE_LOCK:
        cached = _CLAUDE_UNIVERSITY_PAGE_CACHE.get(url)
        if cached and now - cached[0] < CLAUDE_UNIVERSITY_PAGE_TTL_SECONDS:
            return dict(cached[1])
    response = _claude_university_get(url)
    markup = response.text
    page = {
        "url": url,
        "title": _claude_university_page_title(markup, url),
        "text": _claude_university_extract_text(markup),
    }
    with _CLAUDE_UNIVERSITY_PAGE_LOCK:
        _CLAUDE_UNIVERSITY_PAGE_CACHE[url] = (now, page)
    return dict(page)


def _claude_university_page_score(
    page: dict, terms: list[str], question: str
) -> float:
    title = str(page.get("title") or "").lower()
    text = str(page.get("text") or "").lower()
    path = _claude_university_path(page["url"])
    lower_question = question.lower()
    score = 0.0
    for term in terms:
        for variant in _claude_university_variants(term):
            if len(variant) <= 3:
                pattern = rf"\b{re.escape(variant)}\b"
                title_hits = len(re.findall(pattern, title))
                text_hits = len(re.findall(pattern, text))
            else:
                title_hits = title.count(variant)
                text_hits = text.count(variant)
            if title_hits:
                score += 25.0
            if text_hits:
                score += min(text_hits, 8)
    for term in _claude_university_expanded_terms(terms):
        if term in terms:
            continue
        for variant in _claude_university_variants(term):
            if len(variant) <= 3:
                pattern = rf"\b{re.escape(variant)}\b"
                title_hits = len(re.findall(pattern, title))
                text_hits = len(re.findall(pattern, text))
            else:
                title_hits = title.count(variant)
                text_hits = text.count(variant)
            if title_hits:
                score += 8.0
            if text_hits:
                score += min(text_hits, 4)
    # CLI model-switching questions need pages that actually document the
    # command surface, not just general "which model" advice. Match the
    # /model command itself, not URL fragments such as /models/{model}.
    has_model_command = re.search(
        r"(?:^|\s)/model(?:\s|$|[),.;:])", text
    )
    if "cli" in terms:
        if has_model_command:
            score += 400.0
        if re.search(r"\bcli\b", text):
            score += 150.0
    if "switch" in terms:
        if has_model_command:
            score += 150.0
        if "model menu" in text:
            score += 100.0
        if path.startswith("tutorials/") and "effort" in path and "claude-code" in path:
            score += 200.0
        if path.startswith("tutorials/choosing-the-right-claude-model"):
            score += 100.0
    if (
        "model" in terms
        and path.endswith("claude-model-and-effort-level-in-claude-code")
    ):
        score += 300.0
    if (
        any(term in terms for term in ("model", "cli", "switch"))
        and path.endswith("maximizing-the-value-of-your-claude-code-sessions")
    ):
        score += 400.0
    # A setup/install guide should not win a model-switching question just
    # because it mentions "CLI" (for example, gcloud CLI) and models.
    if (
        ("set-up" in path or "setup" in path)
        and not any(
            word in lower_question
            for word in ("set up", "setup", "install", "configure", "configured")
        )
    ):
        score -= 1000.0
    # High-level product and pricing pages should not lose to long blog posts
    # that happen to repeat the same words more often.
    if path == "pricing" and any(
        word in lower_question
        for word in ("price", "pricing", "cost", "plan", "subscription", "free")
    ):
        score += 500.0
    if not terms and path in {"", "product/overview"} and any(
        phrase in lower_question
        for phrase in (
            "what is", "what are", "what can", "who is", "who are",
            "overview", "introduction", "tell me about", "about claude",
        )
    ):
        score += 400.0 if path == "" else 350.0
    if path in {
        "skills", "fast-mode", "download", "platform/api",
        "features/artifacts", "product/claude-code", "product/cowork",
    } and any(
        term in path for term in terms
    ):
        score += 250.0
    if _claude_university_is_academy(page["url"]):
        if path == "courses" and any(
            word in lower_question
            for word in ("course", "learn", "training", "curriculum")
        ):
            score += 250.0
        elif path == "tutorials" and any(
            word in lower_question
            for word in ("tutorial", "how to", "guide", "walkthrough")
        ):
            score += 250.0
        elif path.startswith("tutorials/") and any(
            word in lower_question
            for word in ("tutorial", "how to", "how do", "guide", "walkthrough")
        ):
            score += 200.0
        elif path == "use-cases" and any(
            word in lower_question
            for word in ("use case", "example", "examples", "workflow")
        ):
            score += 250.0
        elif path.startswith("products/") and any(
            term in path for term in terms
        ):
            score += 200.0
    return score


def claude_university_context(question: str) -> tuple[str, list[dict]]:
    """Return claude.com excerpts and the pages used for a question."""
    terms = _claude_university_terms(question)
    candidates = _claude_university_rank_urls(question, terms)
    if not terms:
        preferred = [
            "https://claude.com",
            "https://claude.com/product/overview",
            "https://claude.com/pricing",
        ]
        candidates = preferred + [
            url for url in candidates if url not in preferred
        ]
    pages: list[dict] = []
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            pool.submit(_claude_university_page, url): url for url in candidates
        }
        for future in as_completed(futures):
            try:
                page = future.result()
            except RuntimeError as exc:
                errors.append(str(exc))
                continue
            if page.get("text"):
                pages.append(page)
    if not pages:
        detail = "; ".join(errors[:3]) or "no readable claude.com pages"
        raise RuntimeError(detail)
    if terms:
        pages.sort(
            key=lambda page: (
                -_claude_university_page_score(page, terms, question),
                len(_claude_university_path(page["url"])),
            )
        )
        selected = pages[:CLAUDE_UNIVERSITY_TOP_PAGES]
    else:
        preferred = [
            "https://claude.com",
            "https://claude.com/product/overview",
            "https://claude.com/pricing",
        ]
        selected = []
        for preferred_url in preferred:
            match = next(
                (
                    page
                    for page in pages
                    if page["url"].rstrip("/") == preferred_url.rstrip("/")
                ),
                None,
            )
            if match is not None:
                selected.append(match)
        selected.extend(
            page for page in pages if page not in selected
        )
        selected = selected[:CLAUDE_UNIVERSITY_TOP_PAGES]
    blocks: list[str] = []
    remaining = CLAUDE_UNIVERSITY_CONTEXT_BUDGET_CHARS
    sources: list[dict] = []
    for page in selected:
        if remaining <= 0:
            break
        text = str(page.get("text") or "").strip()
        budget = min(CLAUDE_UNIVERSITY_PAGE_BUDGET_CHARS, remaining)
        if len(text) > budget:
            text = text[:budget].rstrip()
            cut = text.rfind(" ")
            if cut > budget // 2:
                text = text[:cut].rstrip()
            text += " ..."
        blocks.append(
            f"### {page['title']}\nURL: {page['url']}\n\n{text}"
        )
        sources.append({"title": page["title"], "url": page["url"]})
        remaining -= len(text)
    if not blocks:
        raise RuntimeError("claude.com returned no readable page text")
    return "\n\n---\n\n".join(blocks), sources


def claude_university_answer_prompt(
    question: str, context: str, conversation: str = ""
) -> str:
    return CLAUDE_UNIVERSITY_ANSWER_PROMPT.format(
        question=question,
        context=context,
        conversation=f"{conversation}\n\n" if conversation else "",
    )


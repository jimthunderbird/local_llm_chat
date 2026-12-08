"""Find a tutorial for a user-supplied target.

``/tutorial_finder_agent`` opens a modal that asks what tutorial the user is
looking for. Once the target is confirmed, the agent loops up to 20 times:

1. ask ``ornith-1.5:35b`` for Google News keywords,
2. search Google News through ``news_fetch.php``'s dynamic googlenews source,
3. ask the model which result is most likely the wanted tutorial,
4. load the article body and ask the model whether it is a good match.

The loop stops at the first article the model accepts. Every step is reported
through ``on_event`` so the modal can show the agent's progress.
"""

from __future__ import annotations

from .core import *
from .news import fetch_news_article

TUTORIAL_FINDER_MODEL = os.environ.get(
    "OLLAMA_TUTORIAL_FINDER_MODEL", "ornith-1.5:35b"
)
TUTORIAL_FINDER_MAX_ITERATIONS = 20
TUTORIAL_FINDER_NEWS_RESULTS = 12
TUTORIAL_FINDER_ARTICLE_CHARS = 6000
TUTORIAL_FINDER_LLM_TIMEOUT = 240
TUTORIAL_FINDER_ARTICLE_TIMEOUT = 120


def _emit(on_event, event: str, payload) -> None:
    if on_event is None:
        return
    # SSE progress lines use the same {"text": ...} shape as every other
    # streamed log in the app, so the browser handler can read data.text.
    if event == "log" and isinstance(payload, str):
        payload = {"text": payload}
    on_event(event, payload)


def _clean_target(value: str) -> str:
    target = " ".join(str(value or "").split())
    if not target:
        raise ValueError("Tell me what tutorial you are looking for")
    if len(target) > 400:
        raise ValueError("The tutorial description is too long")
    return target


def _llm_generate(
    prompt: str,
    *,
    num_predict: int = 320,
    temperature: float = 0.2,
    timeout: int = TUTORIAL_FINDER_LLM_TIMEOUT,
) -> str:
    """Run one non-streaming generation with the tutorial-finder model."""
    request = {
        "model": TUTORIAL_FINDER_MODEL,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "keep_alive": chat.OLLAMA_KEEP_ALIVE,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
        },
    }
    try:
        with requests.post(
            f"{chat.OLLAMA_HOST}/api/generate",
            json=request,
            timeout=(10, timeout),
        ) as response:
            response.raise_for_status()
            payload = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {chat.OLLAMA_HOST}. "
            f"Is it running? ({exc})"
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError("Ollama returned an unexpected response")
    if payload.get("error"):
        raise RuntimeError(f"Ollama error: {payload['error']}")
    return str(payload.get("response") or "").strip()


def _search_google_news(query: str, limit: int = TUTORIAL_FINDER_NEWS_RESULTS) -> list[dict]:
    """Return Google News stories for one query using news_fetch.php."""
    script = SCRIPT_DIR / "news_fetch.php"
    argv = [
        "php",
        str(script),
        "--json",
        "--lazy",
        "--source",
        "googlenews",
        "--search",
        query,
    ]
    try:
        completed = subprocess.run(
            argv,
            cwd=SCRIPT_DIR,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Google News search failed: {exc}") from exc

    items: list[dict] = []
    seen_links: set[str] = set()
    for line in (completed.stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or payload.get("type") != "item":
            continue
        link = str(payload.get("link") or "").strip()
        title = " ".join(str(payload.get("title") or "").split())
        if not link or not title:
            continue
        if link.casefold() in seen_links:
            continue
        seen_links.add(link.casefold())
        items.append(payload)
        if len(items) >= max(1, limit):
            break

    if completed.returncode != 0 and not items:
        detail = (completed.stderr or completed.stdout or "").strip()
        detail = detail.splitlines()[-1] if detail else "news fetch failed"
        raise RuntimeError(f"Google News search failed: {detail}")
    return items


def _generate_keywords(
    target: str,
    attempt: int,
    previous_queries: list[str],
) -> str:
    """Ask the model for one fresh Google News query."""
    previous = "\n".join(f"- {query}" for query in previous_queries[-8:])
    prompt = (
        "You plan Google News searches that find written tutorials.\n"
        f"The user wants this tutorial: {target}\n"
        f"This is attempt {attempt} of {TUTORIAL_FINDER_MAX_ITERATIONS}.\n"
        + (f"Already-tried searches (do not repeat them):\n{previous}\n" if previous else "")
        + "Write one short Google News search query (3 to 8 words) that is "
        "likely to surface a tutorial, guide, walkthrough, how-to, or "
        "step-by-step article for the target. Prefer words such as tutorial, "
        "guide, how to, getting started, or step by step when they fit.\n"
        "Return only the query text on one line. No quotes, labels, or "
        "explanation."
    )
    raw = _llm_generate(prompt, num_predict=60, temperature=0.5)
    query = " ".join(raw.splitlines()[0].split()) if raw else ""
    query = query.strip().strip("\"'`").strip()
    query = re.sub(r"^query\s*[:=-]\s*", "", query, flags=re.IGNORECASE)
    query = query.strip().strip("\"'`").strip()
    if not query or len(query) > 160:
        return target
    return query


def _extract_index(raw: str, count: int) -> int:
    """Parse the model's chosen result index (1-based) from its reply."""
    match = re.search(r"\b(\d{1,3})\b", str(raw or ""))
    if not match:
        return 1
    index = int(match.group(1))
    if index < 1 or index > count:
        return 1
    return index


def _choose_item(target: str, items: list[dict]) -> dict:
    """Ask the model which search result is most likely the target tutorial."""
    lines = []
    for index, item in enumerate(items, 1):
        title = " ".join(str(item.get("title") or "").split())
        source = " ".join(str(item.get("source") or "").split())
        link = str(item.get("link") or "").strip()
        suffix = f" ({source})" if source else ""
        lines.append(f"{index}. {title}{suffix}\n   {link}")
    prompt = (
        "You are choosing the single Google News result most likely to be a "
        f"written tutorial for this target: {target}\n\n"
        "Results:\n"
        + "\n".join(lines)
        + "\n\nReturn only the number of the best result. Prefer articles "
        "that explicitly teach, explain, or walk through the target. If no "
        "result is ideal, still return the closest number. Return only one "
        "number and nothing else."
    )
    raw = _llm_generate(prompt, num_predict=20, temperature=0.1)
    return items[_extract_index(raw, len(items)) - 1]


def _article_matches(target: str, article: dict) -> tuple[bool, str]:
    """Ask the model whether the loaded article is a good tutorial match."""
    paragraphs = [
        " ".join(str(paragraph).split())
        for paragraph in (article.get("paragraphs") or [])
        if str(paragraph).strip()
    ]
    text = "\n\n".join(paragraphs)
    if not text:
        return False, "The article had no readable text."
    excerpt = text[:TUTORIAL_FINDER_ARTICLE_CHARS]
    title = " ".join(str(article.get("title") or "").split())
    prompt = (
        "You are checking whether an article is a good tutorial for a user.\n"
        f"Target tutorial: {target}\n"
        f"Article title: {title or '(untitled)'}\n"
        f"Article content:\n{excerpt}\n\n"
        "Is this article a good match for the target tutorial? A good match "
        "actually teaches or walks through the target with explanations, "
        "steps, or examples. A passing mention, news story, product page, or "
        "unrelated article is not a good match.\n"
        "Answer YES or NO on the first line, then give one short sentence of "
        "reason on the next line."
    )
    raw = _llm_generate(prompt, num_predict=120, temperature=0.1)
    first_line = raw.splitlines()[0].strip().upper() if raw else ""
    matched = first_line.startswith("YES")
    reason = " ".join(raw.splitlines()[1:]).strip() or first_line or "No reason"
    return matched, reason


def find_tutorial(target: str, on_event=None) -> dict:
    """Run the search loop and return the accepted article.

    ``on_event(event, payload)`` receives ``log`` events with progress text
    and one ``result`` event containing the accepted article. ``RuntimeError``
    is raised when no article matched after the full loop.
    """
    target = _clean_target(target)
    previous_queries: list[str] = []
    seen_urls: set[str] = set()

    _emit(
        on_event,
        "meta",
        {
            "target": target,
            "model": TUTORIAL_FINDER_MODEL,
            "max_iterations": TUTORIAL_FINDER_MAX_ITERATIONS,
        },
    )

    for attempt in range(1, TUTORIAL_FINDER_MAX_ITERATIONS + 1):
        _emit(
            on_event,
            "log",
            f"attempt {attempt}/{TUTORIAL_FINDER_MAX_ITERATIONS}: "
            "asking the agent for search keywords",
        )
        try:
            query = _generate_keywords(target, attempt, previous_queries)
        except RuntimeError as exc:
            _emit(on_event, "log", f"keyword step failed: {exc}")
            continue
        previous_queries.append(query)

        _emit(on_event, "log", f"keywords: {query}")
        _emit(on_event, "log", f"searching /googlenews for {query!r}")
        try:
            items = [
                item
                for item in _search_google_news(query)
                if str(item.get("link") or "").strip().casefold()
                not in seen_urls
            ]
        except RuntimeError as exc:
            _emit(on_event, "log", f"search failed: {exc}")
            continue
        if not items:
            _emit(on_event, "log", "no new Google News results for that query")
            continue
        _emit(
            on_event,
            "log",
            f"Google News returned {len(items)} new result(s):",
        )
        for index, item in enumerate(items, 1):
            item_title = " ".join(str(item.get("title") or "").split())
            item_link = str(item.get("link") or "").strip()
            _emit(
                on_event,
                "log",
                f"  {index}. {item_title or '(untitled)'} — {item_link}",
            )

        _emit(on_event, "log", "asking the agent to pick the most relevant result")
        try:
            chosen = _choose_item(target, items)
        except RuntimeError as exc:
            _emit(on_event, "log", f"result selection failed: {exc}")
            continue
        url = str(chosen.get("link") or "").strip()
        title = " ".join(str(chosen.get("title") or "").split())
        if not url or url.casefold() in seen_urls:
            continue
        seen_urls.add(url.casefold())
        _emit(on_event, "log", f"picked: {title or url}")
        _emit(on_event, "log", f"picked url: {url}")

        _emit(on_event, "log", f"loading the article: {url}")
        try:
            article = fetch_news_article(
                url,
                title=title,
                timeout=TUTORIAL_FINDER_ARTICLE_TIMEOUT,
            )
        except Exception as exc:
            _emit(on_event, "log", f"could not load the article: {exc}")
            continue
        paragraphs = [
            " ".join(str(paragraph).split())
            for paragraph in (article.get("paragraphs") or [])
            if str(paragraph).strip()
        ]
        if not paragraphs:
            _emit(on_event, "log", "the article had no readable text")
            continue
        article = {
            "url": str(article.get("link") or url).strip(),
            "title": " ".join(
                str(article.get("title") or title or url).split()
            ),
            "paragraphs": paragraphs,
            "attempt": attempt,
            "query": query,
        }
        _emit(
            on_event,
            "log",
            f"loaded {len(paragraphs)} paragraph(s) from {article['url']}",
        )

        _emit(
            on_event,
            "log",
            "asking the agent whether the article matches the target",
        )
        try:
            matched, reason = _article_matches(target, article)
        except RuntimeError as exc:
            _emit(on_event, "log", f"match check failed: {exc}")
            continue
        _emit(on_event, "log", f"verdict: {'match' if matched else 'no match'} — {reason}")
        if matched:
            article["reason"] = reason
            _emit(on_event, "result", article)
            return article

    raise RuntimeError(
        "No matching tutorial was found after "
        f"{TUTORIAL_FINDER_MAX_ITERATIONS} Google News searches and article "
        "checks. Try a more specific target description."
    )

"""Minimum open search: free news, knowledge, and nearby-place evidence.

This module implements the retrieval half of ``/minimum_open_search``.  It is
deliberately free and keyless:

* Google News RSS through ``news_fetch.php`` for fresh headlines;
* the existing article extractor for up to three news bodies;
* Wikipedia and Wikidata for definitions and canonical facts;
* OpenStreetMap Nominatim + Overpass for nearby places.

The handler streams the final answer with the repository's normal answer model.
Keeping retrieval here makes the command easy to test without opening a browser
or invoking Ollama.
"""

from __future__ import annotations

from urllib.parse import urljoin

from .core import *
from .map import (
    MAP_USER_AGENT,
    OVERPASS_API_URLS,
    _haversine_meters,
    _map_distance,
    _map_plain_text,
    fetch_osm_restaurant,
    fetch_yelp_restaurant,
    geocode_location,
    geocode_locations,
    search_wikipedia_nearby,
    yelp_api_key,
)
from .news import fetch_news_article


MINIMUM_OPEN_SEARCH_ANSWER_MODEL = chat.EXA_ANSWER_MODEL

MINIMUM_OPEN_SEARCH_USER_AGENT = (
    "local-llm-chat-minimum-open-search/1.0 "
    "(+https://github.com/jimthunderbird/local_llm_chat)"
)

MINIMUM_OPEN_SEARCH_NEWS_FEED_LIMIT = 8
MINIMUM_OPEN_SEARCH_NEWS_MAX_URLS = 3
MINIMUM_OPEN_SEARCH_MAX_ARTICLE_CHARS = 3_500
MINIMUM_OPEN_SEARCH_MAX_EVIDENCE_CHARS = 18_000
MINIMUM_OPEN_SEARCH_PLACE_RADIUS_METERS = 1_600
MINIMUM_OPEN_SEARCH_PLACE_LIMIT = 8
LOCATION_PAGE_PATH_HINTS = (
    "locations",
    "location",
    "branches",
    "branch",
    "campuses",
    "campus",
    "offices",
    "office",
    "visit",
    "find-us",
)
LOCATION_PROGRAM_PATH_HINTS = (
    "program",
    "afterschool",
    "after-school",
    "after",
    "youth",
    "early",
    "care",
    "camp",
    "academy",
    "class",
    "enrichment",
    "childcare",
)
LOCATION_PAGE_FALLBACK_PATHS = (
    "/locations",
    "/location",
    "/our-locations",
    "/branches",
    "/campuses",
    "/offices",
    "/visit",
    "/contact",
    "/contact-us",
)
LOCATION_PAGE_MAX_PAGES = 12
LOCATION_PAGE_MAX_ADDRESSES = 12

LOCATION_ADDRESS_RE = re.compile(
    r"\b\d{1,6}(?:-\d{1,6}[A-Za-z]*)?\s+"
    r"(?:(?:[A-Za-z][A-Za-z0-9.'-]*|\d{1,3}(?:st|nd|rd|th))\s+){0,5}"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Way|Lane|Ln|"
    r"Court|Ct|Place|Pl|Terrace|Ter|Parkway|Pkwy|Highway|Hwy)\b"
    r"(?:,?\s+[A-Za-z .'-]+){0,3},?\s*(?:CA|California)\s+\d{5}(?:-\d{4})?",
    re.IGNORECASE,
)

WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_REST_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/"
WIKIDATA_API_URL = "https://www.wikidata.org/w/api.php"
WIKIDATA_ENTITY_URL = "https://www.wikidata.org/wiki/"

NEWS_HINTS = (
    "latest",
    "today",
    "tonight",
    "yesterday",
    "news",
    "breaking",
    "current",
    "recent",
    "hearing",
    "testimony",
    "testify",
    "announced",
    "announcement",
    "release",
    "released",
    "election",
    "ceasefire",
    "earnings",
    "update",
    "this week",
    "this month",
)

# Event verbs describe something that happened rather than a definition. They
# need a named entity nearby so questions such as "did the Romans build ...?"
# do not become news searches.
NEWS_EVENT_HINTS = (
    "admit",
    "admits",
    "admitted",
    "admission",
    "sold",
    "sell",
    "selling",
    "buy",
    "bought",
    "export",
    "exports",
    "exported",
    "deny",
    "denies",
    "denied",
    "confirm",
    "confirms",
    "confirmed",
    "announce",
    "announces",
    "announced",
    "claim",
    "claims",
    "claimed",
    "say",
    "says",
    "said",
    "report",
    "reports",
    "reported",
    "investigation",
    "investigate",
    "investigated",
    "lawsuit",
    "sue",
    "sued",
    "resign",
    "resigned",
    "appoint",
    "appointed",
    "ban",
    "bans",
    "banned",
    "sanction",
    "sanctions",
    "sanctioned",
    "tariff",
    "tariffs",
)


_NEWS_SUBJECT_STOPWORDS = frozenset(
    """
    a an the of in on at to for from with by and or but if then than
    is are was were be been being do does did done have has had
    can could would should will shall may might must
    what who when where why how which that this these those
    it its he she they them his her their our your my me i you we
    """.split()
)


def _looks_like_news_question(question: str, lowered: str) -> bool:
    """Return True for current-event questions with a named subject."""
    if any(hint in lowered for hint in NEWS_HINTS):
        return True
    if re.search(r"\b(?:mean|meaning|definition|define)\b", lowered):
        return False
    event_match = None
    for hint in NEWS_EVENT_HINTS:
        match = re.search(rf"\b{re.escape(hint)}\b", lowered)
        if match is not None and (
            event_match is None or match.start() < event_match.start()
        ):
            event_match = match
    if event_match is None:
        return False
    # Require a subject before the event verb. This keeps lowercase user input
    # such as "did jensen huang admit ..." working without treating
    # "what does admit mean?" as news.
    prefix = lowered[: event_match.start()]
    tokens = re.findall(r"[a-z0-9']+", prefix)
    return any(
        len(token) > 2 and token not in _NEWS_SUBJECT_STOPWORDS
        for token in tokens
    )

KNOWLEDGE_HINTS = (
    "what is",
    "what are",
    "what was",
    "who is",
    "who was",
    "when was",
    "when did",
    "where is",
    "where was",
    "define",
    "definition",
    "meaning",
    "born",
    "birthday",
    "date of birth",
    "how many",
    "how much",
    "capital of",
    "history of",
    "explain",
    "why does",
    "why is",
    "how does",
    "how do",
)

PLACE_HINTS = (
    "near",
    "around",
    "nearby",
    "next to",
    "close to",
    "inside",
    "where can i",
    "place to work",
    "workspace",
    "coffee shop",
    "cafe",
    "café",
    "library",
    "coworking",
    "restaurant",
    "hotel",
    "find a place",
    "suggestions",
    "recommend",
)

DOCTOR_HINTS = (
    "doctor",
    "doctors",
    "physician",
    "physicians",
    "specialist",
    "specialists",
    "surgeon",
    "surgeons",
    "oncologist",
    "oncologists",
    "cardiologist",
    "cardiologists",
    "dermatologist",
    "dermatologists",
    "neurologist",
    "neurologists",
    "provider",
    "providers",
)

DOCTOR_SEARCH_CUES = (
    "find",
    "show",
    "list",
    "give me",
    "recommend",
    "looking for",
    "need",
    "want",
    "search",
    "where can i find",
)

RESTAURANT_HINTS = (
    "restaurant",
    "restaurants",
    "cafe",
    "café",
    "bistro",
    "diner",
    "eatery",
    "bar",
    "pub",
    "food",
)

RESTAURANT_GENERIC_WORDS = frozenset(
    """
    a an the of and or in on at near around about restaurant restaurants cafe
    cafés bistro diner eatery bar pub food place find show tell me please
    """.split()
)

LEADERSHIP_SCHOOL_WORDS = (
    "school",
    "academy",
    "college",
    "university",
    "institute",
    "kindergarten",
)
LEADERSHIP_CACHE_PATH = SCRIPT_DIR / ".chat" / "leadership_cache.json"
LEADERSHIP_CACHE_LOCK = threading.Lock()

LEADERSHIP_KEYWORDS = (
    "principal",
    "head of school",
    "director",
    "president",
    "chair",
    "chairman",
    "leadership",
    "staff",
    "committee",
    "faculty",
    "administration",
    "校長",
    "校監",
    "校董",
)

OFFICE_QUERY_HINTS = (
    "office",
    "offices",
    "headquarters",
    "headquarter",
    "hq",
)

# Location questions such as "tell me about China Basin, San Francisco" are
# not nearby-place searches and are not encyclopedia definitions either. These
# suffixes and descriptors let the router recognize a concrete place while
# keeping "what is a doctor?" or "what is a black hole?" in the knowledge path.
PLACE_SUFFIXES = (
    "basin",
    "bay",
    "park",
    "tower",
    "building",
    "bridge",
    "island",
    "river",
    "beach",
    "market",
    "station",
    "complex",
    "landing",
    "cove",
    "headland",
    "peninsula",
    "square",
    "street",
    "avenue",
    "road",
    "campus",
    "port",
    "harbor",
    "harbour",
    "museum",
    "university",
    "church",
    "cemetery",
    "airport",
    "lake",
    "mountain",
    "valley",
    "canal",
    "waterfront",
    "dock",
    "pier",
    "marina",
    "zoo",
    "garden",
    "plaza",
    "mall",
    "center",
    "centre",
    "district",
    "neighborhood",
    "neighbourhood",
    "city",
    "town",
    "village",
    "county",
    "state",
    "country",
    "region",
    "capital",
)

# Geographic areas use the location route (Wikipedia + OSM + nearby pages).
# Landmarks with a direct encyclopedia article (bridge, tower, stadium, …)
# stay in the knowledge route so "tell me about Golden Gate Bridge" is a
# knowledge answer rather than a nearby-place answer.
LOCATION_AREA_SUFFIXES = (
    "basin",
    "bay",
    "island",
    "river",
    "beach",
    "cove",
    "headland",
    "peninsula",
    "valley",
    "canal",
    "waterfront",
    "lake",
    "mountain",
    "neighborhood",
    "neighbourhood",
    "district",
    "city",
    "town",
    "village",
    "county",
    "state",
    "country",
    "region",
    "harbor",
    "harbour",
)

LOCATION_POI_WORDS = (
    "school",
    "academy",
    "institute",
    "university",
    "college",
    "kindergarten",
    "preschool",
    "church",
    "temple",
    "mosque",
    "synagogue",
    "restaurant",
    "cafe",
    "café",
    "bistro",
    "diner",
    "library",
    "museum",
    "hospital",
    "clinic",
    "center",
    "centre",
    "station",
    "market",
    "store",
    "shop",
    "hotel",
    "hostel",
    "theater",
    "theatre",
    "gallery",
    "park",
    "bridge",
    "tower",
    "building",
)

LOCATION_POI_CITY_RE = re.compile(
    r"(?i)\b(?:"
    + "|".join(re.escape(word) for word in LOCATION_POI_WORDS)
    + r")\b\s+(?:[A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+)*)"
)

LOCATION_NAMED_SCHOOL_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z.'-]+\s+){1,5}"
    r"(?:School|Academy|College|University|Institute)\b"
)

ORGANIZATION_TYPE_WORDS = frozenset(LOCATION_POI_WORDS) | frozenset(
    """
    park hospital clinic school church cathedral chapel abbey monastery
    temple mosque synagogue library museum university college institute
    academy kindergarten preschool foundation association organization
    office center centre zoo aquarium stadium arena
    """.split()
)

LOCATION_DESCRIPTORS = PLACE_SUFFIXES + (
    "body of water",
    "protected area",
    "historic",
    "landmark",
    "stadium",
    "arena",
    "office complex",
    "residential",
    "commercial",
    "geographic",
    "geographical",
)

LOCATION_STOPWORDS = frozenset(
    """
    a an the of in at on and or to for by from with san francisco city county
    california ca usa us united states near around about more info information
    tell what where is are was were this that these those
    """.split()
)

GENERIC_PLACE_TYPE_SEGMENTS = frozenset(
    (
        "place of worship",
        "place",
        "point",
        "yes",
        "church",
        "mosque",
        "temple",
        "synagogue",
        "religious site",
        "worship",
        "landmark",
        "attraction",
        "tourist attraction",
        "building",
        "bridge",
        "park",
        "restaurant",
        "cafe",
        "bar",
        "hotel",
        "museum",
        "library",
        "station",
        "school",
        "hospital",
        "stadium",
        "arena",
        "center",
        "centre",
        "market",
        "store",
        "shop",
        "office",
        "company",
    )
)

GENERIC_PLACE_TYPE_HEADS = frozenset(LOCATION_POI_WORDS) | frozenset(
    {"place", "worship"}
)
GENERIC_PLACE_TYPE_MODIFIERS = frozenset(
    """
    language elementary middle high primary secondary bilingual
    international charter private public christian catholic jewish islamic
    early learning preschool kindergarten community
    """.split()
)


def _is_generic_place_type_segment(value: str) -> bool:
    """Return True for descriptor-only segments such as "Language School"."""
    words = re.findall(r"[a-z]+", " ".join(str(value or "").casefold().split()))
    if not words:
        return False
    joined = " ".join(words)
    if joined in GENERIC_PLACE_TYPE_SEGMENTS:
        return True
    return (
        any(word in GENERIC_PLACE_TYPE_HEADS for word in words)
        and all(
            word in GENERIC_PLACE_TYPE_HEADS
            or word in GENERIC_PLACE_TYPE_MODIFIERS
            for word in words
        )
    )

RECOMMEND_HINTS = (
    "suggest",
    "suggestion",
    "recommend",
    "best",
    "good place",
    "place to work",
    "laptop",
    "work with my laptop",
)

WORK_HINTS = (
    "laptop",
    "work",
    "workspace",
    "coworking",
    "wifi",
    "wi-fi",
    "outlet",
    "study",
)

WIKIDATA_PROPERTY_HINTS = (
    ("P569", ("birthday", "date of birth", "born")),
    ("P570", ("date of death", "died", "death")),
    ("P625", ("where is", "where was", "located", "location", "coordinates")),
    ("P571", ("founded", "inception")),
    ("P1082", ("population",)),
    ("P2048", ("height",)),
    ("P2218", ("net worth",)),
)

WIKIDATA_PROPERTY_LABELS = {
    "P569": "date of birth",
    "P570": "date of death",
    "P571": "inception",
    "P625": "coordinates",
    "P1082": "population",
    "P2048": "height",
    "P2218": "net worth",
}

MINIMUM_OPEN_SEARCH_PROMPT = """You are a careful research assistant answering only from open public sources.

Use ONLY the evidence below. Do not invent facts that the evidence does not
support. If the evidence is insufficient, say what is missing.

Rules:
- News evidence: summarize the current event from the article bodies. Mention
  the publisher and date when available. If an item is headline-only, do not
  present its headline as a verified detail.
- Knowledge evidence: prefer the Wikipedia summary and the exact Wikidata
  claim for canonical facts such as dates and coordinates. When article-detail
  paragraphs are present, use them for specific dates, measurements,
  construction, and history questions; the lead summary alone may omit the
  detail.
- Version evidence: state the exact latest version and release date from the
  version evidence. Do not substitute an older release cycle. Mention the
  end-of-life date when it is present.
- Place evidence: list the most useful nearby candidates with distance,
  opening hours, and Wi-Fi information when present. OpenStreetMap does not
  contain subjective review data, so do not claim a place is quiet, has many
  outlets, or is "best" unless the evidence says so.
- Restaurant evidence: state the restaurant name, cuisine/introduction, exact
  address, opening hours, phone, website, and optional Yelp rating. If the
  hours or phone are unavailable, say so instead of guessing.
- Location evidence: answer what and where the place is using the Wikipedia
  article/description, the OpenStreetMap geocoded location, and nearby
  Wikipedia pages for context. Do not treat nearby attractions as if they are
  the place itself, and do not reverse or infer exact boundaries/spatial
  relationships unless the evidence states them.
- Wikipedia-context evidence describes the surrounding neighborhood/city. Use
  it only for context, not as facts about the place itself. In particular,
  boundary statements in a context article describe that article's subject
  (for example Mission Bay), not the target place; do not transfer or reverse
  them.
- Contact evidence: use the public listing's phone, email, address, and
  website. If public sources disagree with OpenStreetMap, mention the
  discrepancy instead of silently choosing one.
- Framework/library evidence: when the user asks whether a language has
  frameworks or libraries of a kind (micro, web, CLI, etc.) and the evidence
  lists relevant projects, present those projects as examples even if the
  evidence does not use the user's exact category word. Use the evidence's own
  description and note any uncertainty about the precise category rather than
  saying there is no information.
- Leadership evidence: copy names and titles exactly as found. Include tenure
  dates when present, and say when the names are historical rather than
  current. Do not infer a leader who is not in the evidence.
- Office evidence: distinguish the headquarters city/location from any local
  office. Prefer a specific street address from the public listing, and say
  which source supports it.
- Doctor evidence: copy each doctor's name, credentials, NPI, phone, address,
  and profile URL exactly as written in the evidence. Start each doctor entry
  with the exact name from the evidence. Do not paraphrase, "correct",
  shorten, or invent a name, credential, network status, or availability.
- Cite evidence inline as [1], [2], etc.
- Mention missing evidence only when it prevents answering the question. Do not
  list irrelevant missing source types (for example, do not mention missing
  restaurant details for a church).
- Do NOT write a Sources section. The application appends the source list.

<conversation_context>
{memory}
</conversation_context>

<evidence>
{context}
</evidence>

Question: {question}

Answer:"""


def _progress(callback: Callable[[str], None] | None, text: str) -> None:
    if callback is not None and text:
        callback(text)


def _request_json_any(
    url: str,
    params: dict | None = None,
    *,
    timeout: float = 20.0,
) -> object:
    """GET any JSON value with an identifying User-Agent and one retry."""
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            response = requests.get(
                url,
                params=params,
                headers={
                    **chat.HTTP_HEADERS,
                    "User-Agent": MINIMUM_OPEN_SEARCH_USER_AGENT,
                },
                timeout=(8, timeout),
            )
            if response.status_code in {429, 500, 502, 503, 504}:
                if attempt == 0:
                    time.sleep(1.5)
                    continue
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt == 0:
                time.sleep(1.0)
    raise RuntimeError(f"Open-source request failed: {last_error}")


def _request_json(
    url: str,
    params: dict | None = None,
    *,
    timeout: float = 20.0,
) -> dict:
    """GET a JSON object endpoint with an identifying User-Agent."""
    data = _request_json_any(url, params, timeout=timeout)
    return data if isinstance(data, dict) else {}


LATEST_VERSION_ALIASES = {
    "php": "php",
    "php8": "php",
    "php 8": "php",
    "python": "python",
    "python3": "python",
    "node": "nodejs",
    "node.js": "nodejs",
    "nodejs": "nodejs",
    "go": "go",
    "golang": "go",
    "go language": "go",
    "rust": "rust",
    "rustlang": "rust",
    "java": "oracle-jdk",
    "jdk": "oracle-jdk",
    "openjdk": "openjdk-builds-from-oracle",
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "mysql": "mysql",
    "mariadb": "mariadb",
    "docker": "docker-engine",
    "docker engine": "docker-engine",
    "kubernetes": "kubernetes",
    "k8s": "kubernetes",
    "macos": "macos",
    "mac os": "macos",
    "osx": "macos",
    "windows": "windows",
    "ubuntu": "ubuntu",
    "chrome": "chrome",
    "google chrome": "chrome",
    "firefox": "firefox",
    "android": "android",
    "ios": "ios",
    "nginx": "nginx",
    "apache": "apache-http-server",
    "apache http server": "apache-http-server",
    "sqlite": "sqlite",
    "wordpress": "wordpress",
    "react": "react",
    "next.js": "nextjs",
    "nextjs": "nextjs",
    "ruby": "ruby",
    "rails": "rails",
    "laravel": "laravel",
    "django": "django",
}


@lru_cache(maxsize=1)
def _endoflife_products() -> tuple[str, ...]:
    try:
        data = _request_json_any("https://endoflife.date/api/all.json")
    except Exception:
        return ()
    if not isinstance(data, list):
        return ()
    return tuple(str(item) for item in data if str(item).strip())


def _latest_version_product(question: str) -> str:
    text = " ".join(str(question or "").split())
    patterns = (
        r"(?i)^what\s+is\s+the\s+(?:latest|newest|current|most\s+recent)\s+"
        r"(?:stable\s+|release\s+)?version\s+of\s+(.+)$",
        r"(?i)\b(?:latest|newest|current|most\s+recent)\s+"
        r"(?:stable\s+|release\s+)?version\s+of\s+(.+)$",
        r"(?i)^what\s+is\s+the\s+(?:latest|newest|current|most\s+recent)\s+"
        r"(.+?)\s+version\b",
        r"(?i)\b(?:latest|newest|current|most\s+recent)\s+"
        r"(.+?)\s+version\b",
        r"(?i)^(.+?)\s+(?:latest|newest|current|most\s+recent)\s+version\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        product = match.group(1).strip(" ?.!,")
        product = re.sub(
            r"(?i)\b(?:programming\s+language|language|framework|runtime|"
            r"platform|operating\s+system)\b",
            " ",
            product,
        )
        product = re.sub(r"\s+", " ", product).strip(" ?.!,")
        if product:
            return product
    return ""


def _version_slug(product: str) -> str:
    value = " ".join(str(product or "").casefold().split())
    if not value:
        return ""
    if value in LATEST_VERSION_ALIASES:
        return LATEST_VERSION_ALIASES[value]
    slug = re.sub(r"[^a-z0-9]+", "-", value).strip("-")
    if slug in LATEST_VERSION_ALIASES:
        return LATEST_VERSION_ALIASES[slug]
    products = _endoflife_products()
    if slug in products:
        return slug
    # Try a compact form for names such as "Node JS" / "Next JS".
    compact = slug.replace("-", "")
    for candidate in products:
        if candidate.replace("-", "") == compact:
            return candidate
    return ""


def _normalize_question(question: str) -> str:
    text = " ".join(str(question or "").split())
    text = re.sub(
        r"(?i)^(?:please\s+)?(?:can you\s+|could you\s+)?"
        r"(?:tell me|give me|show me|find me|i want to find|i want to know|"
        r"i would like to know)\s+",
        "",
        text,
    )
    text = re.sub(r"(?i)^(?:in detail|in details)\s+", "", text)
    text = re.sub(
        r"(?i)\b(?:in detail|in details|please|thanks|for me)\b", "", text
    )
    text = re.sub(r"(?<=[A-Za-z])['’]s\b", "", text)
    return re.sub(r"\s+", " ", text).strip(" ?.!,")


def _strip_leading_question_words(text: str) -> str:
    value = re.sub(
        r"(?i)^(?:what|who|when|where|why|how)\s+"
        r"(?:is|are|was|were|does|do|did|can|could|would|will)\s+",
        "",
        text,
    )
    value = re.sub(r"(?i)^(?:what|who|when|where|why|how)\s+", "", value)
    value = re.sub(r"(?i)^(?:a|an|the)\s+", "", value)
    return re.sub(r"\s+", " ", value).strip(" ?.!,")


def _knowledge_query(question: str) -> str:
    value = _strip_leading_question_words(_normalize_question(question))
    value = value.replace("’s", " ").replace("'s", " ")
    value = re.sub(
        r"(?i)\b(?:birthday|date of birth|born|age|net worth|height)\b",
        " ",
        value,
    )
    value = re.sub(r"\s+", " ", value).strip(" ?.!,")
    return value or _normalize_question(question)


def _detect_wikidata_property(question: str) -> str:
    lowered = str(question or "").casefold()
    for property_id, hints in WIKIDATA_PROPERTY_HINTS:
        if any(hint in lowered for hint in hints):
            return property_id
    return ""


def _extract_location_phrase(question: str) -> str:
    lowered = str(question or "").casefold()
    if not any(hint in lowered for hint in PLACE_HINTS):
        return ""
    patterns = (
        r"(?i)\b(?:near|around|nearby|next to|close to|inside)\s+(.+)$",
        r"(?i)\b(?:in|at)\s+(.+)$",
    )
    for pattern in patterns:
        match = re.search(pattern, question)
        if not match:
            continue
        phrase = match.group(1)
        phrase = re.split(
            r"(?i)\s+(?:give|suggest|recommend|show|find|tell|and|for|with|"
            r"to|so|please)\b",
            phrase,
            maxsplit=1,
        )[0]
        phrase = re.sub(r"(?i)^(?:the|a|an)\s+", "", phrase)
        phrase = phrase.strip(" ,.;:!?")
        if phrase:
            return phrase
    return ""


def _clean_location_query(value: str) -> str:
    parts = [
        " ".join(part.split())
        for part in str(value or "").split(",")
        if " ".join(part.split())
    ]
    if parts:
        parts[0] = re.sub(
            r"(?i)^(?:the|a|an)\s+", "", parts[0]
        ).strip()
    if len(parts) <= 1:
        return ", ".join(parts)
    cleaned = [
        part
        for index, part in enumerate(parts)
        if not (index > 0 and _is_generic_place_type_segment(part))
    ]
    return ", ".join(cleaned if len(cleaned) >= 2 else parts)


def _bare_location_query(question: str) -> str:
    text = " ".join(str(question or "").split())
    if not text or text.endswith("?"):
        return ""
    if re.match(
        r"(?i)^(?:what|who|when|where|why|how|tell|find|show|list|is|are|"
        r"do|does|did|can|could|would|will)\b",
        text,
    ):
        return ""
    cleaned = _clean_location_query(text)
    # A comma helps, but it is not required: "China Basin San Francisco" is a
    # bare place phrase because "basin" is a geographic descriptor. A named
    # POI followed by a capitalized city is also a place query, for example
    # "The Cumberland Chinese School San Francisco". A landmark without a
    # city, such as "Golden Gate Bridge", stays in the knowledge route.
    if _looks_like_location_phrase(cleaned):
        return cleaned
    if LOCATION_POI_CITY_RE.search(cleaned):
        return cleaned
    if _looks_like_named_school(cleaned):
        return cleaned
    return ""


def _looks_like_named_school(value: str) -> bool:
    return bool(LOCATION_NAMED_SCHOOL_RE.search(str(value or "")))


def _looks_like_organization_phrase(value: str) -> bool:
    """Return True for a named organization such as a school or church."""
    text = " ".join(str(value or "").split())
    if not text or _is_generic_place_type_segment(text):
        return False
    lowered = text.casefold()
    return any(
        re.search(rf"\b{re.escape(word)}\b", lowered)
        for word in ORGANIZATION_TYPE_WORDS
    )


def _school_query(question: str) -> str:
    text = " ".join(str(question or "").split())
    patterns = (
        r"(?i)^(?:who is|who's|tell me|what is)\s+(?:the\s+)?"
        r"(?:principal|head of school|director|president)\s+of\s+(.+)$",
        r"(?i)^(?:the\s+)?(?:principal|head of school|director|president)"
        r"\s+of\s+(.+)$",
        r"(?i)^(.+?)\s+(?:principal|leadership|staff|faculty|"
        r"administration)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        candidate = _clean_location_query(match.group(1).strip(" ?.!,"))
        if _looks_like_named_school(candidate):
            return candidate
    return ""


def _school_name_for_question(question: str) -> str:
    query = _school_query(question)
    if query and not _is_generic_place_type_segment(query):
        return query
    match = LOCATION_NAMED_SCHOOL_RE.search(str(question or ""))
    if not match:
        return ""
    matched = _clean_location_query(match.group(0).strip(" ?.!,"))
    if not _is_generic_place_type_segment(matched):
        return matched
    # A comma-separated query may separate the school's name from its generic
    # descriptor, for example "Wah Mei, Language School, San Francisco". Keep
    # the proper name and the school type instead of returning the descriptor.
    prefix = str(question or "")[: match.start()].strip(" ,;:-")
    prefix_parts = [part.strip() for part in prefix.split(",") if part.strip()]
    type_match = re.search(
        r"(?i)\b(School|Academy|College|University|Institute)\b",
        match.group(0),
    )
    if prefix_parts and type_match:
        base = prefix_parts[-1]
        if re.search(
            r"(?i)\b(?:principal|head of school|director|president|"
            r"who|what|tell|of)\b",
            base,
        ):
            return ""
        candidate = _clean_location_query(f"{base} {type_match.group(1)}")
        if candidate and not _is_generic_place_type_segment(candidate):
            return candidate
    return ""


def _location_query(question: str) -> str:
    """Return the place phrase in "tell me about <place>" style questions."""
    text = " ".join(str(question or "").split())
    match = re.match(
        r"(?i)^(?:list|show|give|find|tell)\s+(?:me\s+)?(?:all\s+)?(?:the\s+)?"
        r"(?:locations?|addresses?|branches?|campuses?|offices?)\s+"
        r"(?:of|for)\s+(.+)$",
        text,
    )
    if not match:
        match = re.match(
            r"(?i)^(?:what|which)\s+(?:are|is)\s+(?:all\s+)?(?:the\s+)?"
            r"(?:locations?|addresses?|branches?|campuses?|offices?)\s+"
            r"of\s+(.+)$",
            text,
        )
    if not match:
        match = re.match(
            r"(?i)^(?:tell me(?:\s+more)?\s+(?:about|abut)|"
            r"tell me(?!\s+in\s+detail)|what is|what are|where is|where was|"
            r"describe|info about|information about)\s+(.+)$",
            text,
        )
    if not match:
        return ""
    phrase = match.group(1).strip(" ?.!,")
    phrase = re.sub(r"(?i)^(?:a|an|the)\s+", "", phrase).strip()
    return _clean_location_query(phrase)


def _looks_like_place_phrase(value: str) -> bool:
    text = " ".join(str(value or "").split())
    if not text:
        return False
    if "," in text and len(text.split()) >= 2:
        return True
    lowered = text.casefold()
    return any(
        re.search(rf"\b{re.escape(suffix)}\b", lowered)
        for suffix in PLACE_SUFFIXES
    )


def _looks_like_location_phrase(value: str) -> bool:
    text = " ".join(str(value or "").split())
    if not text:
        return False
    if "," in text and len(text.split()) >= 2:
        return True
    lowered = text.casefold()
    return any(
        re.search(rf"\b{re.escape(suffix)}\b", lowered)
        for suffix in LOCATION_AREA_SUFFIXES
    )


def _summary_is_place(summary: dict) -> bool:
    if summary.get("coordinates"):
        return True
    text = " ".join(
        str(summary.get(key) or "")
        for key in ("description", "extract")
    ).casefold()
    if not text.strip():
        return False
    return any(
        re.search(rf"\b{re.escape(word)}\b", text)
        for word in LOCATION_DESCRIPTORS
    )


def _location_tokens(value: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+", str(value or "").casefold())
        if token not in LOCATION_STOPWORDS and len(token) > 2
    ]


def _time_window(question: str) -> str:
    lowered = str(question or "").casefold()
    if re.search(r"\b(?:today|tonight|this morning|latest|breaking|now)\b", lowered):
        return "1d"
    if re.search(r"\b(?:this week|past week|last week|recent)\b", lowered):
        return "7d"
    return "30d"


def _is_definition_question(question: str) -> bool:
    return bool(
        re.match(
            r"(?i)^(?:what|who|why|how)\s+"
            r"(?:is|are|was|were|does|do|did|can|could)\b",
            str(question or "").strip(),
        )
    )


def _has_doctor_search_cue(question: str) -> bool:
    lowered = str(question or "").casefold()
    return any(re.search(rf"\b{re.escape(cue)}\b", lowered) for cue in DOCTOR_SEARCH_CUES)


def _is_doctor_question(question: str) -> bool:
    """Return whether the question asks for provider search results.

    Strong provider words (doctor, specialist, surgeon, …) are enough unless
    the question is a plain definition such as "what is a doctor?".  A
    medical specialty/facility combination is also enough when the user is
    explicitly searching (for example "find lung cancer surgery in UCSF").
    """
    lowered = str(question or "").casefold()
    if _is_restaurant_question(question):
        return False
    location_phrase = _location_query(question) or _bare_location_query(question)
    if location_phrase and _looks_like_organization_phrase(location_phrase):
        return False
    try:
        from .directory_anthem import _anthem_fast_plan

        plan = _anthem_fast_plan(question)
    except Exception:
        plan = {}
    strong_hint = any(
        re.search(rf"\b{re.escape(hint)}\b", lowered)
        for hint in DOCTOR_HINTS
    )
    if plan.get("doctor_name"):
        if strong_hint:
            return True
        # The provider fast-plan treats any "tell me about <Capitalized
        # Words>" phrase as a doctor name. Reject place/landmark names so
        # "Golden Gate Bridge" and "China Basin" do not become providers.
        if _looks_like_place_phrase(plan["doctor_name"]):
            return False
        if any(
            hint in plan["doctor_name"].casefold()
            for hint in RESTAURANT_HINTS
        ):
            return False
        if _looks_like_named_school(plan["doctor_name"]):
            return False
        location_phrase = _location_query(question)
        if location_phrase and _looks_like_place_phrase(location_phrase):
            return False
        return True
    search_cue = _has_doctor_search_cue(question)
    if strong_hint:
        if _is_definition_question(question) and not search_cue:
            return False
        return True
    if plan.get("specialty") and search_cue:
        return bool(
            plan.get("facility")
            or plan.get("location")
            or plan.get("keywords")
        )
    return False


def _office_entity(question: str) -> str:
    text = " ".join(str(question or "").split())
    lowered = text.casefold()
    if not any(hint in lowered for hint in OFFICE_QUERY_HINTS):
        return ""
    patterns = (
        r"(?i)^where\s+(?:is|are)\s+(.+?)(?:['’]s)?\s+"
        r"(?:office|offices|headquarters|headquarter|hq)\b",
        r"(?i)^where\s+(?:is|are)\s+the\s+"
        r"(?:office|offices|headquarters|headquarter|hq)\s+of\s+(.+)$",
        r"(?i)^(.+?)\s+(?:office|offices|headquarters|headquarter|hq)\s+"
        r"(?:address|location|located)\b",
        r"(?i)^where\s+(?:is|are)\s+(.+?)\s+headquartered\b",
    )
    for pattern in patterns:
        match = re.search(pattern, text)
        if not match:
            continue
        entity = match.group(1).strip(" ?.!,")
        entity = re.sub(r"(?i)^(?:the|a|an)\s+", "", entity)
        entity = re.sub(r"(?i)['’]s$", "", entity).strip()
        if entity:
            return entity
    return ""


def _is_restaurant_question(question: str) -> bool:
    lowered = str(question or "").casefold()
    if not any(hint in lowered for hint in RESTAURANT_HINTS):
        return False
    if _extract_location_phrase(question):
        return False
    location_query = _location_query(question)
    if location_query and _looks_like_location_phrase(location_query):
        return False
    if any(
        cue in lowered
        for cue in (
            "best restaurant",
            "best restaurants",
            "recommend",
            "suggestion",
            "suggestions",
            "find restaurants",
            "list restaurants",
            "restaurants in",
            "near me",
        )
    ):
        return False
    return True


def _restaurant_match_key(value: str) -> str:
    return "".join(re.findall(r"[a-z0-9]+", str(value or "").casefold()))


def _restaurant_name_tokens(question: str, results: list[dict]) -> tuple[list[str], set[str]]:
    query_tokens = [
        token
        for token in re.findall(r"[a-z0-9]+", str(question or "").casefold())
        if token not in RESTAURANT_GENERIC_WORDS and len(token) > 1
    ]
    location_counts: dict[str, int] = {}
    for result in results:
        address = result.get("address")
        if not isinstance(address, dict):
            address = {}
        address_text = " ".join(
            str(address.get(key) or "")
            for key in ("city", "state", "country", "county", "suburb", "district")
        )
        for token in set(re.findall(r"[a-z0-9]+", address_text.casefold())):
            location_counts[token] = location_counts.get(token, 0) + 1
    location_words = {
        token
        for token in query_tokens
        if location_counts.get(token, 0) >= 2
    }
    name_tokens = [token for token in query_tokens if token not in location_words]
    if not name_tokens:
        name_tokens = query_tokens
    return name_tokens, location_words


def _select_restaurant_candidate(question: str, results: list[dict]) -> dict:
    name_tokens, location_words = _restaurant_name_tokens(question, results)
    if not name_tokens:
        return {}
    best: dict = {}
    best_score = 0
    for result in results:
        display_name = str(result.get("display_name") or "")
        name_part = display_name.split(",", 1)[0]
        name_key = _restaurant_match_key(name_part)
        full_key = _restaurant_match_key(display_name)
        category_key = _restaurant_match_key(
            f"{result.get('category') or ''} {result.get('type') or ''}"
        )
        score = 0
        matched_name = False
        for token in name_tokens:
            if token in name_key:
                score += 10
                matched_name = True
            elif token in full_key:
                score += 3
        if not matched_name:
            continue
        for token in location_words:
            if token in full_key:
                score += 3
        if any(
            hint in category_key
            for hint in ("restaurant", "cafe", "bar", "food", "pub", "bistro", "diner")
        ):
            score += 3
        if score > best_score:
            best = result
            best_score = score
    return best if best_score >= 10 else {}


def classify_question(question: str) -> dict:
    """Return the retrieval route for one question."""
    raw = " ".join(str(question or "").split())
    lowered = raw.casefold()
    location = _extract_location_phrase(raw)
    location_query = (
        _location_query(raw)
        or _bare_location_query(raw)
        or _school_query(raw)
    )
    office_entity = _office_entity(raw)
    version_product = _latest_version_product(raw)
    work = any(hint in lowered for hint in WORK_HINTS)
    recommend = any(hint in lowered for hint in RECOMMEND_HINTS)
    property_id = _detect_wikidata_property(raw)

    if _is_doctor_question(raw):
        intent = "doctors"
    elif location:
        intent = "combo" if recommend or work else "place"
    elif _is_restaurant_question(raw):
        intent = "restaurant"
    elif office_entity:
        intent = "office"
    elif (
        location_query
        and (
            _looks_like_location_phrase(location_query)
            or LOCATION_POI_CITY_RE.search(location_query)
            or _looks_like_named_school(location_query)
            or _looks_like_organization_phrase(location_query)
            or _asks_for_location_list(raw)
        )
    ):
        intent = "location"
    elif version_product:
        intent = "latest_version"
    elif _looks_like_news_question(raw, lowered):
        intent = "news"
    elif any(hint in lowered for hint in KNOWLEDGE_HINTS) or property_id:
        intent = "knowledge"
    elif re.search(r"\b20\d{2}\b", lowered):
        intent = "news"
    else:
        intent = "knowledge"

    normalized = _normalize_question(raw)
    return {
        "intent": intent,
        "question": raw,
        "search_query": normalized or raw,
        "knowledge_query": _knowledge_query(raw),
        "location": location,
        "location_query": location_query,
        "office_entity": office_entity,
        "version_product": version_product,
        "work": work,
        "recommend": recommend,
        "wikidata_property": property_id,
        "time_window": _time_window(raw),
    }


def _run_news_feed(query: str, limit: int) -> list[dict]:
    """Return Google News RSS list items through the existing PHP fetcher."""
    script = SCRIPT_DIR / "news_fetch.php"
    if not script.exists():
        raise RuntimeError("news_fetch.php is missing")
    argv = [
        "php",
        str(script),
        "--json",
        "--lazy",
        "--source",
        "googlenews",
        "--search",
        query,
        "--limit",
        str(limit),
    ]
    result = subprocess.run(
        argv,
        cwd=SCRIPT_DIR,
        capture_output=True,
        text=True,
        timeout=75,
    )
    items: list[dict] = []
    for line in (result.stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get("type") == "item":
            items.append(payload)
    if not items and result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        detail = detail.splitlines()[-1] if detail else "news fetch failed"
        raise RuntimeError(detail)
    return items


def _dedupe_news_items(items: list[dict]) -> list[dict]:
    seen: set[str] = set()
    unique: list[dict] = []
    for item in items:
        title = " ".join(str(item.get("title") or "").split())
        link = str(item.get("link") or "").strip()
        key = link or title.casefold()
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def _news_evidence(
    route: dict,
    progress: Callable[[str], None] | None,
) -> list[dict]:
    query = str(route.get("search_query") or route.get("question") or "").strip()
    if not query:
        return []
    window = str(route.get("time_window") or "30d")
    feed_query = f"{query} when:{window}" if window else query
    _progress(progress, f"[minimum_open_search: Google News RSS {feed_query!r}]")
    try:
        items = _run_news_feed(
            feed_query, MINIMUM_OPEN_SEARCH_NEWS_FEED_LIMIT
        )
    except Exception as exc:
        _progress(
            progress,
            f"[minimum_open_search: Google News RSS failed: {exc}]",
        )
        items = []
    if not items and window:
        _progress(
            progress,
            f"[minimum_open_search: retrying Google News RSS without a time window]",
        )
        try:
            items = _run_news_feed(
                query, MINIMUM_OPEN_SEARCH_NEWS_FEED_LIMIT
            )
        except Exception as exc:
            _progress(
                progress,
                f"[minimum_open_search: Google News RSS retry failed: {exc}]",
            )
            items = []

    items = _dedupe_news_items(items)
    if not items:
        return []
    if progress is not None:
        _progress(
            progress,
            f"[minimum_open_search: extracted {len(items)} news url(s)]",
        )
        for item in items:
            link = str(item.get("link") or "").strip()
            if link:
                _progress(
                    progress,
                    f"[minimum_open_search: news url: {link}]",
                )

    evidence: list[dict] = []
    headline_only: list[dict] = []
    attempts = 0
    for item in items:
        if attempts >= MINIMUM_OPEN_SEARCH_NEWS_MAX_URLS:
            break
        attempts += 1
        title = " ".join(str(item.get("title") or "").split())
        link = str(item.get("link") or "").strip()
        published = str(item.get("published") or "").strip()
        _progress(
            progress,
            f"[minimum_open_search: loading news article {title[:100]!r}]",
        )
        try:
            article = fetch_news_article(link, title, timeout=60)
        except Exception as exc:
            _progress(
                progress,
                f"[minimum_open_search: article skipped: {exc}]",
            )
            headline_only.append(item)
            continue
        paragraphs = [
            " ".join(str(paragraph).split())
            for paragraph in (article.get("paragraphs") or [])
            if str(paragraph).strip()
        ]
        body = "\n\n".join(paragraphs)
        if len(body) > MINIMUM_OPEN_SEARCH_MAX_ARTICLE_CHARS:
            body = body[:MINIMUM_OPEN_SEARCH_MAX_ARTICLE_CHARS].rstrip() + " …"
        if not body:
            headline_only.append(item)
            continue
        evidence.append(
            {
                "kind": "news",
                "title": article.get("title") or title,
                "url": article.get("link") or link,
                "published": published,
                "text": body,
                "body_available": True,
            }
        )
        _progress(
            progress,
            f"[minimum_open_search: loaded {len(paragraphs)} paragraph(s)]",
        )

    if not evidence:
        for item in items[:MINIMUM_OPEN_SEARCH_NEWS_MAX_URLS]:
            title = " ".join(str(item.get("title") or "").split())
            link = str(item.get("link") or "").strip()
            if not title or not link:
                continue
            evidence.append(
                {
                    "kind": "news",
                    "title": title,
                    "url": link,
                    "published": str(item.get("published") or "").strip(),
                    "text": "Headline only; the article body could not be loaded.",
                    "body_available": False,
                }
            )
    return evidence


def _wikipedia_search(query: str, limit: int = 3) -> list[dict]:
    data = _request_json(
        WIKIPEDIA_API_URL,
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": max(1, min(int(limit), 10)),
            "format": "json",
            "formatversion": 2,
        },
    )
    results = data.get("query", {}).get("search")
    return [item for item in results if isinstance(item, dict)] if isinstance(results, list) else []


def _wikipedia_summary(title: str) -> dict:
    key = str(title or "").strip().replace(" ", "_")
    if not key:
        return {}
    data = _request_json(WIKIPEDIA_REST_URL + quote(key, safe=""))
    return data if isinstance(data, dict) else {}


DETAIL_QUESTION_CUES = (
    "when did",
    "when was",
    "what year",
    "how many",
    "how much",
    "how tall",
    "how long",
    "how old",
    "who designed",
    "who built",
    "who founded",
    "construction",
    "constructed",
    "built",
    "completed",
    "opened",
    "open",
    "founded",
    "started",
    "began",
    "history",
    "timeline",
    "design",
    "architecture",
    "cost",
    "height",
    "length",
    "depth",
    "span",
)

DETAIL_STOPWORDS = frozenset(
    LOCATION_STOPWORDS
    | set(
        """
        when did does do is are was were has have had what which who whom
        whose why how many much old big small about tell more detail details
        info information please
        """.split()
    )
)

DETAIL_SYNONYMS = {
    "start": (
        "began", "begin", "begun", "commence", "commenced", "launched",
        "initiated", "construction", "work",
    ),
    "construction": (
        "construction", "constructed", "built", "building", "erected",
        "work", "began",
    ),
    "built": ("built", "construction", "constructed", "erected"),
    "opened": ("opened", "opening", "completed", "inaugurated"),
    "open": ("opened", "opening", "completed", "inaugurated"),
    "designed": (
        "designed", "designer", "design", "architect", "engineer",
        "conceived",
    ),
    "height": ("height", "tall", "feet", "metres", "meters"),
    "length": ("length", "long", "span", "feet", "metres", "meters", "mile"),
    "cost": ("cost", "budget", "million", "billion", "dollars"),
    "founded": ("founded", "founding", "established", "inception"),
    "completed": ("completed", "completion", "finished", "opened"),
}


def _needs_full_article(question: str) -> bool:
    lowered = str(question or "").casefold()
    return any(cue in lowered for cue in DETAIL_QUESTION_CUES)


def _wikipedia_full_extract(title: str) -> str:
    data = _request_json(
        WIKIPEDIA_API_URL,
        {
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "titles": title,
            "redirects": 1,
            "format": "json",
            "formatversion": 2,
        },
    )
    pages = data.get("query", {}).get("pages")
    if not isinstance(pages, list) or not pages:
        return ""
    return str(pages[0].get("extract") or "")


def _detail_tokens(question: str, title: str) -> list[str]:
    title_tokens = set(re.findall(r"[a-z0-9]+", str(title or "").casefold()))
    return [
        token
        for token in re.findall(r"[a-z0-9]+", str(question or "").casefold())
        if token not in DETAIL_STOPWORDS
        and token not in title_tokens
        and len(token) > 2
    ]


def _select_detail_paragraphs(
    question: str,
    extract: str,
    title: str,
    limit: int = 4,
) -> list[str]:
    tokens = _detail_tokens(question, title)
    if not tokens or not extract:
        return []
    paragraphs = [
        " ".join(paragraph.split())
        for paragraph in re.split(r"\n+", extract)
        if len(" ".join(paragraph.split())) >= 80
    ]
    scored: list[tuple[int, int, str]] = []
    for index, paragraph in enumerate(paragraphs):
        lowered = paragraph.casefold()
        score = 0
        for token in tokens:
            if re.search(rf"\b{re.escape(token)}\b", lowered):
                score += 4
            for synonym in DETAIL_SYNONYMS.get(token, ()):
                if re.search(rf"\b{re.escape(synonym)}\b", lowered):
                    score += 3
        if re.search(r"\b(?:18|19|20)\d{2}\b", paragraph):
            score += 1
        if score:
            scored.append((score, index, paragraph))
    scored.sort(key=lambda item: (-item[0], item[1]))
    selected = scored[: max(1, limit)]
    selected.sort(key=lambda item: item[1])
    return [
        paragraph[:1_500].rstrip() + (" …" if len(paragraph) > 1_500 else "")
        for _score, _index, paragraph in selected
    ]


def _wikidata_label(entity_id: str) -> str:
    entity_id = str(entity_id or "").strip()
    if not entity_id.startswith("Q"):
        return ""
    try:
        data = _request_json(
            WIKIDATA_API_URL,
            {
                "action": "wbgetentities",
                "ids": entity_id,
                "props": "labels",
                "languages": "en",
                "format": "json",
            },
        )
    except Exception:
        return ""
    entity = data.get("entities", {}).get(entity_id)
    if not isinstance(entity, dict):
        return ""
    label = entity.get("labels", {}).get("en", {}).get("value")
    return str(label or "").strip()


def _wikidata_claim(entity_id: str, property_id: str) -> str:
    data = _request_json(
        WIKIDATA_API_URL,
        {
            "action": "wbgetclaims",
            "entity": entity_id,
            "property": property_id,
            "format": "json",
        },
    )
    claims = data.get("claims", {}).get(property_id)
    if not isinstance(claims, list) or not claims:
        return ""
    claim = claims[0]
    value = (
        claim.get("mainsnak", {})
        .get("datavalue", {})
        .get("value")
    )
    if not isinstance(value, dict):
        return ""
    if "time" in value:
        return str(value.get("time") or "").lstrip("+").split("T")[0]
    if "latitude" in value and "longitude" in value:
        return f"{value.get('latitude')}, {value.get('longitude')}"
    if "amount" in value:
        return str(value.get("amount") or "").lstrip("+")
    if "id" in value:
        return str(value.get("id") or "")
    return ""


def _knowledge_evidence(
    route: dict,
    progress: Callable[[str], None] | None,
) -> list[dict]:
    question = str(route.get("question") or "")
    queries = [
        str(route.get("knowledge_query") or "").strip(),
        _normalize_question(question),
    ]
    queries = list(dict.fromkeys(query for query in queries if query))
    property_id = str(route.get("wikidata_property") or "")
    property_label = WIKIDATA_PROPERTY_LABELS.get(property_id, property_id)

    for query in queries:
        _progress(
            progress,
            f"[minimum_open_search: Wikipedia search {query!r}]",
        )
        try:
            hits = _wikipedia_search(query, limit=3)
        except Exception as exc:
            _progress(
                progress,
                f"[minimum_open_search: Wikipedia search failed: {exc}]",
            )
            continue
        for hit in hits:
            title = str(hit.get("title") or "").strip()
            if not title:
                continue
            try:
                summary = _wikipedia_summary(title)
            except Exception as exc:
                _progress(
                    progress,
                    f"[minimum_open_search: Wikipedia summary failed for "
                    f"{title!r}: {exc}]",
                )
                continue
            if summary.get("type") != "standard":
                continue
            extract = " ".join(str(summary.get("extract") or "").split())
            if not extract:
                continue
            page_url = (
                summary.get("content_urls", {})
                .get("desktop", {})
                .get("page")
                or f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'), safe='')}"
            )
            evidence: list[dict] = [
                {
                    "kind": "wikipedia",
                    "title": str(summary.get("title") or title),
                    "url": str(page_url),
                    "text": extract,
                }
            ]
            qid = str(summary.get("wikibase_item") or "").strip()
            if property_id and qid:
                try:
                    value = _wikidata_claim(qid, property_id)
                except Exception as exc:
                    _progress(
                        progress,
                        f"[minimum_open_search: Wikidata claim failed for "
                        f"{qid} {property_id}: {exc}]",
                    )
                    value = ""
                if value:
                    evidence.append(
                        {
                            "kind": "wikidata",
                            "title": (
                                f"{summary.get('title') or title} — "
                                f"{property_label} ({property_id})"
                            ),
                            "url": WIKIDATA_ENTITY_URL + qid,
                            "text": value,
                        }
                    )
            if _needs_full_article(question):
                article_title = str(summary.get("title") or title)
                try:
                    full_extract = _wikipedia_full_extract(article_title)
                except Exception as exc:
                    _progress(
                        progress,
                        f"[minimum_open_search: full article fetch failed for "
                        f"{article_title!r}: {exc}]",
                    )
                    full_extract = ""
                paragraphs = _select_detail_paragraphs(
                    question, full_extract, article_title
                )
                if paragraphs:
                    evidence.append(
                        {
                            "kind": "wikipedia_detail",
                            "title": f"{article_title} — article details",
                            "url": str(page_url),
                            "text": "\n\n".join(paragraphs),
                        }
                    )
                    _progress(
                        progress,
                        "[minimum_open_search: added "
                        f"{len(paragraphs)} relevant article paragraph(s)]",
                    )
            _progress(
                progress,
                f"[minimum_open_search: Wikipedia matched {title!r}]",
            )
            return evidence
    return []


DOCTOR_DIRECTORY_TERMS = frozenset(
    (
        "lung",
        "cancer",
        "surgery",
        "surgical",
        "thoracic",
        "oncology",
        "oncologist",
        "esophageal",
        "cardiac",
        "heart",
        "brain",
        "tumor",
        "tumour",
        "head",
        "neck",
        "pediatric",
        "orthopedic",
        "orthopaedic",
        "neurology",
        "gastro",
        "transplant",
        "urology",
        "dermatology",
        "otolaryngology",
    )
)


def _doctor_directory_term(question: str, plan: dict) -> str:
    words = re.findall(r"[a-z0-9]+", str(question or "").casefold())
    terms = [word for word in words if word in DOCTOR_DIRECTORY_TERMS]
    if terms:
        return " ".join(dict.fromkeys(terms))[:80]
    fallback = " ".join(
        str(plan.get(key) or "").strip()
        for key in ("keywords", "specialty")
        if str(plan.get(key) or "").strip()
    )
    return " ".join(fallback.split())[:80]


def _doctor_list_intent(question: str) -> bool:
    text = str(question or "")
    return bool(
        re.search(
            r"(?i)\b(?:find|show|list|give me|result list|i want)\b",
            text,
        )
    )


def _doctor_exemplars(question: str, plan: dict) -> list[str]:
    text = " ".join(str(question or "").split())
    names: list[str] = []
    patterns = (
        r"(?i)\bdoctors?\s+like\s+(?:dr\.?\s+)?([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){0,4})",
        r"(?i)\b(?:including|such as)\s+(?:dr\.?\s+)?([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){0,4})",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            name = match.group(1).strip(" ,.;")
            name = re.sub(
                r"(?i),?\s*(?:M\.?D\.?|D\.?O\.?|PhD|MBBS).*$",
                "",
                name,
            ).strip(" ,.;")
            if name and name.casefold() not in {n.casefold() for n in names}:
                names.append(name)
    if (
        not names
        and _doctor_list_intent(question)
        and str(plan.get("doctor_name") or "").strip()
    ):
        names.append(str(plan["doctor_name"]).strip())
    return names


def _lookup_exemplar_doctor(
    name: str,
    institution: str,
    plan: dict,
    progress: Callable[[str], None] | None,
) -> dict:
    from .directory_anthem import (
        _anthem_lookup,
        _anthem_names_match,
        _anthem_provider_items_from_context,
        _anthem_ucsf_directory_items,
        _anthem_ucsf_directory_query,
    )

    if institution and "ucsf" in institution.casefold():
        try:
            results = _anthem_ucsf_directory_query(name, limit=20)
            items = _anthem_ucsf_directory_items(
                results, "UCSF Health directory", institution
            )
            for item in items:
                item_name = str(item.get("name") or item.get("title") or "")
                if _anthem_names_match(name, item_name):
                    _progress(
                        progress,
                        f"[minimum_open_search: included exemplar doctor "
                        f"{item_name!r} from UCSF directory]",
                    )
                    return item
        except Exception as exc:
            _progress(
                progress,
                f"[minimum_open_search: UCSF exemplar lookup failed: {exc}]",
            )
    exemplar_plan = dict(plan)
    exemplar_plan["doctor_name"] = name
    try:
        context, source_label, _errors, _count = _anthem_lookup(
            exemplar_plan,
            lambda text: _progress(progress, text),
            max_results=1,
        )
        items = _anthem_provider_items_from_context(
            context, source_label, institution=institution
        )
        if items:
            return items[0]
    except Exception as exc:
        _progress(
            progress,
            f"[minimum_open_search: exemplar doctor lookup failed: {exc}]",
        )
    return {}


def _doctor_evidence(
    route: dict,
    progress: Callable[[str], None] | None,
) -> list[dict]:
    """Return doctor candidates through the existing NPPES/UCSF search."""
    from .directory_anthem import (
        _anthem_condition_tokens,
        _anthem_directory_condition_items,
        _anthem_directory_condition_term,
        _anthem_fast_plan,
        _anthem_lookup,
        _anthem_needs_smart_specialty,
        _anthem_provider_items_from_context,
        _anthem_provider_matches_condition,
        _anthem_requested_limit,
        _anthem_requested_modalities,
        _anthem_smart_specialty,
        _anthem_ucsf_directory_items,
        _anthem_ucsf_directory_query,
    )

    question = str(route.get("question") or "")
    plan = _anthem_fast_plan(question)
    exemplars = _doctor_exemplars(question, plan)
    if exemplars and _doctor_list_intent(question):
        # "doctors like Dr. X should show up" is an inclusion hint, not a
        # request to search only for Dr. X. Search the requested specialty
        # list, then ensure each exemplar is included below.
        plan["doctor_name"] = ""
    _progress(
        progress,
        "[minimum_open_search: provider search parameters "
        + (
            ", ".join(
                f"{key}={value}" for key, value in plan.items() if value
            )
            or "none"
        )
        + "]",
    )
    if not plan.get("doctor_name") and _anthem_needs_smart_specialty(
        question, plan
    ):
        smart = _anthem_smart_specialty(question, plan)
        if smart.get("specialty"):
            plan["specialty"] = smart["specialty"]
            if smart.get("keywords"):
                plan["keywords"] = smart["keywords"]
            _progress(
                progress,
                "[minimum_open_search: provider specialty "
                f"{plan['specialty']!r}]",
            )

    institution = str(plan.get("facility") or "")
    condition_term = _anthem_directory_condition_term(
        question, plan, institution
    )
    condition_tokens = _anthem_condition_tokens(condition_term)
    modalities = _anthem_requested_modalities(question)
    requested_limit = _anthem_requested_limit(question) or 5
    requested_limit = max(1, min(requested_limit, 8))

    _progress(
        progress,
        "[minimum_open_search: querying CMS NPPES / UCSF provider "
        f"directory for {requested_limit} doctor(s)]",
    )
    try:
        context, source_label, errors, record_count = _anthem_lookup(
            plan,
            lambda text: _progress(progress, text),
            condition_tokens=condition_tokens,
            modalities=modalities,
            max_results=requested_limit,
        )
    except Exception as exc:
        _progress(
            progress,
            f"[minimum_open_search: provider search failed: {exc}]",
        )
        return []
    if not context:
        _progress(
            progress,
            "[minimum_open_search: provider search returned no records"
            + (f": {errors[-1]}" if errors else "")
            + "]",
        )
        return []

    items = _anthem_provider_items_from_context(
        context, source_label, institution=institution
    )
    if condition_tokens and modalities:
        relevant = [
            item
            for item in items
            if _anthem_provider_matches_condition(
                item, condition_tokens, modalities
            )
        ]
        if relevant:
            items = relevant

    # UCSF's own directory can add current specialists who are missing from
    # NPPES or registered under a broader/stale taxonomy. The helper is a
    # no-op for non-UCSF facilities and for named-doctor lookups.
    try:
        related_items, related_term = _anthem_directory_condition_items(
            question, plan, institution, source_label
        )
    except Exception as exc:
        _progress(
            progress,
            f"[minimum_open_search: facility directory supplement failed: {exc}]",
        )
        related_items, related_term = [], ""
    if related_items:
        existing = {
            str(item.get("npi") or item.get("name") or "").casefold()
            for item in items
        }
        added = 0
        for item in related_items:
            if (
                condition_tokens
                and modalities
                and not _anthem_provider_matches_condition(
                    item, condition_tokens, modalities
                )
            ):
                continue
            identity = str(
                item.get("npi") or item.get("name") or ""
            ).casefold()
            if not identity or identity in existing:
                continue
            existing.add(identity)
            items.append(item)
            added += 1
            if len(items) >= requested_limit:
                break
        if added:
            _progress(
                progress,
                "[minimum_open_search: added "
                f"{added} specialist(s) from the facility directory"
                + (f" for {related_term!r}" if related_term else "")
                + "]",
            )

    if not items:
        items = []

    # UCSF's directory is condition-aware (for example "lung cancer surgery")
    # and can surface surgical oncologists such as Johannes Kratz who are not
    # in the NPPES thoracic-surgery fallback list.
    if institution and "ucsf" in institution.casefold():
        directory_term = _doctor_directory_term(question, plan)
        if directory_term:
            try:
                raw_results = _anthem_ucsf_directory_query(
                    directory_term, limit=50
                )
            except Exception as exc:
                _progress(
                    progress,
                    f"[minimum_open_search: UCSF directory search failed: {exc}]",
                )
                raw_results = []
            physician_results = [
                result
                for result in raw_results
                if str(result.get("providerType") or "").casefold()
                == "physician"
            ]
            directory_items = _anthem_ucsf_directory_items(
                physician_results[:8], "UCSF Health directory", institution
            )
            if directory_items:
                existing = {
                    str(item.get("npi") or item.get("name") or "").casefold()
                    for item in items
                }
                merged: list[dict] = []
                for item in directory_items:
                    identity = str(
                        item.get("npi") or item.get("name") or ""
                    ).casefold()
                    if not identity or identity in existing:
                        continue
                    existing.add(identity)
                    merged.append(item)
                if merged:
                    items = merged + items
                    _progress(
                        progress,
                        "[minimum_open_search: added "
                        f"{len(merged)} UCSF directory specialist(s) "
                        f"for {directory_term!r}]",
                    )

    for exemplar in exemplars:
        exemplar_item = _lookup_exemplar_doctor(
            exemplar, institution, plan, progress
        )
        if not exemplar_item:
            continue
        identity = str(
            exemplar_item.get("npi") or exemplar_item.get("name") or ""
        ).casefold()
        existing = {
            str(item.get("npi") or item.get("name") or "").casefold()
            for item in items
        }
        if identity and identity not in existing:
            items.insert(0, exemplar_item)

    items = items[:requested_limit]
    if not items:
        return []

    evidence: list[dict] = []
    for item in items[:requested_limit]:
        name = " ".join(
            str(item.get("name") or item.get("title") or "").split()
        )
        if not name:
            continue
        details = [f"Exact name: {name}"]
        specialty = " ".join(str(item.get("specialty") or "").split())
        if specialty:
            details.append(f"Specialty: {specialty}")
        if item.get("institution"):
            details.append(f"Institution: {item['institution']}")
        if item.get("address"):
            details.append(f"Address: {item['address']}")
        if item.get("phone"):
            details.append(f"Phone: {item['phone']}")
        if item.get("npi"):
            details.append(f"NPI: {item['npi']}")
        if item.get("link"):
            details.append(f"Profile: {item['link']}")
        evidence.append(
            {
                "kind": "doctor",
                "title": name,
                "url": str(item.get("link") or ""),
                "text": " · ".join(details)
                or "Provider record with no additional details.",
            }
        )
    _progress(
        progress,
        "[minimum_open_search: returned "
        f"{len(evidence)} doctor record(s) from {source_label} "
        f"({record_count} total)]",
    )
    return evidence


CONTACT_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]\d{4}(?!\d)"
)
CONTACT_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

CONTACTABLE_AMENITIES = frozenset(
    (
        "place_of_worship",
        "restaurant",
        "cafe",
        "fast_food",
        "school",
        "university",
        "college",
        "hospital",
        "clinic",
        "library",
        "museum",
        "theatre",
        "community_centre",
        "townhall",
        "bank",
        "post_office",
        "pharmacy",
        "fuel",
        "hotel",
        "hostel",
        "guest_house",
        "bar",
        "pub",
    )
)


def _contact_info_from_text(text: str) -> dict:
    value = " ".join(str(text or "").split())
    if not value:
        return {}
    phones = []
    for match in CONTACT_PHONE_RE.findall(value):
        phone = " ".join(str(match).split())
        if phone not in phones:
            phones.append(phone)
    emails = []
    for match in CONTACT_EMAIL_RE.findall(value):
        if match not in emails:
            emails.append(match)
    address = ""
    address_match = re.search(
        r"(?i)\bAddress\s*[:\-]\s*"
        r"([^|\n]+?)(?=\s+(?:Phone|Country|Rating|Website|Email)\b|$)",
        value,
    )
    if address_match:
        address = address_match.group(1).strip(" ,;")
    if not address:
        # Accept an unlabeled address only when it includes a city/state/ZIP
        # tail. This keeps social-media text such as
        # "6270 3rd St, San Francisco, CA, United States, California +1 …"
        # from becoming a junk address.
        address_match = re.search(
            r"\b\d{1,6}\s+[A-Za-z0-9.'-]+(?:\s+[A-Za-z0-9.'-]+){0,6}\s+"
            r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|"
            r"Way|Lane|Ln|Court|Ct|Place|Pl|Terrace|Ter|Parkway|Pkwy|"
            r"Highway|Hwy)\b\s*,?\s*[A-Za-z .'-]+,\s*[A-Z]{2}\s+"
            r"\d{5}(?:-\d{4})?",
            value,
            re.IGNORECASE,
        )
        if address_match:
            address = address_match.group(0).strip(" ,;")
    return {
        "phone": phones[0] if phones else "",
        "phones": phones[:3],
        "email": emails[0] if emails else "",
        "emails": emails[:3],
        "address": address,
    }


def _contact_page_text(url: str) -> str:
    url = str(url or "").strip()
    if not url.startswith(("http://", "https://")):
        return ""
    try:
        response = requests.get(
            url,
            headers={
                **chat.HTTP_HEADERS,
                "User-Agent": MINIMUM_OPEN_SEARCH_USER_AGENT,
                "Accept": "text/html,application/xhtml+xml",
            },
            timeout=(8, 20),
            allow_redirects=True,
        )
        response.raise_for_status()
        content_type = str(
            response.headers.get("Content-Type") or ""
        ).split(";", 1)[0].strip().lower()
        if content_type and not (
            content_type.startswith("text/")
            or content_type in {"application/xhtml+xml", "application/xml"}
        ):
            return ""
        page = response.text
    except requests.RequestException:
        return ""
    if trafilatura is not None:
        try:
            extracted = trafilatura.extract(page, url=url)
            if extracted:
                return extracted
        except Exception:
            pass
    return _map_plain_text(page)


def _asks_for_location_list(question: str) -> bool:
    """Return True when the question asks where a place is or for addresses."""
    return bool(
        re.search(
            r"(?i)(?:\bwhere\b|\baddresses?\b|\blocations?\s+(?:of|for)\b|"
            r"\bbranches?\s+(?:of|for)\b|\bcampuses?\s+(?:of|for)\b|"
            r"\boffices?\s+(?:of|for)\b)",
            str(question or ""),
        )
    )


def _site_root_url(website: str) -> str:
    parsed = urlparse(str(website or "").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return ""
    return f"{parsed.scheme}://{parsed.netloc}"


def _location_page_priority(url: str) -> int:
    path = urlparse(str(url or "")).path.casefold().rstrip("/")
    if path.endswith("/locations") or path.endswith("/location"):
        return 0
    if "/locations/" in path or "/location/" in path:
        return 1
    if any(hint in path for hint in ("branch", "campus", "office")):
        return 2
    if "contact" in path:
        return 4
    return 3


def _sitemap_urls(root: str, progress: Callable[[str], None] | None) -> list[str]:
    """Return URLs from a site's sitemap, following one sitemap-index level."""
    urls: list[str] = []
    pending = [root + "/sitemap.xml", root + "/sitemap_index.xml"]
    seen_sitemaps: set[str] = set()
    while pending and len(seen_sitemaps) < 4:
        sitemap = pending.pop(0)
        if sitemap in seen_sitemaps:
            continue
        seen_sitemaps.add(sitemap)
        try:
            response = requests.get(
                sitemap,
                headers={
                    **chat.HTTP_HEADERS,
                    "User-Agent": MINIMUM_OPEN_SEARCH_USER_AGENT,
                    "Accept": "application/xml,text/xml",
                },
                timeout=(6, 15),
            )
            if response.status_code != 200:
                continue
            text = response.text
        except requests.RequestException:
            continue
        locs = [
            " ".join(match.split())
            for match in re.findall(
                r"<loc>\s*([^<\s]+)\s*</loc>", text, re.IGNORECASE
            )
        ]
        if "<sitemapindex" in text[:2000].casefold():
            pending.extend(
                url for url in locs[:5] if url not in seen_sitemaps
            )
            continue
        urls.extend(url for url in locs if url.startswith(("http://", "https://")))
    return urls


def _location_page_urls(
    root: str, progress: Callable[[str], None] | None
) -> list[str]:
    """Find location/branch/campus/contact pages for a website."""
    candidates: list[str] = []
    for url in _sitemap_urls(root, progress):
        path = urlparse(url).path.casefold()
        if any(hint in path for hint in LOCATION_PAGE_PATH_HINTS):
            candidates.append(url)
        elif any(hint in path for hint in LOCATION_PROGRAM_PATH_HINTS):
            candidates.append(url)
    if not candidates:
        try:
            response = requests.get(
                root,
                headers={
                    **chat.HTTP_HEADERS,
                    "User-Agent": MINIMUM_OPEN_SEARCH_USER_AGENT,
                    "Accept": "text/html,application/xhtml+xml",
                },
                timeout=(6, 15),
            )
            if response.status_code == 200:
                for href in re.findall(
                    r'href=["\']([^"\']+)["\']', response.text
                ):
                    url = urljoin(root, html.unescape(href))
                    parsed = urlparse(url)
                    if f"{parsed.scheme}://{parsed.netloc}" != root:
                        continue
                    if any(
                        hint in parsed.path.casefold()
                        for hint in LOCATION_PAGE_PATH_HINTS
                    ):
                        candidates.append(url.split("#", 1)[0])
        except requests.RequestException:
            pass
    if not candidates:
        candidates.extend(root + path for path in LOCATION_PAGE_FALLBACK_PATHS)
    unique: list[str] = []
    seen: set[str] = set()
    for url in sorted(candidates, key=_location_page_priority):
        if url in seen:
            continue
        seen.add(url)
        unique.append(url)
        if len(unique) >= LOCATION_PAGE_MAX_PAGES:
            break
    if unique:
        _progress(
            progress,
            f"[minimum_open_search: checking {len(unique)} location page(s)]",
        )
    return unique


def _location_page_label(url: str) -> str:
    slug = urlparse(str(url or "")).path.rstrip("/").rsplit("/", 1)[-1]
    lowered = slug.casefold()
    if not slug or lowered in {
        "location",
        "locations",
        "our-locations",
        "branch",
        "branches",
        "campus",
        "campuses",
        "office",
        "offices",
        "visit",
        "contact",
        "contact-us",
        "find-us",
    }:
        return ""
    return slug.replace("-", " ").replace("_", " ").title()


def _clean_contact_emails(text: str) -> list[str]:
    """Return real-looking email addresses, excluding form placeholders."""
    emails: list[str] = []
    for email in CONTACT_EMAIL_RE.findall(str(text or "")):
        lowered = email.casefold()
        if any(
            marker in lowered
            for marker in (
                "user@domain",
                "example.com",
                "squarespace",
                "sentry.io",
                "wixpress",
                "your-email",
            )
        ):
            continue
        if email not in emails:
            emails.append(email)
    return emails


def _site_contact_email(
    root: str, progress: Callable[[str], None] | None
) -> str:
    """Read a site-wide email address from the homepage footer/navigation."""
    try:
        response = requests.get(
            root,
            headers={
                **chat.HTTP_HEADERS,
                "User-Agent": MINIMUM_OPEN_SEARCH_USER_AGENT,
                "Accept": "text/html,application/xhtml+xml",
            },
            timeout=(6, 15),
        )
        if response.status_code != 200:
            return ""
    except requests.RequestException:
        return ""
    emails = _clean_contact_emails(response.text)
    if not emails:
        return ""
    host = urlparse(root).netloc.split(":", 1)[0].removeprefix("www.")
    for email in emails:
        if host and host.casefold() in email.casefold():
            return email
    return emails[0]


def _brand_core(place_name: str) -> str:
    """Strip a trailing generic place type from a brand name."""
    words = " ".join(str(place_name or "").split()).split()
    while len(words) > 1 and words[-1].casefold() in GENERIC_PLACE_TYPE_HEADS:
        words.pop()
    return " ".join(words)


def _location_label_before(prefix: str) -> str:
    """Return the label after the last Location/Address heading in a prefix."""
    matches = list(
        re.finditer(r"(?i)\b(?:location|address|site)\b", str(prefix or ""))
    )
    if not matches:
        return ""
    label = str(prefix)[matches[-1].end():].strip(" :-\n\t")
    return " ".join(label.split())[-100:]


def _location_entries_from_text(
    url: str,
    text: str,
    fallback_email: str = "",
    require_brand: str = "",
) -> list[dict]:
    label_from_url = _location_page_label(url)
    value = " ".join(str(text or "").split())
    # Parentheticals such as "(cross street 17th Avenue)" sit between the
    # street and city. Remove them for address matching, but keep phone
    # parentheticals such as "(415) 603-2409".
    address_value = re.sub(
        r"\((?![0-9]{3}\))[^)]*\)", " ", value
    )
    page_phones = [
        " ".join(phone.split())
        for phone in CONTACT_PHONE_RE.findall(value)
        if " ".join(phone.split())
    ]
    page_emails = _clean_contact_emails(value)
    default_phone = page_phones[0] if page_phones else ""
    default_email = (
        page_emails[0] if page_emails else str(fallback_email or "").strip()
    )
    require_brand = str(require_brand or "").strip()
    entries: list[dict] = []
    for match in LOCATION_ADDRESS_RE.finditer(address_value):
        address = " ".join(match.group(0).split()).strip(" ,;")
        if not address:
            continue
        prefix = address_value[max(0, match.start() - 240):match.start()]
        near_label = _location_label_before(prefix)
        if require_brand:
            if (
                not near_label
                or require_brand.casefold() not in near_label.casefold()
            ):
                continue
            label = near_label
        else:
            label = label_from_url or near_label
        after = address_value[match.end():match.end() + 260]
        window_phones = [
            " ".join(phone.split())
            for phone in CONTACT_PHONE_RE.findall(after)
            if " ".join(phone.split())
        ]
        window_emails = _clean_contact_emails(after)
        entries.append(
            {
                "label": label,
                "address": address,
                "phone": window_phones[0] if window_phones else default_phone,
                "email": window_emails[0] if window_emails else default_email,
            }
        )
    return entries


def _website_location_evidence(
    place_name: str,
    website: str,
    progress: Callable[[str], None] | None,
) -> list[dict]:
    """Find all branch/campus addresses listed on a place's official website."""
    root = _site_root_url(website)
    place_name = " ".join(str(place_name or "").split())
    if not root or not place_name:
        return []
    urls = _location_page_urls(root, progress)
    if not urls:
        return []

    entries: list[dict] = []
    seen_addresses: set[str] = set()
    fallback_email = ""
    brand = _brand_core(place_name)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            pool.submit(_contact_page_text, url): (index, url)
            for index, url in enumerate(urls)
        }
        for future in as_completed(futures):
            index, url = futures[future]
            try:
                text = future.result()
            except Exception:
                continue
            path = urlparse(url).path.casefold()
            is_location_page = any(
                hint in path for hint in LOCATION_PAGE_PATH_HINTS
            )
            for entry in _location_entries_from_text(
                url,
                text,
                require_brand="" if is_location_page else brand,
            ):
                key = re.sub(r"\W+", "", entry["address"].casefold())
                if not key or key in seen_addresses:
                    continue
                seen_addresses.add(key)
                entry["url"] = url
                entry["index"] = index
                entries.append(entry)
                if len(entries) >= LOCATION_PAGE_MAX_ADDRESSES:
                    break

    if len(entries) < 2:
        return []
    if any(not entry.get("email") for entry in entries):
        fallback_email = _site_contact_email(root, progress)
        for entry in entries:
            if not entry.get("email"):
                entry["email"] = fallback_email
    entries.sort(key=lambda item: item["index"])
    lines: list[str] = []
    for entry in entries:
        label = str(entry.get("label") or "").strip()
        address = str(entry.get("address") or "").strip()
        phone = str(entry.get("phone") or "").strip() or "not listed"
        email = str(entry.get("email") or "").strip() or "not listed"
        prefix = f"{label}: " if label else ""
        lines.append(
            f"{prefix}{address} · phone {phone} · email {email}"
        )
    _progress(
        progress,
        f"[minimum_open_search: website lists {len(entries)} location(s) for "
        f"{place_name!r}]",
    )
    return [
        {
            "kind": "locations",
            "title": f"{place_name} locations",
            "url": entries[0].get("url") or "",
            "text": "Known locations: " + "; ".join(lines),
        }
    ]


def _website_variants(place_name: str, city: str) -> list[str]:
    """Return likely place-name queries for finding an official website."""
    place_name = " ".join(str(place_name or "").split())
    city = " ".join(str(city or "").split())
    variants: list[str] = []
    words = place_name.split()
    for candidate in (
        f"{place_name}, {city}" if city else place_name,
        (
            f"{' '.join(words[:-1])}, {city}"
            if city and len(words) > 1
            and words[-1].casefold() in GENERIC_PLACE_TYPE_HEADS
            else ""
        ),
        (
            " ".join(words[:-1])
            if len(words) > 1
            and words[-1].casefold() in GENERIC_PLACE_TYPE_HEADS
            else ""
        ),
        place_name,
    ):
        candidate = " ".join(candidate.split()).strip(" ,")
        if candidate and candidate not in variants:
            variants.append(candidate)
    return variants


def _match_in_city(match: dict, city: str) -> bool:
    """Whether a geocode match is in the expected city."""
    city = " ".join(str(city or "").split())
    if not city:
        return True
    wanted = city.casefold()
    address = (
        match.get("address") if isinstance(match.get("address"), dict) else {}
    )
    for key in ("city", "town", "village", "municipality", "county"):
        value = str(address.get(key) or "").strip()
        if value and wanted in value.casefold():
            return True
    return wanted in str(match.get("display_name") or "").casefold()


def _match_place_name(match: dict, place_name: str) -> bool:
    """Whether a geocode match still names the requested place."""
    tokens = [
        token
        for token in re.findall(r"[a-z0-9]+", str(place_name or "").casefold())
        if len(token) > 2
        and token not in LOCATION_STOPWORDS
        and token
        not in {
            "elementary",
            "school",
            "academy",
            "college",
            "university",
            "institute",
            "high",
            "middle",
            "primary",
            "secondary",
            "public",
            "private",
            "charter",
        }
    ]
    if not tokens:
        return True
    text = " ".join(
        str(value or "")
        for value in (
            match.get("display_name"),
            (match.get("extratags") or {}).get("name")
            if isinstance(match.get("extratags"), dict)
            else "",
        )
    ).casefold()
    return any(token in text for token in tokens)


WEBSITE_BRAND_STOPWORDS = frozenset(
    """
    the and of for at in on to a an
    medical health center centre hospital clinic school church cathedral
    chapel abbey monastery temple mosque synagogue library museum university
    college institute academy foundation association organization office
    park garden zoo aquarium stadium arena
    """.split()
)
OFFICIAL_WEBSITE_BLOCKED_HOSTS = (
    "facebook.com",
    "instagram.com",
    "twitter.com",
    "x.com",
    "youtube.com",
    "yelp.com",
    "google.com",
    "wikipedia.org",
    "linkedin.com",
    "tiktok.com",
    "pinterest.com",
    "tripadvisor.com",
    "mapquest.com",
)


def _official_website_from_cards(cards: list[dict], place_name: str) -> str:
    """Pick an official website from search cards that match the brand name."""
    tokens = [
        token
        for token in re.findall(r"[a-z0-9]+", str(place_name or "").casefold())
        if len(token) > 2 and token not in WEBSITE_BRAND_STOPWORDS
    ]
    if not tokens:
        return ""
    best = ""
    for card in cards or []:
        link = str(card.get("link") or "").strip()
        if not link.startswith(("http://", "https://")):
            continue
        parsed = urlparse(link)
        host = parsed.netloc.casefold().removeprefix("www.")
        if any(blocked in host for blocked in OFFICIAL_WEBSITE_BLOCKED_HOSTS):
            continue
        host_haystack = re.sub(r"[^a-z0-9]+", "", host)
        path_haystack = re.sub(r"[^a-z0-9]+", "", parsed.path.casefold())
        host_match = all(token in host_haystack for token in tokens)
        # A government/education site may keep the brand only in the path
        # (for example recpark.sf.gov/parks/golden-gate-park). Commercial
        # directory links often do the same, so only allow .gov/.edu paths.
        path_match = (
            all(token in path_haystack for token in tokens)
            and host.endswith((".gov", ".edu"))
        )
        if not host_match and not path_match:
            continue
        root = f"{parsed.scheme}://{parsed.netloc}/"
        if not best or len(link) < len(best):
            best = root
    return best


def _find_official_website_by_search(
    place_name: str, city: str, progress: Callable[[str], None] | None
) -> str:
    """Search the web for an organization's official website."""
    query = " ".join(
        part for part in (place_name, city, "official website") if part
    )
    _progress(
        progress,
        f"[minimum_open_search: searching for official website {query!r}]",
    )
    try:
        from .parallel_ai import parallel_ai_web_search

        cards = parallel_ai_web_search(
            query,
            num_results=5,
            on_progress=lambda text: _progress(progress, text),
        )
    except Exception as exc:
        _progress(
            progress,
            f"[minimum_open_search: official website search failed: {exc}]",
        )
        return ""
    website = _official_website_from_cards(cards, place_name)
    if website:
        _progress(
            progress,
            f"[minimum_open_search: found official website {website}]",
        )
    return website


def _find_place_website(
    place_name: str, city: str, progress: Callable[[str], None] | None
) -> tuple[str, dict]:
    """Find a website and its OSM match when the primary match lacks one."""
    for query in _website_variants(place_name, city):
        try:
            matches = geocode_locations(query, 5, extratags=True)
        except Exception:
            continue
        for match in matches:
            if not _match_in_city(match, city) or not _match_place_name(
                match, place_name
            ):
                continue
            extra = (
                match.get("extratags")
                if isinstance(match.get("extratags"), dict)
                else {}
            )
            website = str(
                extra.get("website") or extra.get("contact:website") or ""
            ).strip()
            if website:
                _progress(
                    progress,
                    f"[minimum_open_search: found official website {website}]",
                )
                return website, match
    return "", {}


def _is_contactable_place(tags: dict, geo: dict) -> bool:
    amenity = str(tags.get("amenity") or "").strip()
    if amenity in CONTACTABLE_AMENITIES:
        return True
    if tags.get("shop") or tags.get("office"):
        return True
    if str(tags.get("tourism") or "") in {"hotel", "museum", "attraction"}:
        return True
    if str(tags.get("leisure") or "") in {"sports_centre", "fitness_centre"}:
        return True
    if str(tags.get("building") or "") in {"church", "commercial", "retail"}:
        return True
    return str(geo.get("category") or "") in {
        "amenity",
        "shop",
        "office",
        "tourism",
        "leisure",
    }


WEBSITE_INTRO_MAX_CHARS = 1_600


def _website_intro_evidence(
    place_name: str,
    website: str,
    page_text: str,
    progress: Callable[[str], None] | None,
) -> list[dict]:
    """Return an introduction extracted from a place's official website."""
    website = str(website or "").strip()
    text = str(page_text or "").strip()
    if not website or not text:
        return []
    paragraphs: list[str] = []
    total = 0
    for raw_line in text.splitlines():
        line = " ".join(raw_line.split())
        if len(line) < 40:
            continue
        lowered = line.casefold()
        if any(
            noise in lowered
            for noise in (
                "accept cookies",
                "cookie policy",
                "privacy policy",
                "sign in",
                "log in",
            )
        ):
            continue
        if line in paragraphs:
            continue
        if total + len(line) > WEBSITE_INTRO_MAX_CHARS:
            break
        paragraphs.append(line)
        total += len(line)
    if not paragraphs:
        return []
    _progress(
        progress,
        f"[minimum_open_search: website introduction for {place_name!r}]",
    )
    return [
        {
            "kind": "website",
            "title": f"{place_name} official website",
            "url": website,
            "text": " ".join(paragraphs),
        }
    ]


def _is_school_context(question: str, place_name: str, tags: dict) -> bool:
    text = f"{question} {place_name}".casefold()
    if any(word in text for word in LEADERSHIP_SCHOOL_WORDS):
        return True
    return str(tags.get("amenity") or "").casefold() in {
        "school",
        "university",
        "college",
        "kindergarten",
    }


def _contact_info_evidence(
    place_name: str,
    city: str,
    tags: dict,
    geo: dict,
    progress: Callable[[str], None] | None,
    website_text_future=None,
) -> list[dict]:
    if not _is_contactable_place(tags, geo):
        return []
    contact = {
        "phone": str(tags.get("phone") or tags.get("contact:phone") or "").strip(),
        "email": str(tags.get("email") or tags.get("contact:email") or "").strip(),
        "address": "",
        "website": str(
            tags.get("website") or tags.get("contact:website") or ""
        ).strip(),
        "sources": [],
    }
    website = contact["website"]
    if website and (not contact["phone"] or not contact["email"]):
        _progress(progress, f"[minimum_open_search: reading contact page {website}]")
        page_text = ""
        if website_text_future is not None:
            try:
                page_text = website_text_future.result()
            except Exception:
                page_text = ""
        if not page_text:
            page_text = _contact_page_text(website)
        page_contact = _contact_info_from_text(page_text)
        for key in ("phone", "email", "address"):
            if not contact.get(key) and page_contact.get(key):
                contact[key] = page_contact[key]
        contact["sources"].append(website)

    if not contact["phone"] and not contact["email"]:
        query = " ".join(part for part in (place_name, city) if part).strip()
        search_query = f"{query} official website phone address" if query else place_name
        _progress(
            progress,
            f"[minimum_open_search: free contact search {search_query!r}]",
        )
        try:
            from .parallel_ai import parallel_ai_web_search

            cards = parallel_ai_web_search(
                search_query,
                num_results=5,
                on_progress=lambda text: _progress(progress, text),
            )
        except Exception as exc:
            _progress(
                progress,
                f"[minimum_open_search: free contact search failed: {exc}]",
            )
            cards = []
        for card in cards:
            text = " ".join(
                str(card.get(key) or "")
                for key in ("title", "summary", "details")
            )
            card_contact = _contact_info_from_text(text)
            for key in ("phone", "email", "address"):
                if not contact.get(key) and card_contact.get(key):
                    contact[key] = card_contact[key]
            link = str(card.get("link") or "").strip()
            if link and link not in contact["sources"]:
                contact["sources"].append(link)
            if (
                contact["phone"]
                and contact["email"]
                and contact["address"]
            ):
                break

    fields = []
    if contact["address"]:
        fields.append(f"Public listing address: {contact['address']}")
    if contact["phone"]:
        fields.append(f"Phone: {contact['phone']}")
    if contact["email"]:
        fields.append(f"Email: {contact['email']}")
    if contact["website"]:
        fields.append(f"Website: {contact['website']}")
    if not fields:
        return []
    source = contact["sources"][0] if contact["sources"] else contact["website"]
    _progress(
        progress,
        f"[minimum_open_search: contact evidence for {place_name!r}: "
        f"{len(fields)} field(s)]",
    )
    return [
        {
            "kind": "contact",
            "title": f"{place_name} contact information",
            "url": source,
            "text": " · ".join(fields),
        }
    ]



def _leadership_cache_get(key: str) -> dict:
    key = str(key or "").casefold().strip()
    if not key:
        return {}
    with LEADERSHIP_CACHE_LOCK:
        try:
            data = json.loads(LEADERSHIP_CACHE_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    entry = data.get(key)
    return entry if isinstance(entry, dict) else {}


def _leadership_cache_store(
    key: str,
    title: str,
    url: str,
    text: str,
    school_text: str = "",
) -> None:
    key = str(key or "").casefold().strip()
    if not key or not text.strip():
        return
    with LEADERSHIP_CACHE_LOCK:
        try:
            data = json.loads(LEADERSHIP_CACHE_PATH.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        data[key] = {
            "title": str(title or "").strip(),
            "url": str(url or "").strip(),
            "text": str(text or "").strip(),
            "school_text": str(school_text or "").strip(),
        }
        try:
            LEADERSHIP_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            LEADERSHIP_CACHE_PATH.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass


def _leadership_keyword(value: str) -> bool:
    lowered = str(value or "").casefold()
    for keyword in LEADERSHIP_KEYWORDS:
        folded = keyword.casefold()
        if any(ord(char) > 127 for char in folded):
            if folded in lowered:
                return True
        elif re.search(rf"\b{re.escape(folded)}\b", lowered):
            return True
    return False


def _leadership_lines(text: str) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()
    for raw_line in str(text or "").splitlines():
        line = " ".join(raw_line.split())
        if not line or len(line) > 220 or not _leadership_keyword(line):
            continue
        lowered = line.casefold()
        if any(
            noise in lowered
            for noise in (
                ">>>>>",
                "skip to content",
                "search this site",
                "embedded files",
                "page updated",
                "report abuse",
            )
        ):
            continue
        if lowered in seen:
            continue
        seen.add(lowered)
        lines.append(line)
    # English forms embedded in prose: "Name — Principal".
    for match in re.finditer(
        r"(?i)\b([A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'-]+){0,3})\s*"
        r"[-–—,]\s*(Principal|Head of School|Director|President|Chair(?:man)?)\b",
        str(text or ""),
    ):
        line = " ".join(
            (match.group(1).strip() + " — " + match.group(2).strip()).split()
        )
        if line.casefold() not in seen:
            seen.add(line.casefold())
            lines.append(line)
    return lines[:10]


def _leadership_page_invalid(html_text: str) -> bool:
    lowered = str(html_text or "").casefold()
    return any(
        marker in lowered
        for marker in (
            "site not found",
            "does not have a domain assigned",
            "this site is not published",
        )
    )


def _fetch_html_with_wayback(
    url: str, progress: Callable[[str], None] | None = None
) -> tuple[str, str]:
    url = str(url or "").strip()
    if not url.startswith(("http://", "https://")):
        return "", url

    def direct(fetch_url: str) -> str:
        try:
            response = requests.get(
                fetch_url,
                headers={
                    **chat.HTTP_HEADERS,
                    "User-Agent": MINIMUM_OPEN_SEARCH_USER_AGENT,
                    "Accept": "text/html,application/xhtml+xml",
                },
                timeout=(8, 25),
                allow_redirects=True,
            )
            response.raise_for_status()
            content_type = str(
                response.headers.get("Content-Type") or ""
            ).split(";", 1)[0].strip().lower()
            if content_type and not (
                content_type.startswith("text/")
                or content_type in {"application/xhtml+xml", "application/xml"}
            ):
                return ""
            text = response.text
            return "" if _leadership_page_invalid(text) else text
        except requests.RequestException:
            return ""

    html_text = direct(url)
    if html_text:
        return html_text, url

    _progress(progress, f"[minimum_open_search: trying Wayback for {url}]")
    archived_url = ""
    try:
        available = requests.get(
            "https://archive.org/wayback/available",
            params={"url": url},
            headers={"User-Agent": MINIMUM_OPEN_SEARCH_USER_AGENT},
            timeout=(8, 25),
        )
        available.raise_for_status()
        data = available.json()
        snapshot = data.get("archived_snapshots", {}).get("closest", {})
        if snapshot.get("available") and snapshot.get("url"):
            archived_url = str(snapshot["url"])
    except (requests.RequestException, ValueError):
        archived_url = ""

    if not archived_url:
        try:
            cdx = requests.get(
                "https://web.archive.org/cdx/search/cdx",
                params={
                    "url": url,
                    "output": "json",
                    "filter": "statuscode:200",
                    "limit": "1",
                    "fl": "timestamp,original",
                },
                headers={"User-Agent": MINIMUM_OPEN_SEARCH_USER_AGENT},
                timeout=(8, 25),
            )
            cdx.raise_for_status()
            rows = cdx.json()
            if isinstance(rows, list) and len(rows) > 1:
                timestamp, original = rows[1][0], rows[1][1]
                archived_url = (
                    f"https://web.archive.org/web/{timestamp}/{original}"
                )
        except (requests.RequestException, ValueError):
            archived_url = ""

    if not archived_url:
        return "", url
    variants = [archived_url]
    match = re.match(
        r"https?://web\.archive\.org/web/(\d+)/(.+)$", archived_url
    )
    if match:
        variants.insert(
            0,
            f"https://web.archive.org/web/{match.group(1)}id_/{match.group(2)}",
        )
    for variant in variants:
        archived_html = direct(variant)
        if archived_html:
            return archived_html, archived_url
        time.sleep(0.4)
    return "", archived_url


def _resolve_leadership_href(href: str, base_url: str) -> str:
    raw = html.unescape(str(href or "").strip())
    if not raw:
        return ""
    # A Wayback URL can wrap a Google redirect; unwrap that first so the
    # real principal page is resolved to its own archived copy.
    decoded = unquote(raw)
    redirect = re.search(
        r"https?://(?:www\.)?google\.com/url\?[^#]*?q=([^&]+)",
        decoded,
    )
    if redirect:
        return unquote(redirect.group(1))
    if raw.startswith("/web/"):
        return urljoin("https://web.archive.org", raw)
    parsed = urlparse(raw)
    if "google.com" in parsed.netloc and parsed.path == "/url":
        target = parse_qs(parsed.query).get("q", [""])[0]
        if target:
            return unquote(target)
    return urljoin(base_url, raw)


def _page_image_urls(html_text: str, base_url: str) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(
        r'(?is)<img[^>]+(?:src|data-src)=["\']([^"\']+)["\']',
        str(html_text or ""),
    ):
        url = urljoin(base_url, match.group(1).strip())
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        urls.append(url)
    return urls


def _ocr_leadership_images(
    image_urls: list[str],
    progress: Callable[[str], None] | None = None,
) -> list[str]:
    candidates = [
        url
        for url in image_urls
        if re.search(r"principal|leader|staff|committee|校長", url, re.I)
    ]
    if not candidates:
        candidates = image_urls[:4]

    def principal_order(url: str) -> int:
        match = re.search(r"principal[_-]?(\d+)", url, re.I)
        return int(match.group(1)) if match else 0

    candidates = sorted(candidates, key=principal_order, reverse=True)[:6]
    script = Path(__file__).with_name("ocr_image.swift")
    if not script.is_file():
        return []
    _progress(
        progress,
        f"[minimum_open_search: OCR leadership images: {len(candidates)}]",
    )
    lines: list[str] = []
    seen: set[str] = set()
    for image_url in candidates:
        try:
            response = requests.get(
                image_url,
                headers={"User-Agent": MINIMUM_OPEN_SEARCH_USER_AGENT},
                timeout=(8, 25),
            )
            response.raise_for_status()
        except requests.RequestException:
            continue
        suffix = Path(urlparse(image_url).path).suffix or ".jpg"
        temp_path = ""
        try:
            with tempfile.NamedTemporaryFile(
                suffix=suffix, delete=False
            ) as temp:
                temp.write(response.content)
                temp_path = temp.name
            completed = subprocess.run(
                ["swift", str(script), temp_path],
                capture_output=True,
                text=True,
                timeout=40,
            )
        except (OSError, subprocess.SubprocessError):
            completed = None
        finally:
            if temp_path:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
        if completed is None or completed.returncode != 0:
            continue
        raw_lines = [
            " ".join(line.split())
            for line in completed.stdout.splitlines()
            if line.strip()
        ]
        for index, line in enumerate(raw_lines):
            if not _leadership_keyword(line):
                continue
            combined = line
            if index + 1 < len(raw_lines) and re.fullmatch(
                r"\d{4}\s*[-–—]\s*\d{0,4}", raw_lines[index + 1]
            ):
                combined += " " + raw_lines[index + 1]
            key = combined.casefold()
            if key not in seen:
                seen.add(key)
                lines.append(combined)
    _progress(
        progress,
        f"[minimum_open_search: OCR produced {len(lines)} leadership line(s)]",
    )
    return lines[:10]


def _leadership_evidence(
    place_name: str,
    question: str,
    tags: dict,
    geo: dict,
    progress: Callable[[str], None] | None,
) -> list[dict]:
    lowered = str(question or "").casefold()
    amenity = str(tags.get("amenity") or "").casefold()
    if not (
        any(word in lowered for word in LEADERSHIP_SCHOOL_WORDS)
        or amenity in {"school", "university", "college", "kindergarten"}
    ):
        return []

    address = (
        geo.get("address") if isinstance(geo.get("address"), dict) else {}
    )
    city = str(
        address.get("city")
        or address.get("town")
        or address.get("village")
        or ""
    ).strip()
    cache_key = (
        f"{place_name}|{city}".casefold().strip()
        if city
        else place_name.casefold().strip()
    )
    cached = _leadership_cache_get(cache_key)
    cached_text = " ".join(
        str(cached.get(key) or "")
        for key in ("title", "url", "text", "school_text")
    ).casefold()
    if city and city.casefold() not in cached_text:
        cached = {}
    if cached.get("text"):
        _progress(
            progress,
            f"[minimum_open_search: cached leadership for {place_name!r}]",
        )
        result = [
            {
                "kind": "leadership",
                "title": str(
                    cached.get("title") or f"{place_name} leadership"
                ),
                "url": str(cached.get("url") or ""),
                "text": str(cached.get("text") or ""),
            }
        ]
        if cached.get("school_text"):
            result.append(
                {
                    "kind": "school",
                    "title": f"{place_name} school profile",
                    "url": str(cached.get("url") or ""),
                    "text": str(cached.get("school_text") or ""),
                }
            )
        return result

    search_query = " ".join(
        part
        for part in (
            place_name,
            city,
            "principal leadership staff committee",
        )
        if part
    ).strip()
    _progress(
        progress,
        f"[minimum_open_search: free leadership search {search_query!r}]",
    )
    try:
        from .parallel_ai import parallel_ai_web_search

        cards = parallel_ai_web_search(
            search_query,
            num_results=8,
            on_progress=lambda text: _progress(progress, text),
        )
    except Exception as exc:
        _progress(
            progress,
            f"[minimum_open_search: leadership search failed: {exc}]",
        )
        cards = []

    school_facts: list[str] = []
    for card in cards:
        text = " ".join(
            str(card.get(key) or "")
            for key in ("title", "summary", "details")
        )
        for pattern in (
            r"(?i)\bEstablished\s+\d{4}\b[^.]{0,80}",
            r"(?i)\bserves\s+\d+\s+(?:co[–-]ed\s+)?students\b[^.]{0,80}",
            r"(?i)\bstudent[–-]teacher\s+ratio\s+\d+:\d+\b",
            r"(?i)\b(?:Presbyterian|Christian|Catholic|Jewish|Islamic)\s+orientation\b",
            r"(?i)\bgrades?\s+(?:Kindergarten|K)[^.]{0,40}",
        ):
            for match in re.finditer(pattern, text):
                value = " ".join(match.group(0).split())
                if value and value.casefold() not in {
                    item.casefold() for item in school_facts
                }:
                    school_facts.append(value)

    for card in cards:
        text = " ".join(
            str(card.get(key) or "")
            for key in ("title", "summary", "details")
        )
        card_link = str(card.get("link") or "").strip()
        if not _leadership_keyword(text) and not _leadership_keyword(card_link):
            continue
        html_text, final_url = _fetch_html_with_wayback(card_link, progress)
        if not html_text:
            continue
        page_text = _map_plain_text(html_text)
        if city and city.casefold() not in (
            page_text + " " + final_url
        ).casefold():
            _progress(
                progress,
                f"[minimum_open_search: skipped leadership page outside "
                f"{city!r}: {final_url or card_link}]",
            )
            continue
        lines = _leadership_lines(page_text)
        if not lines:
            images = _page_image_urls(html_text, final_url)
            lines.extend(_ocr_leadership_images(images, progress))
        # Follow one principal/leadership/committee link when the page itself
        # only contains a menu entry (for example CHCAUSA's image gallery).
        if not lines:
            candidates: list[tuple[int, str, str]] = []
            for anchor in re.finditer(
                r'(?is)<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
                html_text,
            ):
                href = _resolve_leadership_href(anchor.group(1), final_url)
                label = _map_plain_text(anchor.group(2))
                if not href or not _leadership_keyword(label):
                    continue
                if re.search(r"(?i)principal|head of school|校長", label):
                    priority = 3
                elif re.search(
                    r"(?i)committee|staff|leadership|faculty|administrat|"
                    r"校董|校監",
                    label,
                ):
                    priority = 2
                else:
                    priority = 1
                candidates.append((priority, href, label))
            candidates.sort(key=lambda item: -item[0])
            followed = 0
            seen_links: set[str] = set()
            for _priority, href, _label in candidates:
                if href in seen_links:
                    continue
                seen_links.add(href)
                followed += 1
                if followed > 3:
                    break
                child_html, child_url = _fetch_html_with_wayback(
                    href, progress
                )
                if not child_html:
                    continue
                lines.extend(
                    _leadership_lines(_map_plain_text(child_html))
                )
                if not lines:
                    lines.extend(
                        _ocr_leadership_images(
                            _page_image_urls(child_html, child_url),
                            progress,
                        )
                    )
                if lines:
                    final_url = child_url
                    break
        if lines:
            leadership_text = " · ".join(lines)
            school_text = " · ".join(school_facts)
            _leadership_cache_store(
                cache_key,
                f"{place_name} leadership",
                final_url or card_link,
                leadership_text,
                school_text,
            )
            _progress(
                progress,
                f"[minimum_open_search: leadership evidence for "
                f"{place_name!r}: {len(lines)} line(s)]",
            )
            return [
                {
                    "kind": "leadership",
                    "title": f"{place_name} leadership",
                    "url": final_url or card_link,
                    "text": leadership_text,
                }
            ] + (
                [
                    {
                        "kind": "school",
                        "title": f"{place_name} school profile",
                        "url": card_link,
                        "text": school_text,
                    }
                ]
                if school_text
                else []
            )

    if school_facts:
        return [
            {
                "kind": "school",
                "title": f"{place_name} school profile",
                "url": str(cards[0].get("link") or "") if cards else "",
                "text": " · ".join(school_facts),
            }
        ]
    return []


def _osm_element_tags(osm_type: str, osm_id: object) -> dict:
    osm_type = str(osm_type or "").strip().lower()
    if osm_type not in {"node", "way", "relation"} or osm_id is None:
        return {}
    try:
        identifier = int(osm_id)
    except (TypeError, ValueError):
        return {}
    query = (
        "[out:json][timeout:25];\n"
        f"{osm_type}({identifier});\n"
        "out center tags;"
    )
    for endpoint in OVERPASS_API_URLS:
        try:
            response = requests.get(
                endpoint,
                params={"data": query},
                headers={
                    **chat.HTTP_HEADERS,
                    "User-Agent": MAP_USER_AGENT,
                },
                timeout=(8, 35),
            )
            response.raise_for_status()
            data = response.json()
        except (requests.RequestException, ValueError):
            continue
        elements = data.get("elements") if isinstance(data, dict) else None
        if not isinstance(elements, list) or not elements:
            continue
        element = elements[0]
        if not isinstance(element, dict):
            continue
        tags = element.get("tags")
        return dict(tags) if isinstance(tags, dict) else {}
    return {}


def _address_context_pages(geo: dict) -> list[dict]:
    """Return Wikipedia context for the geocoded neighborhood/city."""
    address = geo.get("address") if isinstance(geo.get("address"), dict) else {}
    suburb = (
        address.get("suburb")
        or address.get("neighbourhood")
        or address.get("district")
        or address.get("town")
        or address.get("village")
    )
    city = (
        address.get("city")
        or address.get("town")
        or address.get("village")
    )
    queries: list[str] = []
    if suburb and city:
        queries.append(f"{suburb}, {city}")
    elif suburb:
        queries.append(str(suburb))
    elif city:
        queries.append(str(city))
    entries: list[dict] = []
    for query in queries:
        try:
            hits = _wikipedia_search(query, limit=3)
        except Exception:
            continue
        for hit in hits:
            title = str(hit.get("title") or "").strip()
            if not title:
                continue
            try:
                summary = _wikipedia_summary(title)
            except Exception:
                continue
            if summary.get("type") != "standard":
                continue
            extract = " ".join(str(summary.get("extract") or "").split())
            if not extract:
                continue
            url = (
                summary.get("content_urls", {})
                .get("desktop", {})
                .get("page")
                or f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'), safe='')}"
            )
            entries.append(
                {
                    "title": str(summary.get("title") or title),
                    "url": url,
                    "text": extract,
                }
            )
            break
        if entries:
            break
    return entries


def _location_evidence(
    route: dict,
    progress: Callable[[str], None] | None,
) -> list[dict]:
    """Return evidence about a named place, not just places nearby."""
    query = str(route.get("location_query") or "").strip()
    if not query:
        return []
    _progress(
        progress,
        f"[minimum_open_search: locating {query!r}]",
    )
    tokens = _location_tokens(query)
    evidence: list[dict] = []
    seen_titles: set[str] = set()

    def add_wikipedia(
        title: str, url: str, text: str, kind: str = "wikipedia"
    ) -> None:
        title = " ".join(str(title or "").split())
        text = " ".join(str(text or "").split())
        key = title.casefold()
        if not title or not text or key in seen_titles:
            return
        if key.startswith("list of "):
            return
        seen_titles.add(key)
        evidence.append(
            {
                "kind": kind,
                "title": title,
                "url": str(url or "").strip(),
                "text": text,
            }
        )

    core_query = query.split(",", 1)[0].strip()
    core_candidates = [core_query]
    if core_query.islower():
        titled = core_query.title()
        if titled.casefold() != core_query.casefold():
            core_candidates.insert(0, titled)

    with ThreadPoolExecutor(max_workers=6) as pool:
        summary_future = pool.submit(_wikipedia_summary, query)
        geo_future = pool.submit(
            geocode_location, query, extratags=True
        )
        core_futures = []
        if core_query and core_query.casefold() != query.casefold():
            core_futures = [
                (candidate, pool.submit(_wikipedia_summary, candidate))
                for candidate in core_candidates
            ]

        # Start the slow independent web/contact work as soon as the fast
        # geocode returns, instead of waiting for the Wikipedia summary.
        geo: dict = {}
        try:
            geo = geo_future.result()
        except Exception as exc:
            _progress(
                progress,
                f"[minimum_open_search: geocoding failed for {query!r}: {exc}]",
            )

        contact_future = None
        leadership_future = None
        nearby_future = None
        context_future = None
        website_future = None
        locations_future = None
        website = ""
        place_name = query.split(",", 1)[0].strip()
        city = ""
        tags: dict = {}
        if geo:
            latitude = float(geo["latitude"])
            longitude = float(geo["longitude"])
            tags = (
                geo.get("extratags")
                if isinstance(geo.get("extratags"), dict)
                else {}
            )
            address = (
                geo.get("address") if isinstance(geo.get("address"), dict) else {}
            )
            city = str(
                address.get("city")
                or address.get("town")
                or address.get("village")
                or ""
            ).strip()
            place_name = str(
                tags.get("name")
                or str(geo.get("display_name") or query).split(",", 1)[0]
            ).strip()

            website = str(
                tags.get("website") or tags.get("contact:website") or ""
            ).strip()
            if not website:
                website, preferred = _find_place_website(
                    place_name, city, progress
                )
                if preferred:
                    geo = preferred
                    latitude = float(geo["latitude"])
                    longitude = float(geo["longitude"])
                    tags = (
                        geo.get("extratags")
                        if isinstance(geo.get("extratags"), dict)
                        else {}
                    )
                    address = (
                        geo.get("address")
                        if isinstance(geo.get("address"), dict)
                        else {}
                    )
                    city = str(
                        address.get("city")
                        or address.get("town")
                        or address.get("village")
                        or ""
                    ).strip()
                    place_name = str(
                        tags.get("name")
                        or str(geo.get("display_name") or query).split(",", 1)[0]
                    ).strip()
            if not website and _looks_like_organization_phrase(query):
                website = _find_official_website_by_search(
                    place_name, city, progress
                )
            if website:
                tags = dict(tags)
                tags["website"] = website

            details = [
                f"Geocoded location: {geo.get('display_name') or query}",
                f"Coordinates: {latitude:.6f}, {longitude:.6f}",
            ]
            if tags:
                name = str(tags.get("name") or "").strip()
                if name:
                    details.append(f"Name: {name}")
                for key in ("amenity", "tourism", "leisure", "natural", "historic"):
                    value = str(tags.get(key) or "").strip()
                    if value:
                        details.append(
                            f"Type: {value.replace('_', ' ').title()}"
                        )
                        break
                for key, label in (
                    ("operator", "Operator"),
                    ("operator:type", "Operator type"),
                    ("religion", "Religion"),
                    ("denomination", "Denomination"),
                    ("building", "Building"),
                    ("isced:level", "Education level"),
                    ("grades", "Grades"),
                    ("capacity", "Capacity"),
                ):
                    value = str(tags.get(key) or "").strip()
                    if value:
                        details.append(
                            f"{label}: {value.replace('_', ' ').title()}"
                        )
                address_text = " ".join(
                    value
                    for value in (
                        str(tags.get("addr:housenumber") or "").strip(),
                        str(tags.get("addr:street") or "").strip(),
                        str(tags.get("addr:city") or "").strip(),
                        str(tags.get("addr:state") or "").strip(),
                        str(tags.get("addr:postcode") or "").strip(),
                    )
                    if value
                )
                if address_text:
                    details.append(f"Address: {address_text}")
                if tags.get("phone"):
                    details.append(f"Phone: {tags['phone']}")
                if tags.get("website"):
                    details.append(f"Website: {tags['website']}")
                if tags.get("opening_hours"):
                    details.append(
                        f"Opening hours: {tags['opening_hours']}"
                    )
            evidence.append(
                {
                    "kind": "location",
                    "title": str(geo.get("display_name") or query),
                    "url": (
                        f"https://www.openstreetmap.org/{geo.get('osm_type')}/"
                        f"{geo.get('osm_id')}"
                        if geo.get("osm_type") and geo.get("osm_id")
                        else "https://www.openstreetmap.org/"
                    ),
                    "text": " · ".join(details),
                }
            )
            if website:
                website_future = pool.submit(_contact_page_text, website)
                if _asks_for_location_list(
                    str(route.get("question") or "")
                ):
                    locations_future = pool.submit(
                        _website_location_evidence,
                        place_name,
                        website,
                        progress,
                    )
            contact_future = pool.submit(
                _contact_info_evidence,
                place_name,
                city,
                tags,
                geo,
                progress,
                website_future,
            )
            leadership_future = pool.submit(
                _leadership_evidence,
                place_name,
                query,
                tags,
                geo,
                progress,
            )
            nearby_future = pool.submit(
                search_wikipedia_nearby,
                latitude,
                longitude,
                2_500,
                30,
            )
            context_future = pool.submit(_address_context_pages, geo)

        # Wait for the summary and core-name summary, both started above.
        summary: dict = {}
        try:
            summary = summary_future.result()
        except Exception as exc:
            _progress(
                progress,
                f"[minimum_open_search: Wikipedia summary failed for "
                f"{query!r}: {exc}]",
            )

        summary_type = str(summary.get("type") or "")
        summary_title = str(summary.get("title") or "").strip()
        summary_extract = " ".join(
            str(summary.get("extract") or "").split()
        )
        title_matches_tokens = bool(
            tokens
            and any(token in summary_title.casefold() for token in tokens)
        )
        direct_place = (
            summary_type == "standard"
            and _summary_is_place(summary)
            and (not tokens or title_matches_tokens)
        )
        if direct_place or (
            summary_type == "disambiguation" and summary_extract
        ):
            page_url = (
                summary.get("content_urls", {})
                .get("desktop", {})
                .get("page")
                or f"https://en.wikipedia.org/wiki/{quote(summary_title.replace(' ', '_'), safe='')}"
            )
            add_wikipedia(summary_title, page_url, summary_extract)

        for core_candidate, core_future in core_futures:
            try:
                core_summary = core_future.result()
            except Exception:
                continue
            core_extract = " ".join(
                str(core_summary.get("extract") or "").split()
            )
            if core_extract and str(core_summary.get("type") or "") in {
                "standard",
                "disambiguation",
            }:
                core_title = str(
                    core_summary.get("title") or core_candidate
                ).strip()
                core_url = (
                    core_summary.get("content_urls", {})
                    .get("desktop", {})
                    .get("page")
                    or f"https://en.wikipedia.org/wiki/{quote(core_title.replace(' ', '_'), safe='')}"
                )
                add_wikipedia(core_title, core_url, core_extract)
                break

        if contact_future is not None:
            try:
                evidence.extend(contact_future.result())
            except Exception as exc:
                _progress(
                    progress,
                    f"[minimum_open_search: contact lookup failed: {exc}]",
                )

        if website_future is not None:
            try:
                page_text = website_future.result()
            except Exception:
                page_text = ""
            evidence.extend(
                _website_intro_evidence(
                    place_name, website, page_text, progress
                )
            )

        if locations_future is not None:
            try:
                location_items = locations_future.result(timeout=45)
                evidence.extend(location_items)
                if location_items:
                    address_info = (
                        geo.get("address")
                        if isinstance(geo.get("address"), dict)
                        else {}
                    )
                    house_number = str(
                        address_info.get("house_number") or ""
                    ).strip()
                    road = str(address_info.get("road") or "").strip()
                    listed = " ".join(
                        str(item.get("text") or "")
                        for item in location_items
                    ).casefold()
                    if (
                        house_number
                        and road
                        and house_number.casefold() in listed
                        and road.casefold() in listed
                    ):
                        # The official location list already contains the
                        # geocoded main site; drop the separate pin so the
                        # answer does not report the same address twice.
                        evidence = [
                            item
                            for item in evidence
                            if item.get("kind") != "location"
                        ]
            except Exception as exc:
                _progress(
                    progress,
                    f"[minimum_open_search: location-page lookup failed: {exc}]",
                )

        if leadership_future is not None:
            try:
                evidence.extend(leadership_future.result(timeout=45))
            except Exception as exc:
                _progress(
                    progress,
                    f"[minimum_open_search: leadership lookup failed: {exc}]",
                )

        pages: list[dict] = []
        if nearby_future is not None:
            try:
                pages = nearby_future.result()
            except Exception as exc:
                _progress(
                    progress,
                    f"[minimum_open_search: nearby Wikipedia lookup failed: {exc}]",
                )

        added = 0
        if geo and (
            not direct_place
            or summary_type == "disambiguation"
            or "," in query
        ):
            for page in pages:
                title = str(page.get("title") or "").strip()
                description = str(page.get("description") or "")
                extract = " ".join(str(page.get("extract") or "").split())
                text = " ".join((title, description, extract)).casefold()
                if tokens and not any(token in text for token in tokens):
                    continue
                if not extract:
                    continue
                add_wikipedia(
                    title,
                    str(page.get("link") or ""),
                    extract,
                )
                added += 1
                if added >= 6:
                    break

        if geo and added == 0 and not direct_place:
            context_entries: list[dict] = []
            if context_future is not None:
                try:
                    context_entries = context_future.result()
                except Exception:
                    context_entries = []
            for entry in context_entries:
                add_wikipedia(
                    str(entry.get("title") or ""),
                    str(entry.get("url") or ""),
                    str(entry.get("text") or ""),
                    kind="wikipedia_context",
                )
            if not context_entries:
                context_added = 0
                for page in pages:
                    title = str(page.get("title") or "").strip()
                    extract = " ".join(
                        str(page.get("extract") or "").split()
                    )
                    if not title or not extract:
                        continue
                    add_wikipedia(
                        title,
                        str(page.get("link") or ""),
                        extract,
                        kind="wikipedia_context",
                    )
                    context_added += 1
                    if context_added >= 2:
                        break

    if not evidence:
        return []
    _progress(
        progress,
        f"[minimum_open_search: location evidence for {query!r}: "
        f"{len(evidence)} item(s)]",
    )
    return evidence


def _office_evidence(
    route: dict,
    progress: Callable[[str], None] | None,
) -> list[dict]:
    """Return headquarters/office evidence for an organization."""
    entity = str(route.get("office_entity") or "").strip()
    if not entity:
        return []
    _progress(progress, f"[minimum_open_search: office lookup {entity!r}]")
    evidence: list[dict] = []
    wiki_title = ""
    try:
        hits = _wikipedia_search(entity, limit=3)
    except Exception:
        hits = []
    for hit in hits:
        title = str(hit.get("title") or "").strip()
        if not title:
            continue
        try:
            summary = _wikipedia_summary(title)
        except Exception:
            continue
        if summary.get("type") != "standard":
            continue
        extract = " ".join(str(summary.get("extract") or "").split())
        if not extract:
            continue
        # Keep the first plausible organization article.
        title_key = _restaurant_match_key(title)
        entity_key = _restaurant_match_key(entity)
        if entity_key and entity_key not in title_key and title_key not in entity_key:
            continue
        wiki_title = str(summary.get("title") or title)
        page_url = (
            summary.get("content_urls", {})
            .get("desktop", {})
            .get("page")
            or f"https://en.wikipedia.org/wiki/{quote(wiki_title.replace(' ', '_'), safe='')}"
        )
        evidence.append(
            {
                "kind": "wikipedia",
                "title": wiki_title,
                "url": str(page_url),
                "text": extract,
            }
        )
        qid = str(summary.get("wikibase_item") or "").strip()
        if qid:
            try:
                hq = _wikidata_claim(qid, "P159")
            except Exception:
                hq = ""
            if hq:
                label = _wikidata_label(hq) if hq.startswith("Q") else hq
                if label:
                    evidence.append(
                        {
                            "kind": "wikidata",
                            "title": f"{wiki_title} — headquarters location (P159)",
                            "url": WIKIDATA_ENTITY_URL + qid,
                            "text": label,
                        }
                    )
        break

    search_query = f"{entity} headquarters office address"
    _progress(
        progress,
        f"[minimum_open_search: free office search {search_query!r}]",
    )
    try:
        from .parallel_ai import parallel_ai_web_search

        cards = parallel_ai_web_search(
            search_query,
            num_results=5,
            on_progress=lambda text: _progress(progress, text),
        )
    except Exception as exc:
        _progress(
            progress,
            f"[minimum_open_search: office search failed: {exc}]",
        )
        cards = []
    address = ""
    source = ""
    for card in cards:
        text = " ".join(
            str(card.get(key) or "")
            for key in ("title", "summary", "details")
        )
        contact = _contact_info_from_text(text)
        if contact.get("address"):
            address = contact["address"]
            source = str(card.get("link") or "").strip()
            break
    if not address:
        for card in cards[:2]:
            link = str(card.get("link") or "").strip()
            if not link:
                continue
            contact = _contact_info_from_text(_contact_page_text(link))
            if contact.get("address"):
                address = contact["address"]
                source = link
                break
    if address:
        evidence.append(
            {
                "kind": "office",
                "title": f"{entity} office address",
                "url": source,
                "text": f"Public listing office address: {address}",
            }
        )
    _progress(
        progress,
        f"[minimum_open_search: office evidence for {entity!r}: "
        f"{len(evidence)} item(s)]",
    )
    return evidence


def _version_evidence(
    route: dict,
    progress: Callable[[str], None] | None,
) -> list[dict]:
    """Return the latest release from the open endoflife.date API."""
    product = str(route.get("version_product") or "").strip()
    slug = _version_slug(product)
    if not slug:
        _progress(
            progress,
            f"[minimum_open_search: no release feed matched {product!r}]",
        )
        return []
    _progress(
        progress,
        f"[minimum_open_search: endoflife.date release feed {slug!r}]",
    )
    try:
        data = _request_json_any(
            f"https://endoflife.date/api/{slug}.json", timeout=30
        )
    except Exception as exc:
        _progress(
            progress,
            f"[minimum_open_search: release feed failed: {exc}]",
        )
        return []
    if not isinstance(data, list):
        return []
    entries = [
        item
        for item in data
        if isinstance(item, dict) and str(item.get("latest") or "").strip()
    ]
    if not entries:
        return []
    entries.sort(
        key=lambda item: (
            str(item.get("releaseDate") or ""),
            str(item.get("latestReleaseDate") or ""),
        ),
        reverse=True,
    )
    newest = entries[0]
    latest = str(newest.get("latest") or "").strip()
    cycle = str(newest.get("cycle") or "").strip()
    release_date = str(newest.get("latestReleaseDate") or "").strip()
    eol = str(newest.get("eol") or "").strip()
    support = str(newest.get("support") or "").strip()
    details = [f"Latest version: {latest}"]
    if cycle:
        details.append(f"release cycle {cycle}")
    if release_date:
        details.append(f"released {release_date}")
    text = ", ".join(details) + "."
    if eol and eol is not True and eol != "false":
        text += f" End of life: {eol}."
    elif eol is True or eol == "true":
        text += " End of life: already reached."
    if support:
        text += f" Supported until: {support}."
    previous = [
        str(item.get("latest") or "").strip()
        for item in entries[1:4]
        if str(item.get("latest") or "").strip()
    ]
    if previous:
        text += " Recent previous versions: " + ", ".join(previous) + "."
    _progress(
        progress,
        f"[minimum_open_search: latest {product} version is {latest}]",
    )
    return [
        {
            "kind": "version",
            "title": f"{product} latest version",
            "url": f"https://endoflife.date/{slug}",
            "text": text,
        }
    ]


def _restaurant_evidence(
    route: dict,
    progress: Callable[[str], None] | None,
) -> list[dict]:
    """Return a named restaurant's introduction, address, and hours."""
    question = str(route.get("question") or "")
    _progress(
        progress,
        f"[minimum_open_search: restaurant lookup {question!r}]",
    )
    try:
        from .game import search_game_place_suggestions

        results = search_game_place_suggestions(question, limit=10)
    except Exception as exc:
        _progress(
            progress,
            f"[minimum_open_search: restaurant place search failed: {exc}]",
        )
        return []
    candidate = _select_restaurant_candidate(question, results)
    if not candidate:
        _progress(
            progress,
            "[minimum_open_search: no matching restaurant place found]",
        )
        return []

    display_name = str(candidate.get("display_name") or "")
    name = display_name.split(",", 1)[0].strip()
    osm_type = str(candidate.get("osm_type") or "")
    osm_id = candidate.get("osm_id")
    evidence: list[dict] = []
    latitude = candidate.get("latitude")
    longitude = candidate.get("longitude")

    detail: dict = {}
    if osm_type and osm_id is not None:
        try:
            detail = fetch_osm_restaurant(osm_type, osm_id)
        except Exception as exc:
            _progress(
                progress,
                f"[minimum_open_search: OSM restaurant detail failed: {exc}]",
            )
    if detail.get("found"):
        hours = detail.get("opening_hours")
        hours_text = (
            str(hours.get("raw") or "").strip()
            if isinstance(hours, dict)
            else str(hours or "").strip()
        )
        cuisine = detail.get("cuisine")
        if isinstance(cuisine, list):
            cuisine_text = ", ".join(str(value) for value in cuisine if value)
        else:
            cuisine_text = str(cuisine or "")
        fields = [f"Name: {detail.get('name') or name}"]
        if cuisine_text:
            fields.append(f"Cuisine: {cuisine_text}")
        if detail.get("address"):
            fields.append(f"Address: {detail['address']}")
        if hours_text:
            fields.append(f"Opening hours: {hours_text}")
        else:
            fields.append("Opening hours: not listed in OpenStreetMap")
        if detail.get("phone"):
            fields.append(f"Phone: {detail['phone']}")
        if detail.get("website"):
            fields.append(f"Website: {detail['website']}")
        if detail.get("coordinates"):
            fields.append(f"Coordinates: {detail['coordinates']}")
        evidence.append(
            {
                "kind": "restaurant",
                "title": str(detail.get("name") or name),
                "url": str(detail.get("url") or ""),
                "text": " · ".join(fields),
            }
        )
        latitude = detail.get("latitude", latitude)
        longitude = detail.get("longitude", longitude)
    else:
        address = candidate.get("address")
        if isinstance(address, dict):
            address_text = ", ".join(
                str(address.get(key) or "")
                for key in ("house_number", "street", "city", "state", "postcode", "country")
                if address.get(key)
            )
        else:
            address_text = display_name
        fields = [f"Name: {name}"]
        if address_text:
            fields.append(f"Address: {address_text}")
        if latitude is not None and longitude is not None:
            fields.append(f"Coordinates: {latitude}, {longitude}")
        evidence.append(
            {
                "kind": "restaurant",
                "title": name,
                "url": (
                    f"https://www.openstreetmap.org/{osm_type}/{osm_id}"
                    if osm_type and osm_id is not None
                    else ""
                ),
                "text": " · ".join(fields),
            }
        )

    # Wikipedia introduction, when the restaurant has an article.
    wiki_name = name
    wiki_queries = [wiki_name]
    for suffix in (" Restaurant", " Cafe", " Café", " Bar"):
        if wiki_name.casefold().endswith(suffix.casefold()):
            wiki_queries.append(wiki_name[: -len(suffix)].strip())
            break
    for wiki_query in list(dict.fromkeys(wiki_queries)):
        try:
            hits = _wikipedia_search(wiki_query, limit=3)
        except Exception:
            continue
        for hit in hits:
            title = str(hit.get("title") or "").strip()
            if not title:
                continue
            try:
                summary = _wikipedia_summary(title)
            except Exception:
                continue
            if summary.get("type") != "standard":
                continue
            extract = " ".join(str(summary.get("extract") or "").split())
            if not extract:
                continue
            title_key = _restaurant_match_key(title)
            name_key = _restaurant_match_key(name)
            if not (
                title_key in name_key
                or name_key in title_key
                or any(token in title_key for token in _restaurant_match_key(question).split())
            ):
                continue
            page_url = (
                summary.get("content_urls", {})
                .get("desktop", {})
                .get("page")
                or f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'), safe='')}"
            )
            evidence.append(
                {
                    "kind": "wikipedia",
                    "title": str(summary.get("title") or title),
                    "url": str(page_url),
                    "text": extract,
                }
            )
            break
        if any(item["kind"] == "wikipedia" for item in evidence):
            break

    if yelp_api_key() and latitude is not None and longitude is not None:
        try:
            yelp = fetch_yelp_restaurant(
                float(latitude), float(longitude), name
            )
        except Exception as exc:
            _progress(
                progress,
                f"[minimum_open_search: Yelp enrichment failed: {exc}]",
            )
            yelp = {}
        if yelp.get("found"):
            fields = [f"Name: {yelp.get('name') or name}"]
            if yelp.get("categories"):
                fields.append("Categories: " + ", ".join(yelp["categories"]))
            if yelp.get("address"):
                fields.append(f"Address: {yelp['address']}")
            if yelp.get("hours"):
                fields.append("Hours: " + "; ".join(yelp["hours"]))
            if yelp.get("phone"):
                fields.append(f"Phone: {yelp['phone']}")
            if yelp.get("rating") is not None:
                fields.append(
                    f"Rating: {yelp['rating']} / 5 "
                    f"({yelp.get('review_count') or 0} reviews)"
                )
            if yelp.get("price"):
                fields.append(f"Price: {yelp['price']}")
            if yelp.get("url"):
                fields.append(f"Yelp: {yelp['url']}")
            evidence.append(
                {
                    "kind": "yelp",
                    "title": str(yelp.get("name") or name),
                    "url": str(yelp.get("url") or ""),
                    "text": " · ".join(fields),
                }
            )
    else:
        _progress(
            progress,
            "[minimum_open_search: Yelp key not configured; using OSM and Wikipedia]",
        )

    _progress(
        progress,
        f"[minimum_open_search: restaurant evidence for {name!r}: "
        f"{len(evidence)} item(s)]",
    )
    return evidence


def _overpass_places(
    latitude: float,
    longitude: float,
    *,
    radius_meters: int,
    work: bool,
) -> list[dict]:
    radius = max(200, min(int(radius_meters), 5_000))
    query = (
        "[out:json][timeout:25];\n"
        "(\n"
        "  nwr[\"amenity\"~\"^(cafe|library|coworking_space)$\"]"
        f"(around:{radius},{latitude},{longitude});\n"
        "  nwr[\"office\"=\"coworking\"]"
        f"(around:{radius},{latitude},{longitude});\n"
        ");\n"
        "out center 80;"
    )
    data = None
    last_error: Exception | None = None
    for endpoint in OVERPASS_API_URLS:
        try:
            response = requests.get(
                endpoint,
                params={"data": query},
                headers={
                    **chat.HTTP_HEADERS,
                    "User-Agent": MAP_USER_AGENT,
                },
                timeout=(8, 35),
            )
            response.raise_for_status()
            data = response.json()
            break
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
    if not isinstance(data, dict):
        raise RuntimeError(f"OpenStreetMap Overpass search failed: {last_error}")

    elements = data.get("elements")
    if not isinstance(elements, list):
        raise RuntimeError("OpenStreetMap Overpass returned an unexpected response.")

    results: list[dict] = []
    for element in elements:
        if not isinstance(element, dict):
            continue
        tags = element.get("tags")
        if not isinstance(tags, dict):
            tags = {}
        name = _map_plain_text(tags.get("name"))
        if not name:
            continue
        element_latitude = element.get("lat")
        element_longitude = element.get("lon")
        if not isinstance(element_latitude, (int, float)) or not isinstance(
            element_longitude, (int, float)
        ):
            center = element.get("center")
            if isinstance(center, dict):
                element_latitude = center.get("lat")
                element_longitude = center.get("lon")
        if not isinstance(element_latitude, (int, float)) or not isinstance(
            element_longitude, (int, float)
        ):
            continue
        osm_type = str(element.get("type") or "node")
        osm_id = element.get("id")
        if osm_id is None:
            continue
        amenity = str(tags.get("amenity") or tags.get("office") or "place")
        kind = amenity.replace("_", " ").title()
        wifi = _map_plain_text(tags.get("internet_access"))
        hours = _map_plain_text(tags.get("opening_hours"))
        address = " ".join(
            value
            for value in (
                _map_plain_text(tags.get("addr:housenumber")),
                _map_plain_text(tags.get("addr:street")),
                _map_plain_text(tags.get("addr:city")),
                _map_plain_text(tags.get("addr:postcode")),
            )
            if value
        ).strip()
        website = str(
            tags.get("website") or tags.get("contact:website") or ""
        ).strip()
        distance = _haversine_meters(
            latitude,
            longitude,
            float(element_latitude),
            float(element_longitude),
        )
        score = 0
        if work:
            if wifi.casefold() in {"wlan", "wifi", "yes"}:
                score += 3
            if amenity in {"library", "coworking_space"} or tags.get("office") == "coworking":
                score += 2
            if hours:
                score += 1
        results.append(
            {
                "name": name,
                "kind": kind,
                "url": f"https://www.openstreetmap.org/{osm_type}/{osm_id}",
                "distance_m": distance,
                "distance_text": _map_distance(distance),
                "wifi": wifi,
                "hours": hours,
                "address": address,
                "website": website,
                "score": score,
            }
        )
    results.sort(key=lambda item: (-item["score"], item["distance_m"]))
    return results


def _place_evidence(
    route: dict,
    progress: Callable[[str], None] | None,
) -> list[dict]:
    location = str(route.get("location") or "").strip()
    if not location:
        return []
    _progress(
        progress,
        f"[minimum_open_search: geocoding {location!r}]",
    )
    try:
        geo = geocode_location(location)
    except Exception as exc:
        _progress(
            progress,
            f"[minimum_open_search: geocoding failed: {exc}]",
        )
        return []

    latitude = float(geo["latitude"])
    longitude = float(geo["longitude"])
    evidence: list[dict] = [
        {
            "kind": "location",
            "title": str(geo.get("display_name") or location),
            "url": (
                f"https://www.openstreetmap.org/{geo.get('osm_type')}/"
                f"{geo.get('osm_id')}"
                if geo.get("osm_type") and geo.get("osm_id")
                else "https://www.openstreetmap.org/"
            ),
            "text": (
                f"Geocoded location: {geo.get('display_name') or location}. "
                f"Coordinates: {latitude:.6f}, {longitude:.6f}."
            ),
        }
    ]

    _progress(
        progress,
        f"[minimum_open_search: Overpass places within "
        f"{MINIMUM_OPEN_SEARCH_PLACE_RADIUS_METERS} m]",
    )
    try:
        places = _overpass_places(
            latitude,
            longitude,
            radius_meters=MINIMUM_OPEN_SEARCH_PLACE_RADIUS_METERS,
            work=bool(route.get("work")),
        )
    except Exception as exc:
        _progress(
            progress,
            f"[minimum_open_search: Overpass failed: {exc}]",
        )
        places = []

    for place in places[:MINIMUM_OPEN_SEARCH_PLACE_LIMIT]:
        details = [f"Type: {place['kind']}"]
        if place["distance_text"]:
            details.append(f"Distance: {place['distance_text']}")
        if place["hours"]:
            details.append(f"Opening hours: {place['hours']}")
        if place["wifi"]:
            details.append(f"Wi-Fi: {place['wifi']}")
        if place["address"]:
            details.append(f"Address: {place['address']}")
        if place["website"]:
            details.append(f"Website: {place['website']}")
        evidence.append(
            {
                "kind": "place",
                "title": place["name"],
                "url": place["url"],
                "text": " · ".join(details),
            }
        )
    return evidence


def _format_evidence(evidence: list[dict]) -> str:
    lines: list[str] = []
    total = 0
    for index, item in enumerate(evidence, start=1):
        kind = str(item.get("kind") or "source").upper()
        title = " ".join(str(item.get("title") or "").split())
        url = str(item.get("url") or "").strip()
        text = " ".join(str(item.get("text") or "").split())
        published = str(item.get("published") or "").strip()
        header = f"[{index}] {kind}: {title}"
        if published:
            header += f" ({published})"
        block = f"{header}\nURL: {url}\n{text}".strip()
        if total + len(block) > MINIMUM_OPEN_SEARCH_MAX_EVIDENCE_CHARS:
            remaining = max(0, MINIMUM_OPEN_SEARCH_MAX_EVIDENCE_CHARS - total)
            if remaining > 200:
                lines.append(block[:remaining])
            break
        lines.append(block)
        total += len(block)
    return "\n\n".join(lines)


def format_sources(evidence: list[dict]) -> str:
    """Return the numbered source list appended to the answer."""
    if not evidence:
        return ""
    lines = ["Sources:"]
    for index, item in enumerate(evidence, start=1):
        title = " ".join(str(item.get("title") or "").split()) or "source"
        url = str(item.get("url") or "").strip()
        lines.append(f"{index}. {title} — {url}")
    return "\n".join(lines)


MINIMUM_OPEN_SEARCH_SUPPLEMENTAL_NEWS = 5


PROGRAMMING_COLLECTION_HINTS = (
    "framework",
    "frameworks",
    "library",
    "libraries",
    "package",
    "packages",
    "crate",
    "crates",
    "tool",
    "tools",
    "ecosystem",
)


def _wikipedia_matching_sections(
    full_extract: str, hints: tuple[str, ...], max_chars: int = 3_000
) -> str:
    """Return matching Wikipedia sections from a full plaintext extract."""
    text = str(full_extract or "")
    pattern = re.compile(
        r"(?ms)^==\s*([^=\n]+?)\s*==\s*\n(.*?)(?=^==\s|\Z)"
    )
    blocks: list[str] = []
    used = 0
    for match in pattern.finditer(text):
        title = " ".join(match.group(1).split())
        if not any(hint in title.casefold() for hint in hints):
            continue
        body = match.group(2).strip()
        block = f"== {title} ==\n{body}"
        if used + len(block) > max_chars:
            block = block[: max(0, max_chars - used)].rstrip()
        if block:
            blocks.append(block)
            used += len(block)
        if used >= max_chars:
            break
    return "\n\n".join(blocks)


def _related_wikipedia_evidence(
    question: str, progress: Callable[[str], None] | None
) -> list[dict]:
    """Return one related Wikipedia article for supplemental chat context."""
    query = _normalize_question(question) or " ".join(str(question or "").split())
    if not query:
        return []
    language = ""
    lowered_question = str(question or "").casefold()
    try:
        from .programming import detect_code_language

        language = detect_code_language(question)
    except Exception:
        language = ""
    collection_question = bool(
        language
        and any(
            hint in lowered_question for hint in PROGRAMMING_COLLECTION_HINTS
        )
    )
    if collection_question:
        query = f"{language} software tools frameworks"
    _progress(
        progress,
        f"[minimum_open_search: supplemental Wikipedia search {query!r}]",
    )
    try:
        hits = _wikipedia_search(query, limit=3)
    except Exception as exc:
        _progress(
            progress,
            f"[minimum_open_search: supplemental Wikipedia search failed: {exc}]",
        )
        return []
    for hit in hits:
        title = str(hit.get("title") or "").strip()
        if not title:
            continue
        try:
            summary = _wikipedia_summary(title)
        except Exception:
            continue
        if summary.get("type") != "standard":
            continue
        extract = " ".join(str(summary.get("extract") or "").split())
        if not extract:
            continue
        page_url = (
            summary.get("content_urls", {})
            .get("desktop", {})
            .get("page")
            or f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'), safe='')}"
        )
        _progress(
            progress,
            f"[minimum_open_search: supplemental Wikipedia matched {title!r}]",
        )
        result = [
            {
                "kind": "wikipedia",
                "title": str(summary.get("title") or title),
                "url": str(page_url),
                "text": extract,
            }
        ]
        if collection_question:
            try:
                full_extract = _wikipedia_full_extract(
                    str(summary.get("title") or title)
                )
            except Exception:
                full_extract = ""
            sections = _wikipedia_matching_sections(
                full_extract,
                (
                    "libraries and frameworks",
                    "web frameworks",
                    "frameworks",
                ),
            )
            if sections:
                result.append(
                    {
                        "kind": "wikipedia_detail",
                        "title": (
                            f"{summary.get('title') or title} — "
                            "libraries and frameworks"
                        ),
                        "url": str(page_url),
                        "text": sections,
                    }
                )
                _progress(
                    progress,
                    "[minimum_open_search: supplemental Wikipedia added "
                    "the libraries and frameworks section]",
                )
        return result
    return []


def _detect_programming_language(question: str) -> str:
    try:
        from .programming import detect_code_language

        return str(detect_code_language(question) or "")
    except Exception:
        return ""


def _dedupe_evidence(evidence: list[dict]) -> list[dict]:
    """Remove duplicate evidence items by kind, title, and URL."""
    seen: set[tuple[str, str, str]] = set()
    result: list[dict] = []
    for item in evidence:
        kind = str(item.get("kind") or "")
        title = " ".join(str(item.get("title") or "").split()).casefold()
        url = str(item.get("url") or "").strip().casefold()
        text_key = " ".join(str(item.get("text") or "")[:160].split()).casefold()
        key = (kind, title, url, text_key)
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def _programming_documentation_evidence(
    question: str, progress: Callable[[str], None] | None
) -> list[dict]:
    """Return official documentation excerpts for a programming question."""
    try:
        from .programming import detect_code_language
        from .programming_docs import (
            documentation_descriptor,
            programming_docs_context,
        )

        language = detect_code_language(question)
        descriptor = documentation_descriptor(language)
        if not language or descriptor is None:
            return []
        context, stats = programming_docs_context(language, question)
    except Exception as exc:
        _progress(
            progress,
            f"[minimum_open_search: programming documentation failed: {exc}]",
        )
        return []
    if not context:
        _progress(
            progress,
            f"[minimum_open_search: no {language} documentation excerpts "
            "matched]",
        )
        return []
    _progress(
        progress,
        f"[minimum_open_search: supplemental {language} documentation "
        f"added {stats.get('excerpts', 0)} excerpt(s)]",
    )
    return [
        {
            "kind": "documentation",
            "title": f"{language} official documentation excerpts",
            "url": str(
                descriptor.get("source_url")
                or descriptor.get("reference")
                or descriptor.get("source_label")
                or ""
            ),
            "text": context,
        }
    ]


PROGRAMMING_EXPAND_QUESTION_RE = re.compile(
    r"(?i)^(?:please\s+)?(?:can\s+you\s+|could\s+you\s+)?"
    r"(?:tell\s+me\s+more\s+about|tell\s+me\s+about|more\s+about|"
    r"what\s+about)\s+(.+)$"
)


def _expand_programming_question(question: str) -> str:
    """Turn "tell me more about X" into "what is X" for a second lookup."""
    text = " ".join(str(question or "").split())
    match = PROGRAMMING_EXPAND_QUESTION_RE.match(text)
    if not match:
        return ""
    topic = match.group(1).strip(" ?.!,")
    if not topic:
        return ""
    return f"what is {topic}?"


PROGRAMMING_NEWS_STOPWORDS = frozenset(
    """
    a an the any some what which who when where why how is are was were
    do does did can could would should i we you me my our your in on at of
    for to with and or but about please tell show give find list there
    """.split()
)


def _programming_news_query(language: str, question: str) -> str:
    """Build a focused Google News query from a programming question."""
    lowered_language = str(language or "").casefold()
    language_tokens = set(
        re.findall(r"[a-z0-9+#.]+", lowered_language)
    )
    terms: list[str] = []
    for raw_token in re.findall(
        r"[A-Za-z0-9+#.]+", _knowledge_query(question)
    ):
        token = raw_token.casefold()
        if (
            len(token) < 2
            or token in PROGRAMMING_NEWS_STOPWORDS
            or token in language_tokens
        ):
            continue
        if token not in terms:
            terms.append(token)
    topic = " ".join(terms[:5])
    if not topic:
        return f'"{language}" programming language'
    if len(terms) == 1:
        topic += " programming"
    return f'"{language}" {topic}'


def _latest_google_news_evidence(
    question: str,
    progress: Callable[[str], None] | None,
    limit: int = MINIMUM_OPEN_SEARCH_SUPPLEMENTAL_NEWS,
) -> list[dict]:
    """Return the latest Google News headlines for supplemental chat context."""
    query = _normalize_question(question) or " ".join(str(question or "").split())
    if not query:
        return []
    news_query = query
    try:
        from .programming import detect_code_language

        language = detect_code_language(question)
        if language:
            news_query = _programming_news_query(language, question)
    except Exception:
        pass
    _progress(
        progress,
        f"[minimum_open_search: supplemental Google News search "
        f"{news_query!r}]",
    )
    try:
        items = _run_news_feed(news_query, max(1, int(limit)))
    except Exception as exc:
        _progress(
            progress,
            f"[minimum_open_search: supplemental Google News failed: {exc}]",
        )
        return []
    items = _dedupe_news_items(items)
    evidence: list[dict] = []
    for item in items:
        title = " ".join(str(item.get("title") or "").split())
        link = str(item.get("link") or "").strip()
        if not title or not link:
            continue
        _progress(
            progress,
            f"[minimum_open_search: news url: {link}]",
        )
        fields = []
        source = str(item.get("source") or "").strip()
        published = str(item.get("published") or "").strip()
        summary = " ".join(str(item.get("summary") or "").split())
        if source:
            fields.append(f"Source: {source}")
        if published:
            fields.append(f"Published: {published}")
        if summary:
            fields.append(f"Summary: {summary[:400]}")
        evidence.append(
            {
                "kind": "news",
                "title": title,
                "url": link,
                "text": " · ".join(fields) or "Headline only.",
            }
        )
        if len(evidence) >= limit:
            break
    if evidence:
        _progress(
            progress,
            f"[minimum_open_search: supplemental Google News added "
            f"{len(evidence)} headline(s)]",
        )
    return evidence


def gather_evidence(
    question: str,
    *,
    memory: str = "",
    on_progress: Callable[[str], None] | None = None,
) -> dict:
    """Retrieve evidence and build the grounded answer prompt."""
    route = classify_question(question)
    _progress(
        on_progress,
        "[minimum_open_search: route "
        f"{route['intent']} · query {route['search_query']!r}"
        + (
            f" · location {route['location']!r}"
            if route.get("location")
            else ""
        )
        + (
            f" · named place {route['location_query']!r}"
            if route.get("location_query")
            and route["intent"] == "location"
            else ""
        )
        + "]",
    )

    evidence: list[dict] = []
    if route["intent"] == "news":
        evidence = _news_evidence(route, on_progress)
    elif route["intent"] == "knowledge":
        evidence = _knowledge_evidence(route, on_progress)
    elif route["intent"] == "doctors":
        evidence = _doctor_evidence(route, on_progress)
    elif route["intent"] == "location":
        evidence = _location_evidence(route, on_progress)
    elif route["intent"] == "latest_version":
        evidence = _version_evidence(route, on_progress)
    elif route["intent"] == "restaurant":
        evidence = _restaurant_evidence(route, on_progress)
    elif route["intent"] == "office":
        evidence = _office_evidence(route, on_progress)
    else:
        evidence = _place_evidence(route, on_progress)

    if not evidence and route["intent"] == "office":
        knowledge_route = dict(route)
        knowledge_route["knowledge_query"] = str(
            route.get("office_entity") or ""
        )
        evidence = _knowledge_evidence(knowledge_route, on_progress)
        if not evidence:
            evidence = _news_evidence(route, on_progress)
    elif not evidence and route["intent"] == "restaurant":
        knowledge_route = dict(route)
        knowledge_route["knowledge_query"] = _normalize_question(
            str(route.get("question") or "")
        )
        _progress(
            on_progress,
            "[minimum_open_search: restaurant lookup found nothing; trying "
            "a general Wikipedia/Wikidata lookup]",
        )
        evidence = _knowledge_evidence(knowledge_route, on_progress)
        if not evidence:
            evidence = _news_evidence(route, on_progress)
    elif not evidence and route["intent"] == "location":
        knowledge_route = dict(route)
        knowledge_route["knowledge_query"] = (
            str(route.get("location_query") or "")
            or str(route.get("knowledge_query") or "")
        )
        _progress(
            on_progress,
            "[minimum_open_search: location lookup found nothing; trying "
            "a general Wikipedia/Wikidata lookup]",
        )
        evidence = _knowledge_evidence(knowledge_route, on_progress)
        if not evidence:
            evidence = _news_evidence(route, on_progress)
    elif not evidence and route["intent"] in {"place", "combo"}:
        location_route = dict(route)
        location_route["knowledge_query"] = str(route.get("location") or "")
        _progress(
            on_progress,
            "[minimum_open_search: place lookup failed; trying Wikipedia "
            "for the location]",
        )
        evidence = _knowledge_evidence(location_route, on_progress)
        if not evidence:
            _progress(
                on_progress,
                "[minimum_open_search: trying Google News as a fallback]",
            )
            evidence = _news_evidence(route, on_progress)
    elif not evidence and route["intent"] != "news":
        _progress(
            on_progress,
            "[minimum_open_search: no evidence from the primary route; "
            "trying Google News as a fallback]",
        )
        evidence = _news_evidence(route, on_progress)
    if not evidence and route["intent"] != "knowledge":
        _progress(
            on_progress,
            "[minimum_open_search: trying Wikipedia/Wikidata as a fallback]",
        )
        evidence = _knowledge_evidence(route, on_progress)

    has_location_evidence = any(
        item.get("kind") in {"location", "locations"} for item in evidence
    )
    if (
        not has_location_evidence
        and not any(item.get("kind") == "leadership" for item in evidence)
    ):
        school_name = _school_name_for_question(question)
        if school_name:
            _progress(
                on_progress,
                f"[minimum_open_search: school leadership fallback for "
                f"{school_name!r}]",
            )
            try:
                evidence.extend(
                    _leadership_evidence(
                        school_name, question, {}, {}, on_progress
                    )
                )
            except Exception as exc:
                _progress(
                    on_progress,
                    f"[minimum_open_search: school leadership fallback failed: {exc}]",
                )

    # Programming questions should not keep a generic Wikipedia match that
    # has nothing to do with the named language (for example an MVVM article
    # for a Rust framework question).
    programming_language = _detect_programming_language(question)
    if programming_language:
        filtered: list[dict] = []
        for item in evidence:
            kind = str(item.get("kind") or "")
            if kind in {
                "wikipedia",
                "wikipedia_context",
                "wikipedia_detail",
            }:
                text = (
                    str(item.get("title") or "")
                    + " "
                    + str(item.get("text") or "")
                ).casefold()
                if programming_language.casefold() not in text:
                    continue
            filtered.append(item)
        evidence = filtered

    # prompts/chatgpt_like_experience.prompt: every main-chat question gets a
    # related Wikipedia article when one is found, plus up to five latest
    # Google News headlines. Run the two supplemental lookups together.
    existing_kinds = {str(item.get("kind") or "") for item in evidence}
    collection_question = bool(
        programming_language
        and any(
            hint in str(question or "").casefold()
            for hint in PROGRAMMING_COLLECTION_HINTS
        )
    )
    supplemental_questions = [question]
    if programming_language:
        expanded = _expand_programming_question(question)
        if (
            expanded
            and expanded.casefold() != question.casefold()
        ):
            supplemental_questions.append(expanded)
            _progress(
                on_progress,
                f"[minimum_open_search: also using expanded question "
                f"{expanded!r}]",
            )

    existing_news = [
        item for item in evidence if item.get("kind") == "news"
    ]
    needed_news = max(
        0, MINIMUM_OPEN_SEARCH_SUPPLEMENTAL_NEWS - len(existing_news)
    )
    wiki_futures = []
    news_futures = []
    docs_needed = not any(
        kind in existing_kinds
        for kind in ("documentation", "docs", "rust_documentation")
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        if (
            collection_question
            or len(supplemental_questions) > 1
            or not any(
                kind in existing_kinds
                for kind in (
                    "wikipedia",
                    "wikipedia_context",
                    "wikipedia_detail",
                )
            )
        ):
            wiki_futures = [
                pool.submit(_related_wikipedia_evidence, q, on_progress)
                for q in supplemental_questions
            ]
        if needed_news:
            news_futures = [
                pool.submit(
                    _latest_google_news_evidence,
                    q,
                    on_progress,
                    MINIMUM_OPEN_SEARCH_SUPPLEMENTAL_NEWS,
                )
                for q in supplemental_questions
            ]
        for future in wiki_futures:
            try:
                evidence.extend(future.result(timeout=45))
            except Exception as exc:
                _progress(
                    on_progress,
                    f"[minimum_open_search: supplemental Wikipedia failed: {exc}]",
                )
        if news_futures:
            supplemental_news: list[dict] = []
            for future in news_futures:
                try:
                    supplemental_news.extend(future.result(timeout=75))
                except Exception as exc:
                    _progress(
                        on_progress,
                        f"[minimum_open_search: supplemental Google News failed: {exc}]",
                    )
            seen_news_urls = {
                str(item.get("url") or "") for item in existing_news
            }
            seen_news_titles = {
                " ".join(str(item.get("title") or "").split()).casefold()
                for item in existing_news
            }
            news_count = len(existing_news)
            for item in supplemental_news:
                url = str(item.get("url") or "")
                title = " ".join(str(item.get("title") or "").split())
                title_key = title.casefold()
                if (
                    not url
                    or url in seen_news_urls
                    or title_key in seen_news_titles
                ):
                    continue
                evidence.append(item)
                seen_news_urls.add(url)
                seen_news_titles.add(title_key)
                news_count += 1
                if news_count >= MINIMUM_OPEN_SEARCH_SUPPLEMENTAL_NEWS:
                    break

    if docs_needed:
        # The docs-context loader is not safe to run concurrently in two
        # threads, so run these quick lookups one at a time after the pooled
        # Wikipedia/news work.
        for supplemental_question in supplemental_questions:
            try:
                evidence.extend(
                    _programming_documentation_evidence(
                        supplemental_question, on_progress
                    )
                )
            except Exception as exc:
                _progress(
                    on_progress,
                    f"[minimum_open_search: supplemental documentation failed: {exc}]",
                )

    evidence = _dedupe_evidence(evidence)
    context = _format_evidence(evidence)
    prompt = MINIMUM_OPEN_SEARCH_PROMPT.format(
        memory=memory or "(no prior conversation context)",
        context=context or "(no evidence was found)",
        question=question,
    )
    return {
        "route": route,
        "evidence": evidence,
        "prompt": prompt,
        "sources": format_sources(evidence),
    }

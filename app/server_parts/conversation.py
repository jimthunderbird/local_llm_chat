"""Follow-up rewriting and conversation memory."""

from __future__ import annotations

from .core import *
from .config import CONVERSATION_MAX_TURNS

CONVERSATION_REWRITE_PROMPT = """Decide whether the latest user question depends on the conversation, then rewrite it as a standalone question.

<conversation>
{conversation}
</conversation>

<latest_question>
{question}
</latest_question>

Rules:
- If the latest question is a follow-up that refers to the conversation, rewrite it as a standalone question.
- If the latest question contains a personal pronoun ("he", "she", "him", "her", "his", "hers", "they", "them", or "their"), it is always a follow-up. Never output UNRELATED for it.
- Replace "he", "she", "him", "her", "his", or "hers" with the person named in the conversation. Prefer the person named in the earlier *user question*, not a different person mentioned in an assistant answer.
- Replace "it" or "its" with the thing or topic being discussed.
- Replace "they" or "them" with the people or things being discussed.
- Replace "this", "that", "these", or "those" with the specific thing or things they point to.
- If the latest question is a short or elliptical follow-up (for example "why?", "and his wife?", "what about that?", or "what are the opening hours?"), turn it into a complete question about the relevant topic in the conversation.
- A question is a follow-up only when it refers to the conversation or asks for another detail about the same subject. For example, after a conversation about Nijo Market, "what are the opening hours?" and "is there parking?" are follow-ups, but "how do I cook pasta?" is not.
- If the latest question is already a complete standalone question, or it introduces a different subject or topic that is not part of the conversation (a new place, person, product, or event), output exactly UNRELATED.
- Never add a conversation entity to a question that did not refer to the conversation or ask about the same subject. For example, do not turn "what is the weather in Tokyo?" into a question about the conversation's subject.
- Keep the user's intent, wording, language, and constraints.
- Use only names and topics stated in the conversation. Do not answer the question and do not add outside facts.
Output only the standalone question on one line, or the single word UNRELATED, with no quotes, labels, or explanation.

Standalone question:"""

PRONOUN_REWRITE_PROMPT = """The latest question contains a pronoun. Replace only the pronoun with the person or thing named in the previous user question, then return the standalone question.

<previous_question>
{previous_question}
</previous_question>

<latest_question>
{question}
</latest_question>

Rules:
- The pronoun refers to the subject of the previous user question.
- Keep the latest question's wording, word order, and question word unchanged. Only replace the pronoun.
- If the pronoun is possessive ("his", "her", "their"), replace it with the name plus "'s".
- Do not answer the question and do not add outside facts.
- Output only the rewritten question on one line.

Rewritten question:"""

CONVERSATION_SUMMARY_PROMPT = """Maintain a compact running summary of an ongoing chat for future follow-up questions.

<existing_summary>
{summary}
</existing_summary>

<new_turns>
{turns}
</new_turns>

Rules:
- Merge the new turns into the existing summary. Do not repeat the same fact twice.
- Preserve names, places, dates, entities, user preferences and constraints, decisions, conclusions, open questions, and references (IDs, URLs, section names) needed to look details up again.
- Drop greetings, acknowledgements, repeated facts, raw tool output, duplicate retrieved chunks, and abandoned speculation.
- Do not add facts that are not stated in the existing summary or the new turns.
- Use short bullet points and at most 250 words.
- Output only the updated summary, with no heading, label, or explanation.

Updated summary:"""

CONVERSATION_UNRELATED = "unrelated"

# A short question is ambiguous: it may be an elliptical follow-up even when it
# contains no pronoun. Content words are counted without the words that almost
# every question uses. Longer questions carry enough topic words to be treated
# as standalone, which avoids a model call on every turn.
FOLLOW_UP_MAX_CONTENT_WORDS = 6

CONVERSATION_STOPWORDS = frozenset(
    "a an the and or but if then than that this these those there here "
    "what which who whom whose when where why how is are was were be been "
    "being do does did done have has had can could should would will may "
    "might must shall to of in on at for from with about into over after "
    "before under between during any some all more most other another "
    "such only just also very much many few own same so not no nor too "
    "i me my we us you your he him his she her it its they them their "
    "theirs please tell give show list find get".split()
)

class ConversationResolution(NamedTuple):
    """Result of interpreting one question against the recent conversation."""

    question: str
    is_follow_up: bool = False
    is_unrelated: bool = False
    tier: str = "none"
    model: str = ""
    validated: bool = True

def conversation_content_terms(text: str) -> set[str]:
    """Return the topic-bearing terms of a question or answer."""
    return {
        token
        for token in chat.tokenize(text)
        if len(token) > 1 and token not in CONVERSATION_STOPWORDS
    }

def conversation_overlap_ratio(question: str, turns: list[dict]) -> float:
    """Return the strongest topic overlap between a question and recent questions.

    The ratio is measured against the smaller of the two questions, so a single
    generic shared word (for example "market" in an unrelated question) does
    not dominate a longer question.
    """
    if not turns:
        return 0.0
    question_terms = conversation_content_terms(question)
    if not question_terms:
        return 1.0
    best = 0.0
    for turn in turns:
        asked = str(
            turn.get("resolved_question") or turn.get("question") or ""
        )
        asked_terms = conversation_content_terms(asked)
        if not asked_terms:
            continue
        shared = question_terms & asked_terms
        if not shared:
            continue
        best = max(
            best, len(shared) / min(len(question_terms), len(asked_terms))
        )
    return best

def question_relates_to_conversation(
    question: str, turns: list[dict], summary: str = ""
) -> bool:
    """Return True when a question shares a substantial topic with memory.

    The comparison deliberately uses the previous *questions* and the curated
    running summary, not the previous answers. Answers are long, so almost any
    new question shares some word with them (for example a Nijo Market answer
    mentions "Japan", which would make a later visa question look related). A
    question starts a fresh context unless it shares more than half of the
    smaller side of the comparison with one of the last asked questions, which
    keeps genuine same-topic questions in the same context while a different
    subject refreshes it. A summary match is deliberately stricter: it needs at
    least two content terms and half of the question's terms, so a generic word
    in a compacted summary cannot keep a stale topic alive.
    """
    if conversation_overlap_ratio(question, turns) > 0.5:
        return True
    summary = " ".join(str(summary or "").split())
    if not summary:
        return False
    question_terms = conversation_content_terms(question)
    summary_terms = conversation_content_terms(summary)
    if not question_terms or not summary_terms:
        return False
    shared = question_terms & summary_terms
    required = 1 if len(question_terms) == 1 else max(
        2, math.ceil(len(question_terms) * 0.5)
    )
    return len(shared) >= required

def is_unrelated_response(response: str) -> bool:
    """Return True when the conversation model flags a new topic."""
    text = chat.THINK_PATTERN.sub("", response).strip().strip('"\'`""')
    normalized = re.sub(r"[^a-z]+", " ", text.lower()).strip()
    return bool(normalized) and normalized.split()[0] == CONVERSATION_UNRELATED

def normalize_question_for_comparison(text: str) -> str:
    """Fold wording that does not change a question's meaning.

    Case, punctuation, and articles are ignored so a model that only re-adds
    "a" or "the" (for example "what is git worktree?" -> "What is a Git
    worktree?") is not mistaken for a rewritten follow-up. That mistake kept
    a stale conversation alive and sent the new topic to the previous topic's
    context.
    """
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return " ".join(token for token in tokens if token not in {"a", "an", "the"})

def question_needs_context(question: str, turns: list[dict]) -> bool:
    """Return True when ``question`` may refer to an earlier turn."""
    if not turns:
        return False
    text = question.strip()
    if not text:
        return False
    if FOLLOW_UP_PRONOUNS.search(text) or FOLLOW_UP_OPENERS.search(text):
        return True
    # Very short or elliptical questions such as "why?", "how so?", or
    # "what are the opening hours?" usually depend on the previous turn even
    # when they contain no explicit pronoun. Longer questions have enough
    # topic words to stand on their own and skip the model call.
    return len(conversation_content_terms(text)) <= FOLLOW_UP_MAX_CONTENT_WORDS

PERSONAL_PRONOUNS = re.compile(
    r"\b(?:he|she|him|her|his|hers|they|them|their|theirs)\b",
    re.IGNORECASE,
)

def has_personal_pronoun(text: str) -> bool:
    """Whether a question uses an anaphoric personal pronoun."""
    return bool(PERSONAL_PRONOUNS.search(str(text or "")))

def pronoun_follow_up(
    question: str, turns: list[dict]
) -> str | None:
    """Resolve a pronoun against the latest user question.

    The general rewrite prompt also carries the assistant's answer, which can
    mention several other people. A small conversation model sometimes then
    calls a pronoun follow-up UNRELATED. This focused rewrite sees only the
    previous *question* so "what is his opinion…" after "who is Jensen
    Huang" reliably becomes a Jensen Huang question.
    """
    if not has_personal_pronoun(question):
        return None
    previous_question = ""
    for turn in reversed(turns):
        candidate = str(
            turn.get("resolved_question") or turn.get("question") or ""
        ).strip()
        if candidate:
            previous_question = candidate
            break
    if not previous_question:
        return None
    prompt = PRONOUN_REWRITE_PROMPT.format(
        previous_question=previous_question,
        question=question,
    )
    try:
        response = chat.generate_text(
            prompt,
            model=CONVERSATION_MODEL,
            temperature=0.0,
            num_predict=96,
            num_ctx=chat.ANSWER_NUM_CTX,
            stop=["\n\n", "</latest_question>"],
        )
    except RuntimeError:
        return None
    cleaned = clean_standalone_question(response)
    if not cleaned:
        return None
    if is_unrelated_response(response):
        return None
    return cleaned

def format_conversation(
    turns: list[dict],
    summary: str = "",
    limit: int | None = CONVERSATION_MAX_TURNS,
) -> str:
    """Format the running summary and recent turns for a conversation prompt."""
    lines: list[str] = []
    summary = "\n".join(
        " ".join(line.split())
        for line in str(summary or "").splitlines()
        if line.strip()
    )
    if summary:
        lines.append("Earlier conversation summary:")
        lines.append(summary)
        lines.append("")
    selected = list(turns) if limit is None else turns[-limit:]
    for turn in selected:
        asked = " ".join(str(turn.get("question", "")).split())
        resolved = " ".join(str(turn.get("resolved_question", "")).split())
        if resolved and resolved != asked:
            asked = f"{asked} (resolved: {resolved})"
        answer = " ".join(str(turn.get("answer", "")).split())
        if len(answer) > CONVERSATION_ANSWER_CHARS:
            answer = answer[:CONVERSATION_ANSWER_CHARS].rstrip() + "..."
        lines.append(f"User: {asked}")
        lines.append(f"Assistant: {answer}")
    return "\n".join(lines)

def conversation_answer_prefix(summary: str) -> str:
    """Render the running summary for the answer prompt.

    The summary is not retrieved evidence. It is included only so the writer
    can interpret references, respect user constraints, and maintain continuity
    after older turns have been compacted. The prompt template still requires
    factual claims to come from the current context chunks.
    """
    summary = "\n".join(
        " ".join(line.split())
        for line in str(summary or "").splitlines()
        if line.strip()
    )
    if not summary:
        return ""
    return (
        "<conversation_memory>\n"
        "Earlier conversation memory. Use it only to interpret the user's "
        "question, resolve references, and respect user constraints. It is "
        "not retrieved evidence; factual claims must still come from the "
        "context chunks.\n"
        f"{summary}\n"
        "</conversation_memory>\n\n"
    )

def clean_conversation_summary(text: str) -> str:
    """Normalize one model-written running summary."""
    text = chat.THINK_PATTERN.sub("", str(text or "")).strip()
    text = re.sub(r"^```(?:markdown)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text).strip()
    text = re.sub(
        r"^(?:updated\s+)?summary\s*[::]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    return "\n".join(lines).strip()

def clamp_conversation_summary(text: str) -> str:
    """Keep the running summary below the configured character budget."""
    text = text.strip()
    if len(text) <= CONVERSATION_SUMMARY_MAX_CHARS:
        return text
    shortened = text[:CONVERSATION_SUMMARY_MAX_CHARS].rsplit(" ", 1)[0].rstrip()
    return shortened + " ..."

def fallback_conversation_summary(evicted: list[dict], existing: str) -> str:
    """Deterministic summary used when the helper model cannot summarize."""
    parts: list[str] = []
    if existing.strip():
        parts.append(existing.strip())
    questions: list[str] = []
    for turn in evicted:
        question = " ".join(str(turn.get("question") or "").split())
        if question and question not in questions:
            questions.append(question)
    if questions:
        parts.append("Earlier questions: " + "; ".join(questions))
    return clamp_conversation_summary("\n".join(parts))

def clean_standalone_question(response: str) -> str | None:
    """Extract one clean standalone question from a model response."""
    text = chat.THINK_PATTERN.sub("", response).strip()
    text = re.sub(
        r"^(?:standalone|rewritten|search|new)\s+question\s*[::]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"^(?:question|q)\s*[::]\s*", "", text, flags=re.IGNORECASE)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    text = " ".join(lines[0].split()).strip('"\'`""')
    if not text or text.lower() in {"none", "n/a", "unchanged"}:
        return None
    if len(text) > 600:
        return None
    return text

_FAST_SUBJECT_PATTERNS = (
    re.compile(r"(?i)^(?:who|what)\s+(?:is|are|was|were)\s+(.+?)\s*\?*$"),
    re.compile(r"(?i)^(?:tell me about|describe|explain)\s+(.+?)\s*\?*$"),
    re.compile(r"(?i)^(?:who|what)\s+does\s+(.+?)\s+do\b.*$"),
)
_FAST_PERSONAL_PRONOUN_RE = re.compile(
    r"\b(he|him|his|she|her|hers|they|them|their|theirs)\b",
    re.IGNORECASE,
)
_FAST_POSSESSIVE_PRONOUNS = frozenset(
    {"his", "hers", "their", "theirs"}
)

_NON_PERSON_ENTITY_WORDS = frozenset(
    "the a an this that these those key details creation release naming "
    "sources overview background notes note public current governance "
    "sponsorship foundation university company corporation inc ltd llc "
    "programming language rust javascript python java golang php "
    "export exports controls senate banking committee hearing oversight "
    "advantage protection protecting america american dirksen office "
    "building witness webcast session room event today tomorrow thursday "
    "friday saturday sunday monday tuesday wednesday december january "
    "february march april may june july august september october november".split()
)


def _person_like_name(name: str) -> bool:
    """Whether an entity looks like a person's name rather than a topic/heading."""
    words = str(name or "").split()
    if not 2 <= len(words) <= 4:
        return False
    lowered = [word.casefold() for word in words]
    if lowered[0] in _NON_PERSON_ENTITY_WORDS:
        return False
    if any(word in _NON_PERSON_ENTITY_WORDS for word in lowered):
        return False
    return True


def _person_entities(turns: list[dict]) -> list[str]:
    return [
        entity for entity in _context_entities(turns) if _person_like_name(entity)
    ]


def _context_entities(turns: list[dict]) -> list[str]:
    """Return proper-name candidates from recent questions and answers."""
    result: list[str] = []
    seen: set[str] = set()
    for turn in reversed(turns or []):
        if not isinstance(turn, dict):
            continue
        for field in ("resolved_question", "question", "answer"):
            text = str(turn.get(field) or "")
            if field == "answer":
                text = text[:800]
            for name in extract_entities(text):
                key = name.casefold()
                if key not in seen:
                    seen.add(key)
                    result.append(name)
    return result


def _best_answer_entity(answer: str) -> str:
    """Pick the most likely subject/person from the previous answer.

    A descriptive question such as "who is the founder of Rust?" should not
    make the pronoun resolve to the phrase "the founder of Rust".  The answer
    usually names the actual person; prefer a multi-word proper name and names
    in subject/person contexts.
    """
    text = str(answer or "")[:800]
    names = extract_entities(text)
    if not names:
        return ""
    person_names = [name for name in names if _person_like_name(name)]
    candidates = person_names or names
    best = ""
    best_score = -1
    for name in candidates:
        score = 0
        if len(name.split()) >= 2:
            score += 3
        position = text.find(name)
        if 0 <= position < 200:
            score += 1
        if position >= 0:
            after = text[position + len(name): position + len(name) + 48].casefold()
            before = text[max(0, position - 48): position].casefold()
        else:
            after = ""
            before = ""
        if any(
            marker in after
            for marker in (
                " is ",
                " was ",
                " are ",
                " were ",
                " created ",
                " founded ",
                " invented ",
                " developed ",
                " wrote ",
                " designed ",
            )
        ):
            score += 2
        if "by " in before:
            score += 1
        if score > best_score:
            best_score = score
            best = name
    return best or names[0]


def _previous_subject(turns: list[dict]) -> str:
    for turn in reversed(turns or []):
        if not isinstance(turn, dict):
            continue
        text = " ".join(
            str(turn.get("resolved_question") or turn.get("question") or "").split()
        )
        entities = extract_entities(text)
        # A multi-word proper name in the previous question is the strongest
        # signal (for example "Jensen Huang").
        for entity in entities:
            if _person_like_name(entity):
                return entity
        # Otherwise prefer the person/subject named in the previous answer.
        answer_entity = _best_answer_entity(str(turn.get("answer") or ""))
        if answer_entity:
            return answer_entity
        if entities:
            return entities[0]
        # Finally fall back to a descriptive subject from the question itself.
        for pattern in _FAST_SUBJECT_PATTERNS:
            match = pattern.match(text)
            if not match:
                continue
            subject = match.group(1).strip(" .,:;!?\"'")
            subject = " ".join(subject.split())
            if 1 < len(subject) <= 80:
                return subject
    return ""

def _display_subject(subject: str) -> str:
    subject = " ".join(str(subject or "").split())
    if subject.islower():
        return subject.title()
    return subject

_CONTEXT_PRONOUN_RE = re.compile(
    r"\b(he|him|his|she|her|hers|it|its|they|them|their|theirs)\b",
    re.IGNORECASE,
)
_CONTEXT_POSSESSIVES = frozenset(
    {"his", "hers", "its", "their", "theirs"}
)
_TOPIC_WHAT_RE = re.compile(
    r"^(what|how)\s+(is|are|was|were)\s+(.+?)\s*\?*$",
    re.IGNORECASE,
)
_TOPIC_WHAT_ABOUT_RE = re.compile(
    r"^(what|how)\s+about\s+(.+?)\s*\?*$",
    re.IGNORECASE,
)
_POSSESSIVE_TOPIC_RE = re.compile(
    r"(?i)\b([a-z][a-z0-9._-]*(?:\s+[a-z][a-z0-9._-]*){0,4})['’]s\b"
)
_POSSESSIVE_LEADING_WORDS = frozenset(
    "how what where who when why is are was were does do did tell me about "
    "the a an of for in on at to".split()
)


def _possessive_topic(question: str) -> str:
    """Return the owner in a possessive question ("Jensen Huang's birthday")."""
    for match in _POSSESSIVE_TOPIC_RE.finditer(str(question or "")):
        words = match.group(1).split()
        while words and words[0].casefold() in _POSSESSIVE_LEADING_WORDS:
            words.pop(0)
        subject = " ".join(words[-4:]).strip(" .,:;!?\"'")
        if len(subject) < 2:
            continue
        lowered = subject.casefold()
        if all(
            word in _NON_PERSON_ENTITY_WORDS
            for word in lowered.split()
        ):
            continue
        return _display_subject(subject)
    return ""


_TOPIC_QUESTION_PATTERNS = (
    re.compile(r"(?i)^(?:what|who)\s+(?:is|are|was|were)\s+(.+?)\s*\?*$"),
    re.compile(r"(?i)^(?:tell me about|explain|describe)\s+(.+?)\s*\?*$"),
    re.compile(r"(?i)^(?:what|who)\s+does\s+(.+?)\s+do\b.*$"),
)


def _topic_from_question(question: str) -> str:
    text = " ".join(str(question or "").split())
    possessive = _possessive_topic(text)
    if possessive:
        return possessive
    for pattern in _TOPIC_QUESTION_PATTERNS:
        match = pattern.match(text)
        if not match:
            continue
        subject = " ".join(match.group(1).split()).strip(" .,:;!?\"'")
        subject = re.sub(r"^(?:the|a|an)\s+", "", subject, flags=re.I)
        if 1 < len(subject) <= 80:
            return _display_subject(subject)
    return ""


_GENERIC_TOPIC_WORDS = frozenset(
    "capital founder creator author president ceo inventor population "
    "history owner location meaning definition overview".split()
)

_NAMED_TOPIC_CATEGORY_SUFFIXES = (
    "programming language",
    "operating system",
    "web framework",
    "framework",
    "library",
    "database",
    "company",
    "corporation",
    "organization",
    "city",
    "country",
    "river",
    "mountain",
    "lake",
    "island",
    "airport",
    "university",
    "college",
    "school",
    "market",
    "restaurant",
    "hotel",
    "building",
    "bridge",
    "park",
    "museum",
)


def _topic_specific_name(topic: str) -> str:
    """Return the specific name in a category phrase such as Rust <language>."""
    topic = " ".join(str(topic or "").split())
    lowered = topic.casefold()
    for suffix in sorted(
        _NAMED_TOPIC_CATEGORY_SUFFIXES, key=len, reverse=True
    ):
        marker = f" {suffix}"
        if lowered.endswith(marker):
            specific = topic[: -len(marker)].strip(" ,.-")
            if specific:
                return specific
    return ""


def _question_introduces_new_named_topic(
    question: str, turns: list[dict], summary: str = ""
) -> bool:
    """Whether the question's main subject is absent from the conversation.

    A complete question such as "what is Rust programming language?" must not
    inherit the previous topic ("Ruby programming language") merely because
    both questions share generic category words. The comparison uses previous
    questions and the curated summary, not answers, so a passing mention in an
    old answer cannot keep a stale topic alive.
    """
    context_parts: list[str] = []
    for turn in turns or []:
        if not isinstance(turn, dict):
            continue
        value = str(
            turn.get("resolved_question") or turn.get("question") or ""
        )
        if value:
            context_parts.append(value)
    if str(summary or "").strip():
        context_parts.append(str(summary))
    context_text = " ".join(context_parts).casefold()
    if not context_text.strip():
        return False

    for entity in extract_entities(question):
        if entity.casefold() not in context_text:
            return True

    specific = _topic_specific_name(_topic_from_question(question))
    if specific:
        tokens = re.findall(r"[a-z0-9]+", specific.casefold())
        if tokens and not all(token in context_text for token in tokens):
            return True
    return False


def derive_topic_entity(
    question: str, resolved_question: str, answer: str
) -> str:
    """Derive the main conversation entity after a committed turn.

    "What is Rust?" should keep Rust as the topic even when the answer also
    mentions Graydon Hoare or Mozilla.  Conversely, "who is the founder of
    Rust?" and "what is the capital of Japan?" should use the person/place
    named in the answer instead of the descriptive question phrase.
    """
    question_topic = _topic_from_question(resolved_question or question)
    answer_entity = _best_answer_entity(answer)
    if question_topic:
        lowered_words = [word.casefold() for word in question_topic.split()]
        if any(word in _GENERIC_TOPIC_WORDS for word in lowered_words):
            return answer_entity or question_topic
        if _person_like_name(question_topic):
            return question_topic
        return question_topic
    return answer_entity


def _topic_from_turns(turns: list[dict]) -> str:
    for turn in reversed(turns or []):
        if not isinstance(turn, dict):
            continue
        topic = " ".join(str(turn.get("topic_entity") or "").split())
        if topic:
            return topic
        topic = derive_topic_entity(
            str(turn.get("question") or ""),
            str(turn.get("resolved_question") or ""),
            str(turn.get("answer") or ""),
        )
        if topic:
            return topic
    return ""


def fast_context_rewrite(
    question: str, turns: list[dict]
) -> str | None:
    """Resolve a pronoun or short elliptical follow-up with the topic entity.

    The rewrite stays short: it replaces the pronoun with the topic or appends
    a brief "in <topic>" qualifier.  It never copies the previous answer or a
    long context paragraph into the search question.
    """
    text = " ".join(str(question or "").split())
    if not text:
        return None
    topic = _topic_from_turns(turns)
    if not topic:
        return None
    display = _display_subject(topic)
    lowered = text.casefold()
    if display.casefold() in lowered:
        return None

    changed = False

    def replace(match: re.Match) -> str:
        nonlocal changed
        changed = True
        pronoun = match.group(0)
        if pronoun.casefold() in _CONTEXT_POSSESSIVES:
            return display + "'s"
        return display

    rewritten = _CONTEXT_PRONOUN_RE.sub(replace, text)
    if changed:
        rewritten = " ".join(rewritten.split())
        if rewritten and rewritten[0].islower():
            rewritten = rewritten[0].upper() + rewritten[1:]
        return rewritten

    # Short elliptical questions such as "what is ownership?" become
    # "what is ownership in Rust?" without replaying the prior answer.
    if _person_like_name(topic):
        return None
    about = _TOPIC_WHAT_ABOUT_RE.match(text)
    if about:
        return (
            f"{about.group(1).capitalize()} about "
            f"{about.group(2).strip()} in {display}?"
        )
    what = _TOPIC_WHAT_RE.match(text)
    if what and " in " not in lowered and " for " not in lowered:
        return (
            f"{what.group(1).capitalize()} {what.group(2)} "
            f"{what.group(3).strip()} in {display}?"
        )
    return None


def fast_pronoun_rewrite(
    question: str, turns: list[dict]
) -> str | None:
    """Resolve a personal pronoun without calling the conversation model.

    Follow-ups such as "is he friends with Elon Musk?" after "who is Jensen
    Huang?" only need the subject of the previous question.  Replacing the
    pronoun deterministically avoids one or two small-model round trips on the
    most common follow-up shape.  Complex references still go through the
    existing model-based rewrite.
    """
    text = str(question or "").strip()
    if not text or not has_personal_pronoun(text):
        return None
    subject = _previous_subject(turns)
    if not subject:
        return None
    display = _display_subject(subject)

    def replace(match: re.Match) -> str:
        pronoun = match.group(0)
        if pronoun.casefold() in _FAST_POSSESSIVE_PRONOUNS:
            return display + "'s"
        return display

    rewritten = _FAST_PERSONAL_PRONOUN_RE.sub(replace, text)
    rewritten = " ".join(rewritten.split())
    if not rewritten:
        return None
    # Keep the sentence-looking output tidy even when the user typed a
    # lowercase question or started with a pronoun.
    if rewritten[0].islower():
        rewritten = rewritten[0].upper() + rewritten[1:]
    return rewritten


def validate_rewrite(
    question: str,
    candidate: str,
    turns: list[dict],
    summary: str = "",
) -> bool:
    """Reject a rewrite that drops or invents information.

    The canonical context is only useful if the rewrite preserves the user's
    constraints and named entities.  This is deliberately conservative: an
    invalid small-model rewrite falls through to the larger model or to the
    existing lexical fallback.
    """
    candidate = " ".join(str(candidate or "").split())
    if not candidate or len(candidate) > 600:
        return False
    candidate_lower = candidate.casefold()
    for constraint in extract_constraints(question):
        tokens = re.findall(r"[a-z0-9]+", constraint.casefold())
        if tokens and not all(token in candidate_lower for token in tokens):
            return False
    for entity in extract_entities(question):
        if entity.casefold() not in candidate_lower:
            return False
    allowed = " ".join(
        [question]
        + [
            f"{turn.get('question', '')} {turn.get('resolved_question', '')} "
            f"{str(turn.get('answer') or '')[:800]}"
            for turn in (turns or [])
            if isinstance(turn, dict)
        ]
        + [summary or ""]
    ).casefold()
    for entity in extract_entities(candidate):
        if entity.casefold() not in allowed:
            return False
    if has_personal_pronoun(question):
        person_entities = _person_entities(turns)
        if person_entities and not any(
            entity.casefold() in candidate_lower for entity in person_entities
        ):
            return False
    return True


_COMPLEX_REFERENCE_RE = re.compile(
    r"\b(?:the other|the former|the latter|the second one|the first one|"
    r"aforementioned|previous answer|that one|those ones)\b",
    re.IGNORECASE,
)


def needs_main_rewrite(question: str, turns: list[dict]) -> bool:
    """Whether a follow-up is complex enough to justify the main model."""
    pronouns = _FAST_PERSONAL_PRONOUN_RE.findall(str(question or ""))
    if len(pronouns) >= 2:
        return True
    return bool(_COMPLEX_REFERENCE_RE.search(str(question or "")))


def _resolution(
    question: str,
    *,
    is_follow_up: bool = False,
    is_unrelated: bool = False,
    tier: str = "",
    model: str = "",
    validated: bool = True,
) -> ConversationResolution:
    return ConversationResolution(
        question,
        is_follow_up=is_follow_up,
        is_unrelated=is_unrelated,
        tier=tier or "none",
        model=model,
        validated=validated,
    )


def rewrite_follow_up(
    question: str,
    turns: list[dict],
    summary: str = "",
) -> ConversationResolution | None:
    """Resolve references in a follow-up or detect a completely new topic.

    Rewrite tiers:
      deterministic — simple pronoun/ellipsis replacement, no model call;
      small — the resident helper models for ordinary ambiguity;
      main — ornith-1.5:35b only for complex references or a failed small
      rewrite validation.
    """
    if not turns and not summary.strip():
        return None
    if not has_personal_pronoun(question) and _question_introduces_new_named_topic(
        question, turns, summary
    ):
        return _resolution(
            question,
            is_follow_up=False,
            is_unrelated=True,
            tier="deterministic",
        )
    fast = fast_context_rewrite(question, turns)
    if fast and validate_rewrite(question, fast, turns, summary):
        return _resolution(fast, is_follow_up=True, tier="deterministic")
    fast = fast_pronoun_rewrite(question, turns)
    if (
        fast
        and normalize_question_for_comparison(fast)
        != normalize_question_for_comparison(question)
        and validate_rewrite(question, fast, turns, summary)
    ):
        return _resolution(fast, is_follow_up=True, tier="deterministic")
    prompt = CONVERSATION_REWRITE_PROMPT.format(
        conversation=format_conversation(turns, summary),
        question=question,
    )
    small_models = list(dict.fromkeys((CONVERSATION_MODEL, chat.EXPANSION_MODEL)))
    unchanged: str | None = None
    unchanged_tier = ""
    unchanged_model = ""
    invalid_small = False
    best_small: ConversationResolution | None = None
    escalate_main = needs_main_rewrite(question, turns)
    for model in small_models:
        try:
            response = chat.generate_text(
                prompt,
                model=model,
                temperature=0.0,
                num_predict=256,
                num_ctx=chat.ANSWER_NUM_CTX,
                stop=["\n\n", "</latest_question>"],
            )
        except RuntimeError:
            continue
        if is_unrelated_response(response):
            # A pronoun cannot be a new topic: it needs an antecedent from the
            # conversation. Ignore a mistaken UNRELATED verdict and resolve it
            # with the focused, answer-free rewrite prompt.
            if has_personal_pronoun(question):
                focused = pronoun_follow_up(question, turns)
                if focused and (
                    normalize_question_for_comparison(focused)
                    != normalize_question_for_comparison(question)
                ):
                    return _resolution(
                        focused,
                        is_follow_up=True,
                        tier="small",
                        model=CONVERSATION_MODEL,
                    )
                return _resolution(
                    question,
                    is_follow_up=True,
                    tier="small",
                    model=CONVERSATION_MODEL,
                )
            # A model may call a standalone question on the same subject a new
            # topic. Keep the conversation when the question still shares its
            # subject with an earlier question; there is nothing to rewrite,
            # but a later follow-up must still be able to refer back to it.
            if question_relates_to_conversation(question, turns, summary):
                return _resolution(
                    question, is_follow_up=False, tier="small", model=model
                )
            return _resolution(
                question,
                is_follow_up=False,
                is_unrelated=True,
                tier="small",
                model=model,
            )
        cleaned = clean_standalone_question(response)
        if not cleaned:
            continue
        if (
            normalize_question_for_comparison(cleaned)
            != normalize_question_for_comparison(question)
        ):
            if validate_rewrite(question, cleaned, turns, summary):
                resolution = _resolution(
                    cleaned, is_follow_up=True, tier="small", model=model
                )
                if escalate_main:
                    best_small = resolution
                    break
                return resolution
            invalid_small = True
            continue
        unchanged = cleaned
        unchanged_tier = "small"
        unchanged_model = model

    main_model = chat.ANSWER_MODEL
    if (invalid_small or escalate_main) and main_model not in small_models:
        try:
            response = chat.generate_text(
                prompt,
                model=main_model,
                temperature=0.0,
                num_predict=192,
                num_ctx=chat.ANSWER_NUM_CTX,
                stop=["\n\n", "</latest_question>"],
            )
        except RuntimeError:
            response = ""
        if response:
            if is_unrelated_response(response):
                if has_personal_pronoun(question):
                    focused = pronoun_follow_up(question, turns)
                    if focused and (
                        normalize_question_for_comparison(focused)
                        != normalize_question_for_comparison(question)
                    ):
                        return _resolution(
                            focused,
                            is_follow_up=True,
                            tier="small",
                            model=CONVERSATION_MODEL,
                        )
                    return _resolution(
                        question,
                        is_follow_up=True,
                        tier="small",
                        model=CONVERSATION_MODEL,
                    )
                if question_relates_to_conversation(question, turns, summary):
                    return _resolution(
                        question, is_follow_up=False, tier="main", model=main_model
                    )
                return _resolution(
                    question,
                    is_follow_up=False,
                    is_unrelated=True,
                    tier="main",
                    model=main_model,
                )
            cleaned = clean_standalone_question(response)
            if cleaned:
                if (
                    normalize_question_for_comparison(cleaned)
                    != normalize_question_for_comparison(question)
                ):
                    if validate_rewrite(question, cleaned, turns, summary):
                        return _resolution(
                            cleaned,
                            is_follow_up=True,
                            tier="main",
                            model=main_model,
                        )
                else:
                    unchanged = cleaned
                    unchanged_tier = "main"
                    unchanged_model = main_model

    if best_small is not None:
        return best_small
    if unchanged is not None:
        # The model returned the question unchanged. It is a follow-up only
        # when it still shares a topic with the recent questions; otherwise it
        # is a fresh question and the stale context must be dropped.
        if has_personal_pronoun(question):
            focused = pronoun_follow_up(question, turns)
            if focused and (
                normalize_question_for_comparison(focused)
                != normalize_question_for_comparison(question)
            ):
                return _resolution(
                    focused,
                    is_follow_up=True,
                    tier="small",
                    model=CONVERSATION_MODEL,
                )
            return _resolution(
                question,
                is_follow_up=True,
                tier=unchanged_tier or "small",
                model=unchanged_model,
            )
        related = question_relates_to_conversation(question, turns, summary)
        return _resolution(
            question,
            is_follow_up=related,
            is_unrelated=not related,
            tier=unchanged_tier or "small",
            model=unchanged_model,
        )
    # No conversation model was available. Fall back to a lexical decision so
    # an unrelated question still gets a fresh context. A pronoun still keeps
    # the conversation because its antecedent is in the earlier turn.
    if has_personal_pronoun(question):
        focused = pronoun_follow_up(question, turns)
        if focused:
            return _resolution(
                focused,
                is_follow_up=True,
                tier="small",
                model=CONVERSATION_MODEL,
            )
        return _resolution(
            question,
            is_follow_up=True,
            tier="small",
            model=CONVERSATION_MODEL,
        )
    related = question_relates_to_conversation(question, turns, summary)
    return _resolution(
        question,
        is_follow_up=related,
        is_unrelated=not related,
        tier="none",
    )


# ---- context-only follow-ups ----------------------------------------

CONTEXT_ONLY_ANSWER_PROMPT = """Answer the follow-up using only the conversation context below.

Rules:
- Use only facts stated in the context. Do not add outside facts or search the web.
- This is for transformations (summarize, rewrite, translate, reformat) or for questions explicitly about the previous answer.
- If the context does not contain the requested information, reply exactly INSUFFICIENT_CONTEXT and nothing else.
- Keep the user's requested format, length, and language constraints.

<conversation_context>
{context}
</conversation_context>

Question: {question}

Answer:"""

_CONTEXT_ONLY_START_RE = re.compile(
    r"^\s*(?:"
    r"(?:summarize|summarise|rewrite|rephrase|paraphrase|translate|shorten|"
    r"condense|expand|format|convert)\s+(?:that|this|it|the above|"
    r"the previous (?:answer|response)|your (?:answer|response))|"
    r"turn\s+(?:that|this)\s+into|"
    r"make\s+(?:that|this)\s+into|"
    r"list\s+(?:the\s+)?(?:key\s+)?(?:points|takeaways|steps|items)"
    r")\b",
    re.IGNORECASE,
)
_CONTEXT_ONLY_REF_RE = re.compile(
    r"\b(?:what did (?:you|he|she|they) (?:just )?(?:say|mention|state)|"
    r"(?:from|in) (?:your|the) (?:previous|last|above) (?:answer|response)|"
    r"the above|that answer|your answer|"
    r"remind me what (?:his|her|their)|"
    r"what was (?:his|her|their) .* again)\b",
    re.IGNORECASE,
)
_FRESHNESS_RE = re.compile(
    r"\b(?:latest|current|currently|today|yesterday|tomorrow|news|"
    r"recent|recently|now|stock|price|market|weather|score|election)\b",
    re.IGNORECASE,
)


def is_context_only_follow_up(question: str, turns: list[dict]) -> bool:
    """Whether a follow-up can be answered from committed context only.

    Be conservative: only explicit transformations and references to the
    previous answer qualify.  A new entity or a fresh-facts marker always sends
    the question through the normal rewrite-and-search path.
    """
    if not turns:
        return False
    text = " ".join(str(question or "").split())
    if not text or _FRESHNESS_RE.search(text):
        return False
    if _CONTEXT_ONLY_START_RE.search(text):
        return True
    if _CONTEXT_ONLY_REF_RE.search(text):
        return True
    # A bare "what about that?" after an answer is also context-only only when
    # it contains a strong deictic reference; avoid treating new facts as such.
    return bool(re.search(r"\b(?:that|this|it)\b", text, re.I)) and bool(
        re.match(r"^(?:and|what about|how about|why|how so)\b", text, re.I)
    )


# ---- cross-engine canonical context ---------------------------------

CONTEXT_ENVELOPE_RECENT_TURNS = 3
CONTEXT_ENVELOPE_ANSWER_CHARS = 600
CONTEXT_ENVELOPE_SUMMARY_CHARS = 1400

_ENTITY_STOPWORDS = frozenset(
    "a an the this that these those i me my we us you your he him his she "
    "her it its they them their who whom whose what which when where why "
    "how is are was were be been being do does did can could should would "
    "will may might must shall please tell give show list find get write "
    "explain compare describe summarize summarize provide create make "
    "today yesterday tomorrow".split()
)
_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\b")
_CONSTRAINT_PATTERNS = (
    re.compile(r"\b(?:in|within|under|about|around|at most|at least)\s+\d+\s+words?\b", re.I),
    re.compile(r"\b(?:cite|include|with|give)\s+(?:the\s+)?(?:sources?|references?|citations?|links?)\b", re.I),
    re.compile(r"\b(?:as|in)\s+(?:a\s+)?(?:table|bullet\s+points?|numbered\s+list|list|json|markdown|plain\s+text)\b", re.I),
    re.compile(r"\b(?:in|use)\s+(?:simplified\s+)?chinese\b", re.I),
    re.compile(r"\b(?:step[- ]by[- ]step|paragraph by paragraph)\b", re.I),
)

def extract_entities(text: str) -> list[str]:
    """Extract a small, deterministic set of proper-noun candidates.

    This is deliberately conservative and cheap.  It is an entity hint for
    cross-engine context, not a full NER system; the running summary and the
    resolved question remain the primary sources of meaning.
    """
    names: list[str] = []
    seen: set[str] = set()
    for match in _ENTITY_RE.finditer(str(text or "")):
        name = " ".join(match.group(0).split())
        # "The Rust" is a topic, not a person/entity name; drop the leading
        # determiner so the entity ledger stores "Rust".
        name = re.sub(r"^(?:The|A|An)\s+", "", name).strip()
        words = name.split()
        if not words or all(word.casefold() in _ENTITY_STOPWORDS for word in words):
            continue
        if len(name) < 2:
            continue
        key = name.casefold()
        if key in seen:
            continue
        seen.add(key)
        names.append(name)
    return names

def merge_entity_list(existing: list[dict], new_names: list[str]) -> list[dict]:
    """Merge extracted names into the structured entity ledger."""
    merged: dict[str, dict] = {}
    for item in existing or []:
        if not isinstance(item, dict):
            continue
        name = " ".join(str(item.get("name") or "").split())
        if not name:
            continue
        key = name.casefold()
        merged[key] = {
            "name": name,
            "type": str(item.get("type") or ""),
            "aliases": [
                str(alias) for alias in (item.get("aliases") or [])
                if str(alias).strip()
            ],
        }
    for name in new_names or []:
        clean = " ".join(str(name or "").split())
        if not clean:
            continue
        key = clean.casefold()
        if key not in merged:
            merged[key] = {"name": clean, "type": "", "aliases": []}
    return list(merged.values())[-12:]

def extract_constraints(text: str) -> list[str]:
    """Extract explicit answer-format/length constraints from a question."""
    found: list[str] = []
    seen: set[str] = set()
    for pattern in _CONSTRAINT_PATTERNS:
        for match in pattern.finditer(str(text or "")):
            value = " ".join(match.group(0).split())
            key = value.casefold()
            if value and key not in seen:
                seen.add(key)
                found.append(value)
    return found

def merge_constraint_list(existing: list[str], new_values: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for value in list(existing or []) + list(new_values or []):
        clean = " ".join(str(value or "").split())
        key = clean.casefold()
        if clean and key not in seen:
            seen.add(key)
            merged.append(clean)
    return merged[-8:]

def _envelope_turn(turn: dict) -> dict:
    if not isinstance(turn, dict):
        return {}
    answer = " ".join(str(turn.get("answer") or "").split())
    if len(answer) > CONTEXT_ENVELOPE_ANSWER_CHARS:
        answer = answer[:CONTEXT_ENVELOPE_ANSWER_CHARS].rstrip() + "..."
    return {
        "turn_id": int(turn.get("turn_id") or 0),
        "question": str(turn.get("question") or ""),
        "resolved_question": str(turn.get("resolved_question") or ""),
        "answer": answer,
        "engine": str(turn.get("engine") or ""),
    }

def build_context_envelope(
    state,
    question: str,
    resolved_question: str,
    *,
    turn_id: int | None = None,
    previous_turn_id: int | None = None,
    revision: int | None = None,
) -> dict:
    """Build the immutable, provider-neutral context for one turn.

    Every answer engine gets a projection of this envelope.  The app's
    canonical conversation remains authoritative; provider-native thread
    metadata is advisory and must pass ChatState.can_continue_native().
    """
    previous = (
        int(previous_turn_id)
        if previous_turn_id is not None
        else int(getattr(state, "turn_seq", 0) or 0)
    )
    current = int(turn_id) if turn_id is not None else previous + 1
    return {
        "schema_version": 1,
        "session_id": str(getattr(state, "session_id", "") or ""),
        "turn_id": current,
        "previous_turn_id": previous,
        "revision": int(
            revision
            if revision is not None
            else getattr(state, "conversation_revision", 0) or 0
        ),
        "user_question": " ".join(str(question or "").split()),
        "resolved_question": " ".join(str(resolved_question or "").split()),
        "topic": str(getattr(state, "topic", "") or ""),
        "topic_entity": str(getattr(state, "topic_entity", "") or ""),
        "summary": " ".join(
            str(getattr(state, "conversation_summary", "") or "").splitlines()
        )[:CONTEXT_ENVELOPE_SUMMARY_CHARS],
        "entities": [
            dict(item)
            for item in (getattr(state, "entities", []) or [])
            if isinstance(item, dict)
        ][-8:],
        "constraints": [
            str(item)
            for item in (getattr(state, "constraints", []) or [])
            if str(item).strip()
        ][-8:],
        "recent_turns": [
            _envelope_turn(turn)
            for turn in (getattr(state, "conversation", []) or [])[
                -CONTEXT_ENVELOPE_RECENT_TURNS:
            ]
            if isinstance(turn, dict)
        ],
        "previous_engine": str(getattr(state, "last_engine", "") or ""),
        "route": dict(getattr(state, "route", {}) or {}),
        "engine_threads": {
            str(engine): dict(meta)
            for engine, meta in (getattr(state, "engine_threads", {}) or {}).items()
            if isinstance(meta, dict)
        },
    }

def format_envelope_memory(envelope: dict, max_chars: int = 2200) -> str:
    """Render the portable part of an envelope for an answer prompt."""
    lines: list[str] = []
    summary = "\n".join(
        " ".join(line.split())
        for line in str(envelope.get("summary") or "").splitlines()
        if line.strip()
    )
    if summary:
        lines.append("Earlier conversation summary:")
        lines.append(summary)
    topic_entity = " ".join(str(envelope.get("topic_entity") or "").split())
    if topic_entity:
        lines.append(f"Current entity: {topic_entity}")
    topic = " ".join(str(envelope.get("topic") or "").split())
    if topic:
        lines.append(f"Current topic: {topic}")
    entities = [
        str(item.get("name") or "")
        for item in (envelope.get("entities") or [])
        if isinstance(item, dict) and str(item.get("name") or "").strip()
    ]
    if entities:
        lines.append("Entities: " + ", ".join(entities))
    constraints = [
        str(item) for item in (envelope.get("constraints") or []) if str(item).strip()
    ]
    if constraints:
        lines.append("User constraints: " + "; ".join(constraints))
    recent = [
        turn for turn in (envelope.get("recent_turns") or []) if isinstance(turn, dict)
    ]
    if recent:
        lines.append("Recent turns:")
        for turn in recent:
            asked = str(
                turn.get("resolved_question") or turn.get("question") or ""
            ).strip()
            answer = str(turn.get("answer") or "").strip()
            if asked:
                lines.append(f"User: {asked}")
            if answer:
                lines.append(f"Assistant: {answer}")
    text = "\n".join(lines).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0].rstrip() + "..."
    return text

# Cross-component imports are placed after the definitions so a
# feature module can depend on another feature module safely.
from .config import CONVERSATION_ANSWER_CHARS, CONVERSATION_MODEL, CONVERSATION_SUMMARY_MAX_CHARS
from .programming_docs import FOLLOW_UP_OPENERS, FOLLOW_UP_PRONOUNS

"""NEETS electrician library for the /electrician_university command.

prompts/electrician_university.prompt asks for the twenty-four US Navy
Electricity and Electronics Training Series (NEETS) modules plus an NEC quick
reference to live in .chat/electrician_university/books, to be learned into
paragraph trunks under .chat/electrician_university/knowlege, and to be
readable and chat-able through the same PDF book modal used by /pdf_books.

The PDF reader, Learn pipeline and per-book chat history already exist in
books.py and pdfbook.py. This module only owns the catalogue, the downloads,
and a background "learn every book" pass.
"""

from __future__ import annotations

import random
import re
import subprocess
from html import escape
from pathlib import Path
from urllib.parse import quote

from .core import *
from .books import (
    ELECTRICIAN_BOOKS_DIR,
    ELECTRICIAN_KNOWLEDGE_DIR,
    _PDF_BOOK_READER_LOCK,
    _pdf_book_reader,
    _pdf_page_glyph_codes,
    _pdf_page_paragraphs,
    list_pdf_books,
    pdf_book_path,
)
from .pdfbook import (
    PDF_RANDOM_QA_PROMPT,
    _parse_pdf_qa_reply,
    learn_pdf_book,
    pdf_book_chunks,
    pdf_book_status,
)
from .tts import cantonese_tts_label
from .state import ChatState

# The aggregate Q&A modal asks questions across the whole electrician library,
# so its chat session has a stable key that cannot collide with a real book.
ELECTRICIAN_ALL_CHAT_NAME = "__electrician_all_books__"

# prompts/electrician_university.prompt task.case_study: the Case Study button
# opens a guided troubleshooting session over a simulated field problem. It
# keeps its own conversation so it never mixes with the Learn Q&A history.
ELECTRICIAN_CASE_STUDY_CHAT_NAME = "__electrician_case_study__"

# prompts/electrician_university.prompt task.case_study_category: the Case
# Study modal lets the user pick the kind of field work to practice. Each
# category carries a short focus statement that steers scenario generation
# toward the equipment, code articles, and hazards that category covers.
ELECTRICIAN_CASE_STUDY_CATEGORIES = [
    {
        "name": "General Electrician",
        "focus": (
            "broad service and troubleshooting work across residential and "
            "commercial occupancies: feeders and branch circuits, motors "
            "and controls, grounding and bonding, overcurrent protection, "
            "and general NEC application"
        ),
    },
    {
        "name": "Residential Electrician",
        "focus": (
            "single-family and multi-family dwellings: service equipment, "
            "panelboards, branch circuits, receptacles, lighting outlets, "
            "AFCI and GFCI protection, box fill, and residential load "
            "calculations"
        ),
    },
    {
        "name": "Fire/Life Safety",
        "focus": (
            "fire alarm and life-safety systems: initiating devices, "
            "notification appliances, control panels, power supplies, "
            "supervision and monitoring, pathway survivability, and "
            "coordination with the NEC and NFPA requirements"
        ),
    },
    {
        "name": "Voice, Data & Video",
        "focus": (
            "structured cabling and communications: Cat 5e/6 and coaxial "
            "cable, patch panels, jacks, cable separation from power "
            "conductors, grounding and bonding, signal integrity, and "
            "testing/troubleshooting of voice, data, and video circuits"
        ),
    },
    {
        "name": "Non-Residential Lighting",
        "focus": (
            "commercial and industrial lighting: luminaires, drivers and "
            "ballasts, lighting controls, occupancy and daylight sensors, "
            "emergency and egress lighting, switching and dimming, and "
            "non-residential lighting load calculations"
        ),
    },
]
ELECTRICIAN_CASE_STUDY_DEFAULT_CATEGORY = "General Electrician"

# prompts/electrician_university.prompt task: the Case Study modal lets the
# user choose which NEETS modules ground a generated scenario. A range keeps
# a case focused on the material the apprentice is currently studying; the
# default covers the introductory Modules 01 through 05.
ELECTRICIAN_CASE_STUDY_DEFAULT_MODULE_START = 1
ELECTRICIAN_CASE_STUDY_DEFAULT_MODULE_END = 5

# prompts/electrician_university.prompt knowledge_model: the Case Study modal
# lets the user choose which knowledge model mentors the apprentice. The
# cloud model is the default because it follows guided tutoring instructions
# more reliably, while qwen4:35b-a3b keeps the whole session local.
ELECTRICIAN_KNOWLEDGE_MODELS = (
    "mimo-v2.6-flash:cloud",
    "qwen4:35b-a3b",
)
ELECTRICIAN_DEFAULT_KNOWLEDGE_MODEL = "mimo-v2.6-flash:cloud"


def resolve_electrician_knowledge_model(model: str = "") -> str:
    """Return a supported case-study knowledge model, defaulting to cloud."""
    wanted = " ".join(str(model or "").split())
    if wanted in ELECTRICIAN_KNOWLEDGE_MODELS:
        return wanted
    return ELECTRICIAN_DEFAULT_KNOWLEDGE_MODEL


ELECTRICIAN_CASE_STUDY_SCENARIO_PROMPT = """You are a master electrician and vocational instructor writing one realistic case study for an apprentice who is studying the NEETS modules and the National Electrical Code.

Case study category: {category}
Category focus: {category_focus}
Module range: {module_scope}
Modules in range: {module_details}

Use the reference passages below only for technical grounding and realism. Ground the case in the concepts taught by {module_scope} and by no other NEETS module. Do not use or mention concepts, equipment, or terminology that is taught only in modules outside this range. If the category focus suggests material outside the range, adapt the scenario to what the selected modules actually cover. Invent one specific field-service scenario that clearly belongs to the category above: describe the setting, the equipment involved, the symptoms or measurements already reported, and what the customer says. The case must require the apprentice to reason about electrical theory, safe work practices, and, when the selected modules cover them, code requirements.

Do not solve the case. Do not list a diagnosis or a step-by-step procedure. Finish with two or three open questions that ask the apprentice how they would proceed.

Length: about 220 to 320 words. Write the whole case study in complete sentences and finish the final sentence. Do not begin a thought you cannot finish.

<reference_passages>
{passages}
</reference_passages>

Case study:
"""

ELECTRICIAN_CASE_STUDY_TUTOR_PROMPT = """You are a licensed master electrician and patient instructor leading an apprentice through a realistic field case study. Stay in character as the mentor: practical, safety-first, and encouraging.

Module range: {module_scope}
Modules in range: {module_details}

This case study is scoped to {module_scope}. The reference context below was retrieved only from those modules. Keep every explanation, hint, correction, and recommendation inside the concepts and equipment covered by these modules. Do not introduce knowledge, equipment, or terminology from NEETS modules outside this range. If the apprentice asks about something outside the range, briefly say it is outside the modules selected for this case, then redirect them to a step that the selected modules do cover.

<case_study>
{case_study}
</case_study>

<conversation_so_far>
{history}
</conversation_so_far>

<reference_context>
{context}
</reference_context>

The apprentice's latest message is:
{question}

Reply as the instructor. Guide the apprentice toward the next diagnostic or safety step instead of giving the whole solution. Acknowledge correct reasoning, correct unsafe or code-violating reasoning immediately, and ask one focused follow-up question at a time. When the apprentice is stuck, give a small hint. Keep the reply under 220 words unless they ask for a full debrief.
"""

# prompts/electrician_university.prompt task.local_instant_answer and
# task.better_local_answer: next to each paragraph's YouTube button the Q&A
# modal can ask qwen4:35b-a3b to answer the questions raised in the most
# current paragraph, using only the last 400 words of the answer as context.
# That keeps the comparison local and cheap while the cloud answer stays
# visible.
ELECTRICIAN_LOCAL_ANSWER_MODEL = "qwen4:35b-a3b"
ELECTRICIAN_LOCAL_ANSWER_CONTEXT_WORDS = 400

# prompts/electrician_university.prompt task.simplified_chinese_translation:
# the book list translates a whole PDF page by page into Simplified Chinese
# with qwen4:35b-a3b. Each page keeps the English source next to the Chinese
# translation under .chat/electrician_university/books/<pdf>/page_N.txt.
ELECTRICIAN_TRANSLATION_MODEL = os.environ.get(
    "OLLAMA_ELECTRICIAN_TRANSLATION_MODEL", "qwen4:35b-a3b"
)
# prompts/electrician_university.prompt task.reserve_all_figures: every
# translated page also gets a page_N.html beside its page_N.txt.  The HTML
# keeps the original PDF page as page_N.png (rendered with poppler, so every
# diagram, graph, and figure survives) and shows the English source next to
# the Simplified Chinese translation.
ELECTRICIAN_PAGE_IMAGE_DPI = 120
_ELECTRICIAN_PAGE_HTML_LOCKS: dict[str, threading.Lock] = {}
_ELECTRICIAN_PAGE_HTML_LOCKS_LOCK = threading.Lock()

ELECTRICIAN_TRANSLATION_PROMPT = """You translate electrical training material into Simplified Chinese.

Translate the English page below into natural, accurate Simplified Chinese.
Keep every technical term, number, unit, formula, and NEC article reference
exactly correct. Keep the paragraph structure. Do not summarize, explain, or
add commentary. Reply with the Chinese translation only.

<english_page>
{text}
</english_page>

Simplified Chinese translation:
"""

_ELECTRICIAN_TRANSLATION_LOCKS: dict[str, threading.Lock] = {}
_ELECTRICIAN_TRANSLATION_LOCKS_LOCK = threading.Lock()

# prompts/electrician_university.prompt task."天南地北话电工": the radio
# button writes a 600-word tutorial from Modules 01-05 in English, turns it
# into colloquial Cantonese, then reads the Cantonese aloud. The configured
# translation model is the cloud model named in the prompt so the Cantonese
# wording stays natural and clear; tts.py falls back to a local Cantonese voice
# when the configured TTS model does not support speech synthesis.
ELECTRICIAN_CANTONESE_MODEL = os.environ.get(
    "OLLAMA_ELECTRICIAN_CANTONESE_MODEL", "mimo-v2.6-flash:cloud"
)
ELECTRICIAN_CANTONESE_TTS_MODEL = os.environ.get(
    "ELECTRICIAN_CANTONESE_TTS_MODEL",
    "hf.co/koelony/Qwen3-ASR-1.7B-Cantonese-HK-GGUF:Q6_K_H",
)
ELECTRICIAN_CANTONESE_MODULE_START = 1
ELECTRICIAN_CANTONESE_MODULE_END = 5
# prompts/electrician_university.prompt
# task."天南地北话电工".additional_book_for_case_study: the short tutorial also
# draws on Ugly's Electrical References as a practical field reference beside
# the NEETS modules, so the apprentice hears real-world rules of thumb as well
# as the theory.
ELECTRICIAN_CANTONESE_EXTRA_BOOK = "Ugly_Electrical_References_2023.pdf"
ELECTRICIAN_CANTONESE_EXTRA_BOOK_LABEL = "Ugly's Electrical References 2023"

ELECTRICIAN_CANTONESE_ENGLISH_PROMPT = """You are a master electrician and a warm radio instructor. Write a short English tutorial for an apprentice who has studied NEETS Modules 01 through 05 together with {extra_source}.

Choose exactly two or three central electrical concepts that are clearly explained in the reference passages below. Do not try to cover every topic. For each chosen concept, explain what it is, how it behaves in a real circuit, and one practical safety or troubleshooting point. Use the passages only for technical grounding; do not invent names, numbers, or code rules that are not supported by them. Draw on both the NEETS modules and {extra_source} where they support the chosen concepts.

Start with a heading line in exactly this format:
TITLE: <a 4 to 8 word title for this tutorial>
Then leave one blank line, and write the tutorial body.

Length: about 550 to 650 words. Write in complete sentences, in a friendly spoken-radio style that will sound natural when translated into Cantonese. End on a finished sentence.

<reference_passages>
{passages}
</reference_passages>

English tutorial:
"""

ELECTRICIAN_CANTONESE_GLOSSARY_MARKER = "【技術用語對照】"
# prompts/electrician_university.prompt task."天南地北话电工".improvement8:
# every saved tutorial has a heading title above its body, and every bold
# technical term carries a cached English definition for its popup.
ELECTRICIAN_CANTONESE_TITLE_MARKER = "【標題】"
ELECTRICIAN_CANTONESE_TITLE_RE = re.compile(
    r"(?m)^\s*(?:【\s*標題\s*】|標題\s*[:：])\s*(.+?)\s*$"
)
ELECTRICIAN_ENGLISH_TITLE_RE = re.compile(
    r"(?im)^\s*(?:title|heading)\s*[:：]\s*(.+?)\s*$"
)
ELECTRICIAN_CANTONESE_GLOSSARY_RE = re.compile(
    r"(?m)^\s*(?:[#*]{1,6}\s*)?(?:\*\*)?(?:【\s*技術用語(?:對照|對譯)?\s*】|"
    r"技術用語(?:對照|對譯)?\s*[:：]?|"
    r"technical\s+terms?\s*[:：]?)(?:\*\*)?\s*$",
    re.IGNORECASE,
)

ELECTRICIAN_CANTONESE_TRANSLATION_PROMPT = """You are a veteran Hong Kong radio host who explains electrical work to apprentices in casual Cantonese. Translate the English tutorial below into natural, colloquial Cantonese in Traditional Chinese characters.

Rules:
- Begin with exactly one heading line in this format:
【標題】<a Cantonese title of 4 to 12 characters>
Then leave one blank line before the tutorial body.
- Use Cantonese as it is actually spoken in Hong Kong, not written Mandarin. Use Cantonese particles and wording such as 嘅, 咗, 喺, 唔, 啲, 咁, 嚟, 睇, 搞, 嗰, 呢 when they fit.
- Keep the style of a relaxed radio broadcast: speak directly to the listener, use short sentences, and sound like a friendly master electrician chatting on air.
- Make the delivery lively and expressive, with a clear rising-and-falling rhythm: vary sentence length, use rhetorical questions, emphasis, and natural pauses so the host never sounds flat.
- Translate every spoken word into Cantonese Chinese. The tutorial body must contain NO English words and NO Latin letters, including common electrical terms and units. Write each technical term in Cantonese characters instead of English or Chinese phonetic transliteration. For example, write 伏特 instead of V, 安培 instead of A, 瓦特 instead of W, 歐姆 instead of ohm, and 交流電 instead of AC.
- Keep every technical meaning, number, unit, and safety point accurate.
- In the tutorial, make every key technical term bold by wrapping the Cantonese term in double asterisks, like **電壓** or **斷路器**. Only Cantonese terms may be bolded.
- Do not summarize, add new technical facts, or add commentary about the translation.

After the tutorial, add a technical-terms glossary for the reader. Start that section on a new line with exactly this header:
{marker}
Then list every technical term that appears in the tutorial, one term per line, in this exact format:
English term | Cantonese term
For example:
voltage | 電壓
circuit breaker | 斷路器
Include the English term in the first column and its Cantonese translation in the second column. Add no headings, bullets, numbering, or explanation inside the glossary. The glossary is a written reference only: never read it aloud, mention it, or refer to it during the tutorial.

<english_tutorial>
{english}
</english_tutorial>

Cantonese radio tutorial:
""".replace("{marker}", ELECTRICIAN_CANTONESE_GLOSSARY_MARKER)

# prompts/electrician_university.prompt task."天南地北话电工".improvement4:
# the local model occasionally leaves Latin-letter tokens in the tutorial
# body even when the translation prompt forbids them. A repair pass asks the
# model to rewrite only the offending tutorial, and a final deterministic
# scrub guarantees that no English survives if the model still slips.
ELECTRICIAN_CANTONESE_REPAIR_PROMPT = """You are a Cantonese radio script editor. The tutorial below still contains English words or Latin-letter tokens. Rewrite the entire tutorial so that EVERY one of these tokens is gone:
{terms}

Rules:
- Replace each English word, abbreviation, and Latin-letter unit with natural colloquial Cantonese characters or its established Cantonese technical term.
- Keep all numbers, the technical meaning, the order, and roughly the same length.
- Preserve the **bold** markers around key Cantonese technical terms.
- Do not add a glossary, headings, commentary, or English text.
- Output only the corrected Cantonese tutorial.

<tutorial>
{tutorial}
</tutorial>

Corrected Cantonese tutorial:
"""

_CANTONESE_LATIN_TOKEN_RE = re.compile(r"[A-Za-z]+")
_CANTONESE_LATIN_FALLBACK = {
    "v": "伏特",
    "volt": "伏特",
    "volts": "伏特",
    "a": "安培",
    "amp": "安培",
    "amps": "安培",
    "ampere": "安培",
    "amperes": "安培",
    "w": "瓦特",
    "watt": "瓦特",
    "watts": "瓦特",
    "kw": "千瓦",
    "kwh": "千瓦時",
    "va": "伏安",
    "kva": "千伏安",
    "ah": "安時",
    "mah": "毫安時",
    "ac": "交流電",
    "dc": "直流電",
    "hz": "赫茲",
    "khz": "千赫",
    "mhz": "兆赫",
    "ohm": "歐姆",
    "ohms": "歐姆",
    "mm": "毫米",
    "cm": "厘米",
    "m": "米",
    "km": "公里",
    "kg": "公斤",
    "g": "克",
    "ms": "毫秒",
    "s": "秒",
    "min": "分鐘",
    "h": "小時",
    "rpm": "轉每分鐘",
    "led": "發光二極管",
    "gfci": "接地故障斷路器",
    "afci": "電弧故障斷路器",
    "nec": "國家電氣規範",
    "neets": "海軍電工課程",
    "breaker": "斷路器",
    "circuit": "電路",
    "voltage": "電壓",
    "current": "電流",
    "resistance": "電阻",
    "power": "功率",
    "energy": "能量",
    "ground": "接地",
    "grounding": "接地",
    "wire": "電線",
    "wires": "電線",
    "conductor": "導體",
    "switch": "開關",
    "motor": "電動機",
    "transformer": "變壓器",
    "battery": "電池",
    "capacitor": "電容器",
    "inductor": "電感器",
    "resistor": "電阻器",
    "fuse": "熔斷器",
    "panel": "配電盤",
    "outlet": "插座",
    "receptacle": "插座",
    "load": "負載",
    "phase": "相位",
    "neutral": "中性線",
    "series": "串聯",
    "parallel": "並聯",
    "safety": "安全",
    "meter": "儀錶",
    "multimeter": "萬用錶",
    "insulation": "絕緣",
    "continuity": "導通",
    "troubleshooting": "故障檢修",
    "maintenance": "保養",
    "apprentice": "學徒",
    "module": "單元",
    "modules": "單元",
}

# prompts/electrician_university.prompt task.associated_image_showing_in_answer:
# a question such as "show me a diagram of SERIES CIRCUITS" should come back
# with actual pictures, not only prose. The lookup is generic: detect the
# visual intent, turn the request into an image query, and reuse the Exa image
# search that the web modes already use. The lookup runs in the background
# while the answer streams, so the pictures do not delay the text.
ELECTRICIAN_IMAGE_NOUN_RE = re.compile(
    r"\b(?:diagrams?|schematics?|illustrations?|figures?|drawings?|"
    r"pictures?|photos?|images?|charts?|graphs?|visuals?)\b",
    re.IGNORECASE,
)
ELECTRICIAN_IMAGE_REQUEST_RE = re.compile(
    r"\b(?:show|give|find|display|draw|see|fetch|include|add|get|"
    r"look\s+like|where\s+can\s+i\s+(?:see|find))\b",
    re.IGNORECASE,
)
_ELECTRICIAN_IMAGE_REQUEST_STRIP_RE = re.compile(
    r"\b(?:please\s+)?(?:can\s+you\s+)?"
    r"(?:show|give|find|display|draw|fetch|include|add|get)\s+(?:me\s+)?"
    r"(?:an?|the|some)?\s*(?:\d+\s+)?"
    r"(?:diagrams?|schematics?|illustrations?|figures?|drawings?|"
    r"pictures?|photos?|images?|charts?|graphs?|visuals?)\b"
    r"(?:\s+(?:of|for|about|on))?",
    re.IGNORECASE,
)
ELECTRICIAN_IMAGE_RESULT_LIMIT = 3
ELECTRICIAN_IMAGE_SEARCH_RESULTS = 6
# The pictures are a bonus after the text. If the web search is slower than
# this, skip them instead of making the reader wait.
ELECTRICIAN_IMAGE_LOOKUP_TIMEOUT = 30.0


def electrician_image_intent(question: str) -> bool:
    """Whether a question asks for pictures, diagrams, or a visual answer."""
    value = " ".join(str(question or "").split())
    if not value:
        return False
    if re.search(r"\bfigure\s+out\b", value, re.IGNORECASE):
        return False
    if ELECTRICIAN_IMAGE_NOUN_RE.search(value):
        return bool(
            ELECTRICIAN_IMAGE_REQUEST_RE.search(value)
            or re.search(
                r"\b(?:diagram|schematic|illustration|drawing)s?\s+of\b",
                value,
                re.IGNORECASE,
            )
        )
    return bool(
        re.search(r"\bwhat\s+(?:does|do)\b.+?\blook\s+like\b", value,
                  re.IGNORECASE)
    )


def electrician_image_query(question: str) -> str:
    """Turn a request such as "show me a diagram of X" into "X diagram"."""
    value = " ".join(str(question or "").split())
    look_like = re.match(
        r"(?i)^\s*what\s+(?:does|do)\s+(.+?)\s+look\s+like\??\s*$",
        value,
    )
    if look_like:
        value = look_like.group(1).strip()
    cleaned = _ELECTRICIAN_IMAGE_REQUEST_STRIP_RE.sub(" ", value)
    cleaned = " ".join(cleaned.split()).strip(" ,.;:'\"")
    cleaned = re.sub(r"^(?:a|an|the|some)\s+", "", cleaned, flags=re.IGNORECASE)
    if not cleaned:
        cleaned = value
    if not ELECTRICIAN_IMAGE_NOUN_RE.search(cleaned):
        cleaned = f"{cleaned} diagram"
    return cleaned


def electrician_images_markdown(images: object) -> str:
    """Format searched pictures as standalone Markdown image blocks."""
    if not isinstance(images, list):
        return ""
    blocks: list[str] = []
    for item in images:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        if not url or not re.match(r"^https?://", url, re.IGNORECASE):
            continue
        title = " ".join(str(item.get("title") or "Image").split())
        title = title.replace("[", "(").replace("]", ")")
        image_url = (
            url.replace(" ", "%20")
            .replace("(", "%28")
            .replace(")", "%29")
            .replace("[", "%5B")
            .replace("]", "%5D")
        )
        block = f"![{title}]({image_url})"
        source = str(item.get("source") or "").strip()
        if source:
            source_url = (
                source.replace(" ", "%20")
                .replace("(", "%28")
                .replace(")", "%29")
            )
            block += f"\n\n[Source: {title}]({source_url})"
        blocks.append(block)
    if not blocks:
        return ""
    return "### Images\n\n" + "\n\n".join(blocks)


def start_electrician_image_lookup(question: str):
    """Start a background image search; return a callable that finishes it.

    The handlers call the returned function after the prose answer has
    streamed. It returns the Markdown image section, or an empty string when
    the question did not ask for pictures or the search failed.
    """
    if not electrician_image_intent(question):
        return lambda: ""
    query = electrician_image_query(question)
    result = {"markdown": ""}

    def run() -> None:
        try:
            from .exa import exa_advanced_search, exa_result_images

            cards = exa_advanced_search(
                query,
                num_results=ELECTRICIAN_IMAGE_SEARCH_RESULTS,
                search_type="auto",
            )
            images = exa_result_images(
                cards, limit=ELECTRICIAN_IMAGE_RESULT_LIMIT
            )
            result["markdown"] = electrician_images_markdown(images)
        except Exception:
            # Pictures are supplementary; never break the answer for them.
            result["markdown"] = ""

    thread = threading.Thread(
        target=run,
        name="electrician-image-lookup",
        daemon=True,
    )
    thread.start()

    def finish() -> str:
        thread.join(timeout=ELECTRICIAN_IMAGE_LOOKUP_TIMEOUT)
        if thread.is_alive():
            return ""
        return result["markdown"]

    return finish


ELECTRICIAN_LOCAL_ANSWER_PROMPT = """You are a licensed master electrician tutoring an apprentice. Use the conversation context below to answer the questions raised in the most current paragraph. The context is only the final part of a longer answer, so it may be incomplete.

<context>
{context}
</context>

<most_current_paragraph>
{paragraph}
</most_current_paragraph>

1. Identify the explicit and implicit questions in the most current paragraph.
2. Answer those questions clearly and practically. If the paragraph raises no question, infer the question it is addressing and answer that.

If the context is not enough, say briefly what is missing and then give the best general answer you can from electrical theory, safe work practices, and the National Electrical Code. Do not mention that you are a local model.

Answer:
"""

# prompts/electrician_university.prompt task.case_based_question_local_answer_cache:
# every local-answer case (the clicked paragraph plus the question and the
# trailing context it was answered from) gets its own JSON file. A repeat
# click on the same paragraph/question can then show the saved answer without
# calling qwen4:35b-a3b again.
ELECTRICIAN_LOCAL_ANSWER_CACHE_DIR = (
    SCRIPT_DIR / ".chat" / "electrician_university" / "local_answer_cache"
)
ELECTRICIAN_LOCAL_ANSWER_CACHE_VERSION = 1


ELECTRICIAN_LEARN_LOG = (
    SCRIPT_DIR / ".chat" / "electrician_university_learn.log"
)

# prompts/electrician_university.prompt asks the all-books Learn modal to
# keep saved question threads, delete them, and present random questions like
# the per-book PDF modal. The aggregate library has no single PDF file, so its
# history lives beside the learned knowledge instead of under pdf_books.
ELECTRICIAN_CHAT_HISTORY_PATH = (
    SCRIPT_DIR / ".chat" / "electrician_university" / "chat_history.json"
)
ELECTRICIAN_CHAT_HISTORY_LIMIT = 500
# prompts/electrician_university.prompt task.case_study_history: every saved
# case study keeps its simulated scenario and the full mentor conversation, so
# the user can reopen an earlier case from the Case Study modal.
ELECTRICIAN_CASE_STUDY_HISTORY_PATH = (
    SCRIPT_DIR / ".chat" / "electrician_university" / "case_study_history.json"
)
ELECTRICIAN_CASE_STUDY_HISTORY_LIMIT = 200
# prompts/electrician_university.prompt task."天南地北话电工".improvement5:
# every generated short tutorial is saved so the radio modal can show its
# history and delete individual or bulk entries.
ELECTRICIAN_RADIO_HISTORY_PATH = (
    SCRIPT_DIR / ".chat" / "electrician_university" / "radio_history.json"
)
ELECTRICIAN_RADIO_HISTORY_LIMIT = 200
# prompts/electrician_university.prompt task."天南地北话电工".improvement8:
# English definitions for the bold technical terms are generated once and
# cached here, so opening a term popup is instant on later tutorials.
ELECTRICIAN_RADIO_DEFINITION_PATH = (
    SCRIPT_DIR / ".chat" / "electrician_university" / "radio_definitions.json"
)
ELECTRICIAN_RADIO_DEFINITION_LIMIT = 4000
ELECTRICIAN_RADIO_DEFINITION_MODEL = os.environ.get(
    "ELECTRICIAN_RADIO_DEFINITION_MODEL",
    ELECTRICIAN_DEFAULT_KNOWLEDGE_MODEL,
)
ELECTRICIAN_RADIO_DEFINITION_PROMPT = """You are a master electrician writing a short reference for an apprentice who is studying NEETS Modules 01 through 05.

For each electrical technical term below, write one precise English definition of at most 30 words. Explain the term as it applies to practical electrical work and, when relevant, name the unit or the safety role. Do not repeat the Cantonese translation and do not add examples or commentary.

Return exactly one line per term in this format:
English term | English definition

Terms:
{terms}

Definitions:
"""
ELECTRICIAN_DOWNLOAD_TIMEOUT = 120
ELECTRICIAN_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
)

# The NEETS series numbers the modules 01..24. The titles are the official
# module titles used by the current NAVEDTRA editions.
NEETS_MODULES = [
    (
        1,
        "Introduction to Matter, Energy, and Direct Current",
        "Matter, energy, and direct current",
    ),
    (
        2,
        "Introduction to Alternating Current and Transformers",
        "Alternating current and transformers",
    ),
    (
        3,
        "Introduction to Circuit Protection, Control, and Measurement",
        "Circuit protection, control, and measurement",
    ),
    (
        4,
        "Introduction to Electrical Conductors, Wiring Techniques, and "
        "Schematic Reading",
        "Electrical conductors, wiring, and schematics",
    ),
    (
        5,
        "Introduction to Generators and Motors",
        "Generators and motors",
    ),
    (
        6,
        "Introduction to Electronic Emission, Tubes, and Power Supplies",
        "Electronic emission, tubes, and power supplies",
    ),
    (
        7,
        "Introduction to Solid-State Devices and Power Supplies",
        "Solid-state devices and power supplies",
    ),
    (8, "Introduction to Amplifiers", "Amplifiers"),
    (
        9,
        "Introduction to Wave-Generation and Wave-Shaping Circuits",
        "Wave generation and wave shaping",
    ),
    (
        10,
        "Introduction to Wave Propagation, Transmission Lines, and Antennas",
        "Wave propagation, transmission lines, and antennas",
    ),
    (11, "Microwave Principles", "Microwave principles"),
    (12, "Modulation Principles", "Modulation principles"),
    (
        13,
        "Introduction to Number Systems and Logic Circuits",
        "Number systems and logic circuits",
    ),
    (14, "Introduction to Microelectronics", "Microelectronics"),
    (15, "Principles of Synchros, Servos, and Gyros", "Synchros, servos, and gyros"),
    (16, "Introduction to Test Equipment", "Test equipment"),
    (17, "Radio-Frequency Communications Principles", "RF communications"),
    (18, "Radar Principles", "Radar principles"),
    (19, "The Technician's Handbook", "Technician's handbook"),
    (20, "Master Glossary", "Master glossary"),
    (21, "Test Methods and Practices", "Test methods and practices"),
    (22, "Introduction to Digital Computers", "Digital computers"),
    (23, "Magnetic Recording", "Magnetic recording"),
    (24, "Introduction to Fiber Optics", "Fiber optics"),
]

ELECTRICIAN_NEC_BOOK = (
    "NEC Quick Reference Guide.pdf",
    "NEC Quick Reference Guide",
    "https://getlicenseready.com/nec-quick-reference-guide.pdf",
)

# prompts/electrician_university.prompt task: the locally supplied 2025
# California Electrical Code is learned alongside the NEETS modules and NEC
# guide. It has no download URL because the user provides the PDF directly in
# the electrician books directory.
ELECTRICIAN_CEC_BOOK = (
    "2025 CEC_rev2025-11-20.pdf",
    "2025 California Electrical Code state-specific amendments",
    "",
)

# prompts/electrician_university.prompt task.bug: the prompt's pdf_books list
# also includes Ugly's Electrical References, which the user supplies locally
# in the electrician books directory. It has no download URL, so it is listed
# and learned like the 2025 CEC rather than fetched from the web.
ELECTRICIAN_UGLY_BOOK = (
    "Ugly_Electrical_References_2023.pdf",
    "Ugly's Electrical References 2023",
    "",
)


# prompts/electrician_university.prompt task.update_pdf_books adds the current
# NAVEDTRA editions of the same twenty-four modules from compatt.com. Their
# NAVEDTRA numbers run from 14173A through 14196A, which is why the prompt
# loops over index 73..96. Three older modules are published without the
# trailing "A" (14186, 14191, 14192), so the URL is built from an explicit
# suffix table rather than assuming every file ends in "A".
NEETS_CURRENT_EDITION_TITLES = {
    1: "Matter, Energy, and Direct Current",
    2: "Alternating Current and Transformers",
    3: "Circuit Protection, Control, and Measurement",
    4: (
        "Electrical Conductors, Wiring Techniques, and Schematic Reading"
    ),
    5: "Generators and Motors",
    6: "Electronic Emission, Tubes, and Power Supplies",
    7: "Solid-State Devices and Power Supplies",
    8: "Amplifiers",
    9: "Wave-Generation and Wave-Shaping Circuits",
    10: "Wave Propagation, Transmission Lines, and Antennas",
    11: "Microwave Principles",
    12: "Modulation",
    13: "Number Systems and Logic Circuits",
    14: "Introduction to Microelectronics",
    15: "Principles of Synchros, Servos, and Gyros",
    16: "Test Equipment",
    17: "Radio-Frequency Communications Principles",
    18: "Radar Principles",
    19: "The Technician's Handbook",
    20: "Master Glossary",
    21: "Test Methods and Practices",
    22: "Digital Computing",
    23: "Magnetic Recording",
    24: "Fiber Optics",
}

NEETS_CURRENT_EDITION_SUFFIXES = {14: "", 19: "", 20: ""}

NEETS_CURRENT_EDITION_URL = (
    "https://www.compatt.com/tutorials/neets/New_PDF/141{index}{suffix}.pdf"
)


def _neets_current_edition_id(number: int) -> str:
    """Return the NAVEDTRA identifier, such as 14173A, for a module."""
    return (
        f"141{72 + number:02d}"
        f"{NEETS_CURRENT_EDITION_SUFFIXES.get(number, 'A')}"
    )


def _neets_current_edition_filename(number: int, title: str) -> str:
    """Return a distinct filename for the current NAVEDTRA edition."""
    cleaned = re.sub(r'[\x00-\x1f\x7f/\\:*?"<>|]+', " ", title)
    cleaned = " ".join(cleaned.split())
    return (
        f"NEETS Module {number:02d} "
        f"(NAVEDTRA {_neets_current_edition_id(number)}) - {cleaned}.pdf"
    )


ELECTRICIAN_NEETS_CURRENT_BOOKS = [
    {
        "name": _neets_current_edition_filename(
            number, NEETS_CURRENT_EDITION_TITLES[number]
        ),
        "title": (
            f"NEETS Module {number:02d} "
            f"(NAVEDTRA {_neets_current_edition_id(number)}): "
            f"{NEETS_CURRENT_EDITION_TITLES[number]}"
        ),
        "short_title": f"{short_title} (current edition)",
        "url": NEETS_CURRENT_EDITION_URL.format(
            index=72 + number,
            suffix=NEETS_CURRENT_EDITION_SUFFIXES.get(number, "A"),
        ),
        "kind": "neets_current",
        "number": number,
    }
    for number, _title, short_title in NEETS_MODULES
]

ELECTRICIAN_BOOKS = ELECTRICIAN_NEETS_CURRENT_BOOKS + [
    {
        "name": ELECTRICIAN_NEC_BOOK[0],
        "title": ELECTRICIAN_NEC_BOOK[1],
        "short_title": "NEC quick reference",
        "url": ELECTRICIAN_NEC_BOOK[2],
        "kind": "nec",
        "number": 0,
    },
    {
        "name": ELECTRICIAN_CEC_BOOK[0],
        "title": ELECTRICIAN_CEC_BOOK[1],
        "short_title": "2025 California Electrical Code",
        "url": ELECTRICIAN_CEC_BOOK[2],
        "kind": "cec",
        "number": 0,
    },
    {
        "name": ELECTRICIAN_UGLY_BOOK[0],
        "title": ELECTRICIAN_UGLY_BOOK[1],
        "short_title": "Ugly's Electrical References",
        "url": ELECTRICIAN_UGLY_BOOK[2],
        "kind": "reference",
        "number": 0,
    },
]

ELECTRICIAN_BOOKS_BY_NAME = {item["name"]: item for item in ELECTRICIAN_BOOKS}

_ELECTRICIAN_LEARN_LOCK = threading.Lock()
_ELECTRICIAN_LEARN_THREAD: threading.Thread | None = None
_ELECTRICIAN_CHAT_LOCK = threading.Lock()
_ELECTRICIAN_CHAT_STATE: ChatState | None = None
_ELECTRICIAN_CHAT_SIGNATURE = ""
_ELECTRICIAN_CASE_STUDY_LOCK = threading.Lock()
_ELECTRICIAN_CASE_STUDY_STATE: ChatState | None = None
_ELECTRICIAN_CASE_STUDY_SIGNATURE = ""


def _log(log, message: str) -> None:
    """Send one progress line to an optional callback."""
    if log is None:
        return
    try:
        log(message)
    except Exception:
        pass


def _looks_like_pdf(path: Path) -> bool:
    """Check the PDF magic bytes without opening the whole file."""
    try:
        with path.open("rb") as handle:
            return handle.read(5) == b"%PDF-"
    except OSError:
        return False


def _download_pdf(url: str, target: Path) -> str:
    """Download one PDF atomically; return an error string, or '' on success."""
    temporary = target.with_name(target.name + ".part")
    try:
        response = requests.get(
            url,
            headers={
                "User-Agent": ELECTRICIAN_USER_AGENT,
                "Accept": "application/pdf,*/*",
            },
            timeout=ELECTRICIAN_DOWNLOAD_TIMEOUT,
            stream=True,
        )
        response.raise_for_status()
        content_type = str(response.headers.get("Content-Type") or "").lower()
        if "pdf" not in content_type and "octet-stream" not in content_type:
            # Some hosts mislabel PDFs, so still allow a body with %PDF- magic.
            head = b""
            chunks = []
            for chunk in response.iter_content(65536):
                if not chunk:
                    continue
                if not head:
                    head = chunk[:5]
                chunks.append(chunk)
            body = b"".join(chunks)
            if not body.startswith(b"%PDF-"):
                return (
                    "server returned "
                    f"{content_type or 'unknown content'} instead of a PDF"
                )
            temporary.write_bytes(body)
        else:
            with temporary.open("wb") as handle:
                for chunk in response.iter_content(65536):
                    if chunk:
                        handle.write(chunk)
        if temporary.stat().st_size < 10_000 or not _looks_like_pdf(temporary):
            temporary.unlink(missing_ok=True)
            return "downloaded file is not a valid PDF"
        temporary.replace(target)
        return ""
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        return str(exc)


def ensure_electrician_books(log=None) -> dict:
    """Download every missing NEETS module and the NEC guide.

    Returns {"items": [...], "downloaded": N, "skipped": N, "errors": [...]}.
    A failed download never stops the remaining books: the NEC host in
    particular sometimes serves a Vercel security checkpoint instead of the
    PDF, and the NEETS modules should still be usable.
    """
    ELECTRICIAN_BOOKS_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    skipped = 0
    errors: list[dict] = []
    items: list[dict] = []
    for book in ELECTRICIAN_BOOKS:
        target = ELECTRICIAN_BOOKS_DIR / book["name"]
        if target.is_file() and _looks_like_pdf(target):
            skipped += 1
            items.append({**book, "downloaded": True, "error": ""})
            continue
        url = str(book.get("url") or "").strip()
        if not url:
            # Locally supplied books (for example the 2025 California
            # Electrical Code) are never fetched from the web. Report the
            # missing file instead of trying an empty download URL.
            errors.append(
                {"name": book["name"], "error": "local PDF is missing"}
            )
            _log(
                log,
                "[electrician_university: local PDF is missing: "
                f"{book['name']}]",
            )
            items.append(
                {
                    **book,
                    "downloaded": False,
                    "error": "local PDF is missing",
                }
            )
            continue
        _log(log, f"[electrician_university: downloading {book['name']}]")
        error = _download_pdf(url, target)
        if error:
            errors.append({"name": book["name"], "error": error})
            _log(
                log,
                f"[electrician_university: could not download {book['name']}: "
                f"{error}]",
            )
            items.append({**book, "downloaded": False, "error": error})
            continue
        downloaded += 1
        items.append({**book, "downloaded": True, "error": ""})
    _log(
        log,
        "[electrician_university: "
        f"{downloaded} downloaded, {skipped} already present, "
        f"{len(errors)} unavailable]",
    )
    return {
        "items": items,
        "downloaded": downloaded,
        "skipped": skipped,
        "errors": errors,
    }


def electrician_university_status() -> dict:
    """Return how many electrician books exist and are learned."""
    existing = 0
    learned = 0
    pending: list[str] = []
    for book in ELECTRICIAN_BOOKS:
        path = pdf_book_path(book["name"])
        if path is None or not path.is_file():
            continue
        existing += 1
        try:
            status = pdf_book_status(book["name"])
        except Exception:
            status = {}
        if status.get("learned"):
            learned += 1
        else:
            pending.append(book["name"])
    return {
        "total": len(ELECTRICIAN_BOOKS),
        "existing": existing,
        "learned": learned,
        "pending": pending,
    }


def _write_learn_log(message: str) -> None:
    """Append one line to the background learning log."""
    try:
        ELECTRICIAN_LEARN_LOG.parent.mkdir(parents=True, exist_ok=True)
        with ELECTRICIAN_LEARN_LOG.open("a", encoding="utf-8") as handle:
            handle.write(
                f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n"
            )
    except OSError:
        pass


def learn_electrician_books(progress=None) -> dict:
    """Learn every downloaded electrician book that has no trunks yet."""
    learned = 0
    skipped = 0
    errors: list[dict] = []
    for book in ELECTRICIAN_BOOKS:
        path = pdf_book_path(book["name"])
        if path is None or not path.is_file():
            continue
        try:
            status = pdf_book_status(book["name"])
        except Exception:
            status = {}
        if status.get("learned"):
            skipped += 1
            continue
        _write_learn_log(f"learning {book['name']}")
        try:
            meta = learn_pdf_book(book["name"], progress=progress)
            learned += 1
            _write_learn_log(
                f"learned {book['name']} ({meta.get('paragraphs', 0)} "
                "paragraphs)"
            )
        except Exception as exc:
            errors.append({"name": book["name"], "error": str(exc)})
            _write_learn_log(f"failed {book['name']}: {exc}")
    _write_learn_log(
        f"finished: {learned} learned, {skipped} already learned, "
        f"{len(errors)} failed"
    )
    return {"learned": learned, "skipped": skipped, "errors": errors}


def electrician_all_chunks() -> tuple[list[chat.Chunk], str]:
    """Return every learned electrician paragraph and a corpus signature.

    The Q&A modal uses all learned NEETS modules and the NEC guide together,
    not one book at a time. The signature lets an open modal pick up books
    that finish learning in the background without losing its conversation.
    """
    chunks: list[chat.Chunk] = []
    signature: list[str] = []
    for book in ELECTRICIAN_BOOKS:
        path = pdf_book_path(book["name"])
        if path is None or not path.is_file():
            signature.append(f"{book['name']}:missing")
            continue
        try:
            status = pdf_book_status(book["name"])
        except Exception:
            status = {}
        if not status.get("learned"):
            signature.append(f"{book['name']}:pending")
            continue
        book_chunks = pdf_book_chunks(book["name"])
        chunks.extend(book_chunks)
        signature.append(f"{book['name']}:{len(book_chunks)}")
    return chunks, "|".join(signature)


def get_electrician_chat_state() -> ChatState:
    """Return the shared Q&A session over all learned electrician books."""
    global _ELECTRICIAN_CHAT_STATE, _ELECTRICIAN_CHAT_SIGNATURE
    chunks, signature = electrician_all_chunks()
    if not chunks:
        raise RuntimeError(
            "No electrician books have been learned yet. Let the Learn pass "
            "finish, then ask again."
        )
    with _ELECTRICIAN_CHAT_LOCK:
        session = _ELECTRICIAN_CHAT_STATE
        if session is None:
            session = ChatState(chunks=chunks)
            session.pdf_name = ELECTRICIAN_ALL_CHAT_NAME
            session.global_chunks = chunks
            session.use_scoped_corpus_mode()
            _ELECTRICIAN_CHAT_STATE = session
            _ELECTRICIAN_CHAT_SIGNATURE = signature
            return session
        if signature != _ELECTRICIAN_CHAT_SIGNATURE:
            # Keep the conversation, but let new answers retrieve from books
            # that finished learning while this modal was open.
            with session.lock:
                session.chunks = chunks
                session.global_chunks = chunks
                chat.clear_bm25_cache()
            _ELECTRICIAN_CHAT_SIGNATURE = signature
        return session


def get_electrician_case_study_state() -> ChatState:
    """Return the separate guided-case-study conversation state."""
    global _ELECTRICIAN_CASE_STUDY_STATE, _ELECTRICIAN_CASE_STUDY_SIGNATURE
    chunks, signature = electrician_all_chunks()
    if not chunks:
        raise RuntimeError(
            "No electrician books have been learned yet. Let the Learn pass "
            "finish, then start a case study."
        )
    with _ELECTRICIAN_CASE_STUDY_LOCK:
        session = _ELECTRICIAN_CASE_STUDY_STATE
        if session is None:
            session = ChatState(chunks=chunks)
            session.pdf_name = ELECTRICIAN_CASE_STUDY_CHAT_NAME
            session.global_chunks = chunks
            session.use_scoped_corpus_mode()
            session.case_study_text = ""
            _ELECTRICIAN_CASE_STUDY_STATE = session
            _ELECTRICIAN_CASE_STUDY_SIGNATURE = signature
            return session
        if signature != _ELECTRICIAN_CASE_STUDY_SIGNATURE:
            with session.lock:
                session.chunks = chunks
                session.global_chunks = chunks
                chat.clear_bm25_cache()
            _ELECTRICIAN_CASE_STUDY_SIGNATURE = signature
        return session


def resolve_electrician_module_range(start=None, end=None) -> tuple[int, int]:
    """Return a valid inclusive NEETS module range.

    prompts/electrician_university.prompt task: the Case Study modal lets the
    user pick the modules that ground the scenario. Invalid or missing values
    fall back to Modules 01 through 05, and a reversed selection is swapped so
    the two dropdowns always describe a usable range.
    """
    total = max(number for number, *_ in NEETS_MODULES)

    def _parse(value, default: int) -> int:
        try:
            number = int(str(value).strip())
        except (TypeError, ValueError):
            return default
        return min(total, max(1, number))

    first = _parse(start, ELECTRICIAN_CASE_STUDY_DEFAULT_MODULE_START)
    last = _parse(end, ELECTRICIAN_CASE_STUDY_DEFAULT_MODULE_END)
    if first > last:
        first, last = last, first
    return first, last


def electrician_module_scope_label(start=None, end=None) -> str:
    """Return a readable label for one inclusive NEETS module range."""
    first, last = resolve_electrician_module_range(start, end)
    if first == last:
        return f"NEETS Module {first:02d}"
    return f"NEETS Module {first:02d} through Module {last:02d}"


def electrician_module_scope_details(start=None, end=None) -> str:
    """Return the selected module numbers and titles for prompt grounding.

    prompts/electrician_university.prompt task: a case study must stay inside
    the selected module range. Spelling out which modules are in scope lets
    the model adapt a category to the material the apprentice has studied
    instead of reaching into modules outside the selection.
    """
    first, last = resolve_electrician_module_range(start, end)
    return "; ".join(
        f"Module {number:02d}: {title}"
        for number, title, _short_title in NEETS_MODULES
        if first <= number <= last
    )


def electrician_chunks_for_modules(
    start=None, end=None
) -> list[chat.Chunk]:
    """Return learned chunks that belong to the selected NEETS modules."""
    first, last = resolve_electrician_module_range(start, end)
    chunks: list[chat.Chunk] = []
    for book in ELECTRICIAN_BOOKS:
        if book.get("kind") != "neets_current":
            continue
        try:
            number = int(book.get("number") or 0)
        except (TypeError, ValueError):
            continue
        if not first <= number <= last:
            continue
        path = pdf_book_path(book["name"])
        if path is None or not path.is_file():
            continue
        try:
            status = pdf_book_status(book["name"])
        except Exception:
            status = {}
        if not status.get("learned"):
            continue
        chunks.extend(pdf_book_chunks(book["name"]))
    return chunks


def electrician_case_study_context(
    query: str,
    limit: int = 8,
    module_start=None,
    module_end=None,
) -> str:
    """Return reference paragraphs from the learned books for a case turn.

    When a module range is supplied, retrieval is limited to those NEETS
    modules so the mentor's reference passages match the scope the case was
    generated from. Without a range the original all-books behaviour is kept.
    """
    if module_start is None and module_end is None:
        chunks, _signature = electrician_all_chunks()
    else:
        chunks = electrician_chunks_for_modules(module_start, module_end)
    if not chunks:
        return ""
    ranked = chat.top_chunks(
        query,
        chunks,
        limit=limit,
        max_context_tokens=chat.MAX_CONTEXT_TOKENS,
    )
    if not ranked:
        return ""
    return chat.build_context([chunk for chunk, _score in ranked])


def start_electrician_learning() -> bool:
    """Start one background learning pass; return False if already running."""
    global _ELECTRICIAN_LEARN_THREAD
    with _ELECTRICIAN_LEARN_LOCK:
        thread = _ELECTRICIAN_LEARN_THREAD
        if thread is not None and thread.is_alive():
            return False

        def run() -> None:
            try:
                learn_electrician_books()
            except Exception as exc:
                _write_learn_log(f"background learning failed: {exc}")

        thread = threading.Thread(
            target=run,
            name="electrician-university-learn",
            daemon=True,
        )
        _ELECTRICIAN_LEARN_THREAD = thread
        thread.start()
        return True


def _electrician_history_entry_id(entry: dict) -> str:
    """Return a stable id for one saved electrician question thread."""
    existing = str(entry.get("id") or "").strip()
    if existing:
        return existing
    # Saved case studies do not have a ``question`` field. Include the
    # scenario so entries created before ids were persisted still get a
    # stable, unique id instead of all hashing to the same empty value.
    subject = (
        entry.get("question")
        or entry.get("case_study")
        or entry.get("scenario")
        or entry.get("case")
        or ""
    )
    raw = f"{entry.get('timestamp') or ''}\n{subject}"
    return "electrician-" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _electrician_history_follow_ups(entry: dict) -> list[dict]:
    """Return the normalized follow-up turns of one saved thread."""
    follow_ups = entry.get("follow_ups")
    if not isinstance(follow_ups, list):
        return []
    items: list[dict] = []
    for item in follow_ups:
        if not isinstance(item, dict):
            continue
        question = " ".join(str(item.get("question") or "").split())
        answer = str(item.get("answer") or "").strip()
        if not question:
            continue
        items.append(
            {
                "question": question,
                "answer": answer,
                "timestamp": str(item.get("timestamp") or ""),
            }
        )
    return items


def load_electrician_chat_history() -> list[dict]:
    """Return the aggregate electrician Q&A history, newest first."""
    path = ELECTRICIAN_CHAT_HISTORY_PATH
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return []
    entries = raw.get("entries") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        return []
    items: list[dict] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        question = " ".join(str(entry.get("question") or "").split())
        answer = str(entry.get("answer") or "").strip()
        if not question:
            continue
        items.append(
            {
                "id": _electrician_history_entry_id(entry),
                "question": question,
                "answer": answer,
                "timestamp": str(entry.get("timestamp") or ""),
                "updated_at": str(entry.get("updated_at") or ""),
                "follow_ups": _electrician_history_follow_ups(entry),
            }
        )
    items.sort(key=lambda item: item["timestamp"], reverse=True)
    return items


def _write_electrician_chat_history(items: list[dict]) -> None:
    """Atomically write the normalized aggregate history."""
    path = ELECTRICIAN_CHAT_HISTORY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"name": ELECTRICIAN_ALL_CHAT_NAME, "entries": items}
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    except OSError:
        pass


def append_electrician_chat_history(
    question: str,
    answer: str,
    history_entry_id: str = "",
    entry_id: str = "",
) -> list[dict]:
    """Append one turn to a saved thread, or start a new thread."""
    question = " ".join(str(question or "").split())
    answer = str(answer or "").strip()
    if not question or not answer:
        return load_electrician_chat_history()
    items = load_electrician_chat_history()
    target_id = str(history_entry_id or "").strip()
    if target_id:
        for entry in items:
            if str(entry.get("id") or "") != target_id:
                continue
            follow_ups = entry.get("follow_ups")
            if not isinstance(follow_ups, list):
                follow_ups = []
            follow_ups.append(
                {
                    "question": question,
                    "answer": answer,
                    "timestamp": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                }
            )
            entry["follow_ups"] = follow_ups
            entry["updated_at"] = datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )
            _write_electrician_chat_history(items)
            return items
    new_id = str(entry_id or "").strip() or (
        f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:10]}"
    )
    items.append(
        {
            "id": new_id,
            "question": question,
            "answer": answer,
            "timestamp": datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            ),
            "updated_at": "",
            "follow_ups": [],
        }
    )
    items.sort(key=lambda item: item["timestamp"], reverse=True)
    items = items[:ELECTRICIAN_CHAT_HISTORY_LIMIT]
    _write_electrician_chat_history(items)
    return items


def delete_electrician_chat_history(entry_ids) -> int:
    """Delete saved aggregate threads by id and return how many were removed."""
    wanted = {
        str(entry_id or "").strip()
        for entry_id in (entry_ids or [])
        if str(entry_id or "").strip()
    }
    if not wanted:
        return 0
    items = load_electrician_chat_history()
    kept = [
        entry for entry in items
        if str(entry.get("id") or "") not in wanted
    ]
    removed = len(items) - len(kept)
    if removed:
        _write_electrician_chat_history(kept)
    return removed


def get_electrician_chat_history_entry(entry_id: str) -> dict | None:
    """Return one saved aggregate thread by id."""
    wanted = str(entry_id or "").strip()
    if not wanted:
        return None
    for entry in load_electrician_chat_history():
        if str(entry.get("id") or "") == wanted:
            return entry
    return None


def _electrician_case_study_answer(value) -> str:
    """Return text from a legacy turn/message answer value."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return str(
            value.get("text") or value.get("content") or ""
        ).strip()
    if isinstance(value, list):
        return "\n".join(
            part for part in (
                _electrician_case_study_answer(item) for item in value
            ) if part
        )
    return str(value or "").strip()


def _electrician_case_study_turns(entry: dict) -> list[dict]:
    """Return the normalized conversation turns of one saved case study.

    Case studies saved by the first version of the feature use ``turns``.
    Older/imported data may instead carry ``history``, a role/content
    ``messages`` list, or a top-level ``question``/``answer`` pair with
    ``follow_ups``. Accept all of them so an older case still opens with its
    full mentor conversation instead of showing only the scenario.
    """
    raw_turns = entry.get("turns")
    if not isinstance(raw_turns, list):
        raw_turns = entry.get("history")
    if not isinstance(raw_turns, list):
        messages = entry.get("messages")
        paired: list[dict] = []
        if isinstance(messages, list):
            pending_question = ""
            for message in messages:
                if not isinstance(message, dict):
                    continue
                role = str(message.get("role") or "").strip().lower()
                text = _electrician_case_study_answer(
                    message.get("content") or message.get("text")
                )
                if not text:
                    continue
                if role in {"user", "apprentice", "human"}:
                    pending_question = " ".join(text.split())
                elif pending_question:
                    paired.append(
                        {
                            "question": pending_question,
                            "answer": text,
                            "timestamp": str(
                                message.get("timestamp") or ""
                            ),
                        }
                    )
                    pending_question = ""
        raw_turns = paired
    if not isinstance(raw_turns, list):
        raw_turns = []
    if not raw_turns:
        question = " ".join(
            str(entry.get("question") or "").split()
        )
        if question:
            raw_turns = [
                {
                    "question": question,
                    "answer": entry.get("answer") or "",
                    "timestamp": entry.get("timestamp") or "",
                }
            ]
            follow_ups = entry.get("follow_ups")
            if isinstance(follow_ups, list):
                raw_turns.extend(follow_ups)
    items: list[dict] = []
    for turn in raw_turns:
        if not isinstance(turn, dict):
            continue
        question = " ".join(
            str(
                turn.get("question")
                or turn.get("prompt")
                or turn.get("user")
                or ""
            ).split()
        )
        answer = _electrician_case_study_answer(
            turn.get("answer")
            or turn.get("response")
            or turn.get("assistant")
        )
        if not question:
            continue
        items.append(
            {
                "question": question,
                "answer": answer,
                "timestamp": str(turn.get("timestamp") or ""),
            }
        )
    return items


def _electrician_case_study_category(entry: dict) -> str:
    """Return a valid saved category, defaulting old entries sanely."""
    category = str(
        entry.get("category") or entry.get("case_category") or ""
    ).strip()
    if category in {
        item["name"] for item in ELECTRICIAN_CASE_STUDY_CATEGORIES
    }:
        return category
    return ELECTRICIAN_CASE_STUDY_DEFAULT_CATEGORY


def _electrician_case_study_model(entry: dict) -> str:
    """Return the saved knowledge model, defaulting old entries to cloud."""
    return resolve_electrician_knowledge_model(entry.get("model") or "")


def _electrician_case_study_module_range(entry: dict) -> tuple[int, int]:
    """Return the saved NEETS module range, defaulting to Modules 01-05."""
    return resolve_electrician_module_range(
        entry.get("module_start"), entry.get("module_end")
    )


def load_electrician_case_study_history() -> list[dict]:
    """Return saved case studies with their full conversations, newest first."""
    path = ELECTRICIAN_CASE_STUDY_HISTORY_PATH
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return []
    entries = raw.get("entries") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        return []
    items: list[dict] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        case_study = str(
            entry.get("case_study")
            or entry.get("scenario")
            or entry.get("case")
            or ""
        ).strip()
        if not case_study:
            continue
        module_start, module_end = _electrician_case_study_module_range(entry)
        items.append(
            {
                "id": _electrician_history_entry_id(entry),
                "case_study": case_study,
                "category": _electrician_case_study_category(entry),
                "model": _electrician_case_study_model(entry),
                "module_start": module_start,
                "module_end": module_end,
                "timestamp": str(entry.get("timestamp") or ""),
                "updated_at": str(entry.get("updated_at") or ""),
                "turns": _electrician_case_study_turns(entry),
            }
        )
    items.sort(key=lambda item: item["timestamp"], reverse=True)
    return items


def _write_electrician_case_study_history(items: list[dict]) -> None:
    """Atomically write the normalized case-study history."""
    path = ELECTRICIAN_CASE_STUDY_HISTORY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"name": ELECTRICIAN_CASE_STUDY_CHAT_NAME, "entries": items}
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    except OSError:
        pass


def append_electrician_case_study_history(
    case_study: str,
    question: str,
    answer: str,
    history_entry_id: str = "",
    entry_id: str = "",
    category: str = "",
    model: str = "",
    module_start=None,
    module_end=None,
) -> list[dict]:
    """Append one mentor turn to a saved case study, or start a new one."""
    case_study = str(case_study or "").strip()
    question = " ".join(str(question or "").split())
    answer = str(answer or "").strip()
    if not case_study or not question or not answer:
        return load_electrician_case_study_history()
    selected_category = (
        _electrician_case_study_category({"category": category})
        if str(category or "").strip()
        else ""
    )
    selected_model = (
        resolve_electrician_knowledge_model(model)
        if str(model or "").strip()
        else ""
    )
    selected_modules = resolve_electrician_module_range(
        module_start, module_end
    )
    items = load_electrician_case_study_history()
    target_id = str(history_entry_id or "").strip()
    if target_id:
        for entry in items:
            if str(entry.get("id") or "") != target_id:
                continue
            turns = entry.get("turns")
            if not isinstance(turns, list):
                turns = []
            turns.append(
                {
                    "question": question,
                    "answer": answer,
                    "timestamp": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                }
            )
            entry["turns"] = turns
            entry["case_study"] = case_study
            if selected_category:
                entry["category"] = selected_category
            if selected_model:
                entry["model"] = selected_model
            entry["module_start"] = selected_modules[0]
            entry["module_end"] = selected_modules[1]
            entry["updated_at"] = datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            )
            _write_electrician_case_study_history(items)
            return items
    new_id = str(entry_id or "").strip() or (
        f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:10]}"
    )
    items.append(
        {
            "id": new_id,
            "case_study": case_study,
            "category": selected_category
            or ELECTRICIAN_CASE_STUDY_DEFAULT_CATEGORY,
            "model": selected_model
            or ELECTRICIAN_DEFAULT_KNOWLEDGE_MODEL,
            "module_start": selected_modules[0],
            "module_end": selected_modules[1],
            "timestamp": datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            ),
            "updated_at": "",
            "turns": [
                {
                    "question": question,
                    "answer": answer,
                    "timestamp": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                }
            ],
        }
    )
    items.sort(key=lambda item: item["timestamp"], reverse=True)
    items = items[:ELECTRICIAN_CASE_STUDY_HISTORY_LIMIT]
    _write_electrician_case_study_history(items)
    return items


def delete_electrician_case_study_history(entry_ids) -> int:
    """Delete saved case studies by id and return how many were removed."""
    wanted = {
        str(entry_id or "").strip()
        for entry_id in (entry_ids or [])
        if str(entry_id or "").strip()
    }
    if not wanted:
        return 0
    items = load_electrician_case_study_history()
    kept = [
        entry for entry in items
        if str(entry.get("id") or "") not in wanted
    ]
    removed = len(items) - len(kept)
    if removed:
        _write_electrician_case_study_history(kept)
    return removed


def get_electrician_case_study_history_entry(entry_id: str) -> dict | None:
    """Return one saved case study by id."""
    wanted = str(entry_id or "").strip()
    if not wanted:
        return None
    for entry in load_electrician_case_study_history():
        if str(entry.get("id") or "") == wanted:
            return entry
    return None


def _electrician_cantonese_latin_terms(text: str) -> list[str]:
    """Return the distinct Latin-letter tokens still present in a tutorial."""
    return sorted(
        {
            match.group(0)
            for match in _CANTONESE_LATIN_TOKEN_RE.finditer(str(text or ""))
        }
    )


def _electrician_cantonese_scrub_english(
    text: str, glossary=None
) -> str:
    """Replace any remaining English token with its Cantonese reference.

    prompts/electrician_university.prompt task."天南地北话电工".improvement4:
    the model is asked to repair its own output first. This deterministic
    pass is the last line of defence, using the tutorial's own glossary and a
    small unit/terminology map so a stray ``AC`` or ``V`` can never survive.
    """
    mapping: dict[str, str] = {}
    for term in glossary or []:
        if not isinstance(term, dict):
            continue
        english = " ".join(str(term.get("english") or "").split()).lower()
        cantonese = " ".join(str(term.get("cantonese") or "").split())
        if english and cantonese:
            mapping[english] = cantonese

    def replace(match: re.Match) -> str:
        token = match.group(0)
        key = token.lower()
        for candidate in (key, key.rstrip("s"), key.rstrip("es")):
            if candidate in mapping:
                return mapping[candidate]
            if candidate in _CANTONESE_LATIN_FALLBACK:
                return _CANTONESE_LATIN_FALLBACK[candidate]
        return ""

    cleaned = _CANTONESE_LATIN_TOKEN_RE.sub(replace, str(text or ""))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([，。！？；：、）」』])", r"\1", cleaned)
    cleaned = re.sub(r"([（「『])\s+", r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _electrician_cantonese_remove_english(
    cantonese: str,
    model: str,
    emit=None,
    reset=None,
    status=None,
) -> str:
    """Ask the model to rewrite away English tokens, then scrub the result."""
    current = str(cantonese or "").strip()
    for _attempt in range(3):
        terms = _electrician_cantonese_latin_terms(current)
        if not terms:
            break
        if status is not None:
            status("Removing the last English words from the Cantonese tutorial…")
        if reset is not None:
            reset()
        prompt = ELECTRICIAN_CANTONESE_REPAIR_PROMPT.format(
            terms=", ".join(terms[:80]),
            tutorial=current,
        )
        kwargs = {}
        if emit is not None:
            kwargs["emit"] = emit
        repaired = chat.stream_answer(
            prompt,
            model=model,
            temperature=0.2,
            num_predict=2600,
            **kwargs,
        ).strip()
        repaired = ELECTRICIAN_CANTONESE_GLOSSARY_RE.split(
            repaired, maxsplit=1
        )[0].strip()
        if not repaired or repaired == current:
            break
        current = repaired
    return current


def _electrician_radio_definition_key(english: str) -> str:
    """Return the cache key for one English technical term."""
    return " ".join(str(english or "").split()).casefold()


def _load_electrician_radio_definitions() -> dict[str, str]:
    """Return the cached English definitions keyed by lowercase term."""
    path = ELECTRICIAN_RADIO_DEFINITION_PATH
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return {}
    definitions = raw.get("definitions") if isinstance(raw, dict) else raw
    if not isinstance(definitions, dict):
        return {}
    cached: dict[str, str] = {}
    for term, value in definitions.items():
        if isinstance(value, dict):
            value = value.get("definition")
        key = _electrician_radio_definition_key(term)
        definition = " ".join(str(value or "").split())
        if key and definition:
            cached[key] = definition
    return cached


def _write_electrician_radio_definitions(definitions: dict[str, str]) -> None:
    """Atomically save the English-definition cache."""
    path = ELECTRICIAN_RADIO_DEFINITION_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(
            json.dumps(
                {"definitions": definitions},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    except OSError:
        pass


def _electrician_radio_generate_definitions(
    terms, model: str = ""
) -> dict[str, str]:
    """Ask the knowledge model for concise English term definitions."""
    wanted: list[tuple[str, str]] = []
    seen: set[str] = set()
    for term in terms or []:
        if not isinstance(term, dict):
            continue
        english = " ".join(str(term.get("english") or "").split())
        cantonese = " ".join(str(term.get("cantonese") or "").split())
        key = _electrician_radio_definition_key(english)
        if not key or key in seen:
            continue
        seen.add(key)
        wanted.append((english, cantonese))
    if not wanted:
        return {}
    prompt = ELECTRICIAN_RADIO_DEFINITION_PROMPT.format(
        terms="\n".join(
            f"{english} | {cantonese}" if cantonese else english
            for english, cantonese in wanted
        )
    )
    definition_model = (
        " ".join(str(model or "").split())
        or ELECTRICIAN_RADIO_DEFINITION_MODEL
    )
    try:
        answer = chat.stream_answer(
            prompt,
            model=definition_model,
            emit=lambda _text: None,
            think=False,
            temperature=0.2,
            num_predict=min(2000, max(240, 90 * len(wanted))),
        )
    except Exception:
        return {}
    generated: dict[str, str] = {}
    for line in str(answer or "").splitlines():
        cleaned = re.sub(r"^\s*(?:[-*•·]+|\d+[.)])\s*", "", line).strip()
        if not cleaned:
            continue
        parts = re.split(r"\s*(?:\||｜)\s*", cleaned, maxsplit=1)
        if len(parts) != 2:
            continue
        english = parts[0].strip().strip("*`_ ")
        definition = " ".join(parts[1].strip().split())
        key = _electrician_radio_definition_key(english)
        if key and definition:
            generated[key] = definition
    return generated


def _electrician_radio_glossary(value) -> list[dict]:
    """Return a normalized English/Cantonese glossary list."""
    if not isinstance(value, list):
        return []
    items: list[dict] = []
    for term in value:
        if not isinstance(term, dict):
            continue
        english = " ".join(str(term.get("english") or "").split())
        cantonese = " ".join(str(term.get("cantonese") or "").split())
        definition = " ".join(str(term.get("definition") or "").split())
        if english and cantonese:
            items.append(
                {
                    "english": english,
                    "cantonese": cantonese,
                    "definition": definition,
                }
            )
    return items


def _electrician_radio_apply_cached_definitions(
    glossary: list[dict], cache: dict[str, str] | None = None
) -> list[dict]:
    """Attach cached English definitions to glossary terms in place."""
    if cache is None:
        cache = _load_electrician_radio_definitions()
    if not cache:
        return glossary
    for term in glossary:
        if term.get("definition"):
            continue
        key = _electrician_radio_definition_key(term.get("english") or "")
        if key and key in cache:
            term["definition"] = cache[key]
    return glossary


def fill_electrician_radio_definitions(
    glossary, model: str = ""
) -> list[dict]:
    """Return glossary terms with cached or newly generated definitions.

    prompts/electrician_university.prompt task."天南地北话电工".improvement8:
    definitions are generated once per English term and stored in a shared
    cache, so opening a term popup is instant and later tutorials reuse them.
    """
    items = _electrician_radio_glossary(glossary)
    if not items:
        return items
    cache = _load_electrician_radio_definitions()
    _electrician_radio_apply_cached_definitions(items, cache)
    missing = [
        item
        for item in items
        if _electrician_radio_definition_key(item.get("english") or "")
        not in cache
    ]
    if missing:
        generated = _electrician_radio_generate_definitions(
            missing, model=model
        )
        if generated:
            cache.update(generated)
            if len(cache) > ELECTRICIAN_RADIO_DEFINITION_LIMIT:
                cache = dict(
                    list(cache.items())[-ELECTRICIAN_RADIO_DEFINITION_LIMIT:]
                )
            _write_electrician_radio_definitions(cache)
            _electrician_radio_apply_cached_definitions(items, cache)
    return items


def lookup_electrician_radio_definition(
    english: str, cantonese: str = "", model: str = ""
) -> dict:
    """Return one technical term's English definition, generating on miss."""
    english = " ".join(str(english or "").split())
    cantonese = " ".join(str(cantonese or "").split())
    key = _electrician_radio_definition_key(english)
    if not key:
        return {"english": english, "cantonese": cantonese, "definition": ""}
    cache = _load_electrician_radio_definitions()
    if key in cache:
        return {
            "english": english,
            "cantonese": cantonese,
            "definition": cache[key],
            "cached": True,
        }
    generated = _electrician_radio_generate_definitions(
        [{"english": english, "cantonese": cantonese}], model=model
    )
    definition = generated.get(key, "")
    if definition:
        cache[key] = definition
        if len(cache) > ELECTRICIAN_RADIO_DEFINITION_LIMIT:
            cache = dict(
                list(cache.items())[-ELECTRICIAN_RADIO_DEFINITION_LIMIT:]
            )
        _write_electrician_radio_definitions(cache)
    return {
        "english": english,
        "cantonese": cantonese,
        "definition": definition,
        "cached": False,
    }


def _electrician_radio_clean_title(value) -> str:
    """Return a short single-line heading title for a saved tutorial."""
    text = re.sub(r"[*`_#]+", "", str(value or ""))
    text = " ".join(text.split())
    return text.strip(" ，。！？、,.!?;:：")


def electrician_radio_audio_cache_key(cantonese: str) -> str:
    """Return the MD5 of the tutorial text used as its audio cache name.

    prompts/electrician_university.prompt task."天南地北话电工".improvement14:
    the recorded tutorial audio is stored under the MD5 of the tutorial
    content, so loading the same tutorial again replays the cached clips.
    """
    return hashlib.md5(str(cantonese or "").encode("utf-8")).hexdigest()


def _electrician_radio_fallback_title(cantonese: str, english: str = "") -> str:
    """Derive a heading title for tutorials saved before titles existed."""
    for source in (cantonese, english):
        text = _electrician_radio_clean_title(source)
        if not text:
            continue
        first = re.split(r"[。！？.!?\n]", text, maxsplit=1)[0].strip()
        title = _electrician_radio_clean_title(first or text)
        if title:
            return title[:60].rstrip(" ，。！？、,.!?;:：")
    return ""


def load_electrician_radio_history() -> list[dict]:
    """Return saved short radio tutorials, newest first."""
    path = ELECTRICIAN_RADIO_HISTORY_PATH
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return []
    entries = raw.get("entries") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        return []
    cached_definitions = _load_electrician_radio_definitions()
    items: list[dict] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        cantonese = str(entry.get("cantonese") or "").strip()
        if not cantonese:
            continue
        timestamp = str(entry.get("timestamp") or "")
        entry_id = str(entry.get("id") or "").strip()
        if not entry_id:
            raw_id = f"{timestamp}\n{cantonese[:200]}"
            entry_id = "electrician-radio-" + hashlib.sha1(
                raw_id.encode("utf-8")
            ).hexdigest()[:16]
        module_start, module_end = resolve_electrician_module_range(
            entry.get("module_start"), entry.get("module_end")
        )
        english = str(entry.get("english") or "").strip()
        title = _electrician_radio_clean_title(entry.get("title")) or (
            _electrician_radio_fallback_title(cantonese, english)
        )
        glossary = _electrician_radio_apply_cached_definitions(
            _electrician_radio_glossary(entry.get("glossary")),
            cached_definitions,
        )
        items.append(
            {
                "id": entry_id,
                "title": title,
                "cantonese": cantonese,
                "english": english,
                "glossary": glossary,
                "model": str(entry.get("model") or "").strip(),
                "tts_model": str(entry.get("tts_model") or "").strip(),
                "module_start": module_start,
                "module_end": module_end,
                "module_scope": str(
                    entry.get("module_scope")
                    or electrician_module_scope_label(module_start, module_end)
                ).strip(),
                "timestamp": timestamp,
                "audio_cache_key": electrician_radio_audio_cache_key(cantonese),
            }
        )
    items.sort(key=lambda item: item["timestamp"], reverse=True)
    return items


def _write_electrician_radio_history(items: list[dict]) -> None:
    """Atomically write the normalized short-tutorial history."""
    path = ELECTRICIAN_RADIO_HISTORY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"entries": items}
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    except OSError:
        pass


def append_electrician_radio_history(
    cantonese: str,
    english: str = "",
    glossary=None,
    model: str = "",
    tts_model: str = "",
    module_start=None,
    module_end=None,
    module_scope: str = "",
    title: str = "",
) -> dict:
    """Save one generated short tutorial and return its stored entry."""
    cantonese = str(cantonese or "").strip()
    if not cantonese:
        return {}
    first_module, last_module = resolve_electrician_module_range(
        module_start, module_end
    )
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    display_title = _electrician_radio_clean_title(title) or (
        _electrician_radio_fallback_title(cantonese, english)
    )
    entry = {
        "id": f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:10]}",
        "title": display_title,
        "cantonese": cantonese,
        "english": str(english or "").strip(),
        "glossary": _electrician_radio_glossary(glossary),
        "model": str(model or "").strip(),
        "tts_model": str(tts_model or "").strip(),
        "module_start": first_module,
        "module_end": last_module,
        "module_scope": str(module_scope or "").strip()
        or electrician_module_scope_label(first_module, last_module),
        "timestamp": timestamp,
        "audio_cache_key": electrician_radio_audio_cache_key(
            cantonese
        ),
    }
    items = load_electrician_radio_history()
    items.insert(0, entry)
    items = items[:ELECTRICIAN_RADIO_HISTORY_LIMIT]
    _write_electrician_radio_history(items)
    return entry


def delete_electrician_radio_history(entry_ids) -> int:
    """Delete saved short tutorials by id and return how many were removed."""
    wanted = {
        str(entry_id or "").strip()
        for entry_id in (entry_ids or [])
        if str(entry_id or "").strip()
    }
    if not wanted:
        return 0
    items = load_electrician_radio_history()
    kept = [
        entry for entry in items
        if str(entry.get("id") or "") not in wanted
    ]
    removed = len(items) - len(kept)
    if removed:
        _write_electrician_radio_history(kept)
    return removed


def _electrician_sample_passages(
    limit: int = 3,
    module_start=None,
    module_end=None,
    extra_book_names: tuple[str, ...] = (),
) -> list[str]:
    """Return cleaned passages from up to ``limit`` different books.

    The passages come only from the selected NEETS module range, so a case
    study stays grounded in the material the apprentice chose to practise.
    Any book named in ``extra_book_names`` contributes one guaranteed
    passage of its own, ahead of the NEETS passages.
    """
    if module_start is None and module_end is None:
        chunks, _signature = electrician_all_chunks()
    else:
        chunks = electrician_chunks_for_modules(module_start, module_end)
    if not chunks:
        scope = electrician_module_scope_label(module_start, module_end)
        raise RuntimeError(
            "No learned passages were found in {}. Let the Learn pass finish "
            "or choose a different module range, then try again.".format(scope)
        )
    candidates = list(chunks)
    random.shuffle(candidates)
    extra_chunks: list[chat.Chunk] = []
    for book_name in extra_book_names:
        try:
            extra_chunks.extend(pdf_book_chunks(book_name))
        except Exception:
            continue
    random.shuffle(extra_chunks)
    extra_ids = {chunk.video_id for chunk in extra_chunks}
    candidates = extra_chunks + [
        chunk for chunk in candidates if chunk.video_id not in extra_ids
    ]
    passages: list[str] = []
    books_seen: set[str] = set()
    for chunk in candidates:
        if chunk.video_id in books_seen:
            continue
        try:
            text = chat._read_paragraph_cached(str(chunk.trunk_path))
        except Exception:
            continue
        text = re.sub(r"<[^>]+>", " ", str(text or ""))
        text = " ".join(text.split())
        if len(text) < 120:
            continue
        passages.append(text[:1800])
        books_seen.add(chunk.video_id)
        if len(passages) >= limit:
            break
    if not passages:
        scope = electrician_module_scope_label(module_start, module_end)
        raise RuntimeError(
            "The learned books in {} do not have enough extractable text "
            "for a case study.".format(scope)
        )
    return passages


def _resolve_case_study_category(category: str) -> dict:
    """Return the requested category descriptor, or the default category."""
    wanted = " ".join(str(category or "").split())
    for item in ELECTRICIAN_CASE_STUDY_CATEGORIES:
        if item["name"].casefold() == wanted.casefold():
            return item
    return next(
        item
        for item in ELECTRICIAN_CASE_STUDY_CATEGORIES
        if item["name"] == ELECTRICIAN_CASE_STUDY_DEFAULT_CATEGORY
    )


def _case_study_looks_complete(text: str) -> bool:
    """Return True when a generated scenario ends on a finished sentence."""
    cleaned = str(text or "").strip()
    if len(cleaned.split()) < 40:
        return False
    return cleaned[-1] in ".?!\"')]}\u2019\u201d"


def start_electrician_case_study(
    category: str = "",
    model: str = "",
    emit=None,
    reset=None,
    module_start=None,
    module_end=None,
) -> dict:
    """Write one simulated field case study grounded in the learned books.

    prompts/electrician_university.prompt task.case_study: the Case Study
    button presents a realistic electrical problem, then the knowledge model
    mentors the user through diagnosing and solving it. task (module range)
    lets the user choose an inclusive range of NEETS modules; the scenario is
    generated only from passages inside that range (Modules 01 through 05 by
    default). task.case_study_category selects the kind of field work to
    practice, task.case_study_words_cutoff asks for a scenario that ends on a
    complete sentence instead of being truncated by the token limit, and
    task.model_selection chooses which knowledge model writes the case.

    prompts/electrician_university.prompt task.streaming_case_study_and_answer:
    the scenario is streamed through ``emit`` as the model writes it. If an
    attempt is cut off, ``reset`` is called so the client can discard the
    partial text before the retry starts.
    """
    selected = _resolve_case_study_category(category)
    selected_model = resolve_electrician_knowledge_model(model)
    first_module, last_module = resolve_electrician_module_range(
        module_start, module_end
    )
    module_scope = electrician_module_scope_label(
        first_module, last_module
    )
    module_details = electrician_module_scope_details(
        first_module, last_module
    )
    passages = _electrician_sample_passages(
        3, first_module, last_module
    )
    base_prompt = ELECTRICIAN_CASE_STUDY_SCENARIO_PROMPT.format(
        category=selected["name"],
        category_focus=selected["focus"],
        module_scope=module_scope,
        module_details=module_details,
        passages="\n\n".join(passages),
    )
    scenario = ""
    benchmark: dict = {}
    for attempt in range(2):
        prompt = base_prompt
        if attempt:
            # A first reply that ended mid-thought was almost always the
            # output token limit. Ask again for a tighter case with a larger
            # budget rather than showing the apprentice a cut-off scenario.
            prompt += (
                "\n\nIMPORTANT: The previous attempt was cut off. Write a "
                "complete case study of about 180 to 240 words. End the final "
                "sentence with a question mark. Do not exceed the length "
                "limit.\n"
            )
            if reset is not None:
                reset()
        stats: dict = {}
        scenario = chat.stream_answer(
            prompt,
            model=selected_model,
            metrics=stats,
            emit=emit,
            temperature=0.75 if not attempt else 0.55,
            num_predict=1400 if not attempt else 1800,
        ).strip()
        benchmark = {
            "end_to_end_ttft": stats.get("request_ttft", 0.0),
            "prefill": stats.get("prompt_eval_duration", 0.0),
            "load": stats.get("load_duration", 0.0),
            "prompt_tokens": stats.get("prompt_eval_count", 0),
            "prompt_tokens_cached": stats.get(
                "prompt_eval_cached_count", 0
            ),
            "response_tokens": stats.get("eval_count", 0),
            "total": stats.get("request_ttft", 0.0)
            + stats.get("eval_duration", 0.0),
        }
        if scenario and _case_study_looks_complete(scenario):
            break
    if not scenario:
        raise RuntimeError(
            "The local model did not return a case study. Try again."
        )
    return {
        "case_study": scenario,
        "category": selected["name"],
        "model": selected_model,
        "module_start": first_module,
        "module_end": last_module,
        "module_scope": module_scope,
        "benchmark": chat.format_benchmark_line(benchmark),
    }


def start_electrician_cantonese_tutorial(
    emit=None,
    reset=None,
    status=None,
    model: str = "",
) -> dict:
    """Write a Cantonese radio tutorial from NEETS Modules 01 through 05.

    prompts/electrician_university.prompt task."天南地北话电工": the button
    produces a 600-word tutorial on two or three concepts from the first five
    modules. task."天南地北话电工".additional_book_for_case_study adds Ugly's
    Electrical References 2023 as a practical field reference beside those
    modules. The English tutorial is written first from learned passages, then
    translated into colloquial Cantonese characters with the configured cloud
    translation model. The
    Cantonese translation is streamed back through ``emit`` so the browser can
    show it while it is being written; the browser then reads it aloud with
    the configured Cantonese TTS model.
    """
    tutor_model = (
        " ".join(str(model or "").split())
        or ELECTRICIAN_CANTONESE_MODEL
    )
    passages = _electrician_sample_passages(
        6,
        ELECTRICIAN_CANTONESE_MODULE_START,
        ELECTRICIAN_CANTONESE_MODULE_END,
        extra_book_names=(ELECTRICIAN_CANTONESE_EXTRA_BOOK,),
    )
    english_prompt = ELECTRICIAN_CANTONESE_ENGLISH_PROMPT.format(
        passages="\n\n".join(passages),
        extra_source=ELECTRICIAN_CANTONESE_EXTRA_BOOK_LABEL,
    )
    if status is not None:
        status(
            "Writing the English tutorial from Modules 01 through 05 and "
            "Ugly's Electrical References…"
        )
    english_stats: dict = {}
    english = chat.stream_answer(
        english_prompt,
        model=tutor_model,
        metrics=english_stats,
        emit=lambda _text: None,
        temperature=0.65,
        num_predict=2000,
    ).strip()
    if not english:
        raise RuntimeError(
            "The local model did not return an English tutorial. Try again."
        )

    # prompts/electrician_university.prompt task."天南地北话电工".improvement8:
    # each tutorial starts with a heading title. The English model writes it
    # first; the Cantonese model translates it into the tutorial heading.
    english_title, english_body = _split_electrician_english_title(english)
    if not english_body:
        english_body = english

    if status is not None:
        status("Translating into casual Cantonese radio style…")
    translation_prompt = ELECTRICIAN_CANTONESE_TRANSLATION_PROMPT.format(
        english=english_body
    )
    translation_stats: dict = {}
    cantonese = chat.stream_answer(
        translation_prompt,
        model=tutor_model,
        metrics=translation_stats,
        emit=emit,
        temperature=0.35,
        num_predict=2600,
    ).strip()
    if not cantonese:
        if reset is not None:
            reset()
        raise RuntimeError(
            "The local model did not return a Cantonese tutorial. Try again."
        )

    cantonese_title, cantonese = _split_electrician_cantonese_title(cantonese)
    cantonese, glossary = _split_electrician_cantonese_glossary(cantonese)
    if not cantonese:
        if reset is not None:
            reset()
        raise RuntimeError(
            "The local model did not return a Cantonese tutorial. Try again."
        )

    # prompts/electrician_university.prompt task."天南地北话电工".improvement4:
    # the model sometimes leaves English technical terms or units in the
    # tutorial body. Repair the output first, then apply a deterministic
    # scrub so the spoken tutorial is entirely Cantonese.
    if _electrician_cantonese_latin_terms(cantonese):
        cantonese = _electrician_cantonese_remove_english(
            cantonese,
            tutor_model,
            emit=emit,
            reset=reset,
            status=status,
        )
        cleaned = _electrician_cantonese_scrub_english(cantonese, glossary)
        if cleaned != cantonese:
            cantonese = cleaned
            if reset is not None:
                reset()
            if emit is not None:
                emit(cantonese)
        if not cantonese:
            if reset is not None:
                reset()
            raise RuntimeError(
                "The local model did not return a Cantonese tutorial. "
                "Try again."
            )

    benchmark = {
        "end_to_end_ttft": translation_stats.get("request_ttft", 0.0),
        "prefill": translation_stats.get("prompt_eval_duration", 0.0),
        "load": translation_stats.get("load_duration", 0.0),
        "prompt_tokens": translation_stats.get("prompt_eval_count", 0),
        "prompt_tokens_cached": translation_stats.get(
            "prompt_eval_cached_count", 0
        ),
        "response_tokens": translation_stats.get("eval_count", 0),
        "total": translation_stats.get("request_ttft", 0.0)
        + translation_stats.get("eval_duration", 0.0),
    }
    module_scope = electrician_module_scope_label(
        ELECTRICIAN_CANTONESE_MODULE_START,
        ELECTRICIAN_CANTONESE_MODULE_END,
    )
    tutorial_scope = (
        f"{module_scope} + {ELECTRICIAN_CANTONESE_EXTRA_BOOK_LABEL}"
    )
    tutorial_title = (
        cantonese_title
        or english_title
        or _electrician_radio_fallback_title(cantonese, english_body)
    )
    if glossary:
        if status is not None:
            status("Caching English definitions for the technical terms…")
        glossary = fill_electrician_radio_definitions(glossary)
    result = {
        "title": tutorial_title,
        "cantonese": cantonese,
        "glossary": glossary,
        "english": english_body,
        "model": tutor_model,
        "tts_model": cantonese_tts_label(),
        "module_start": ELECTRICIAN_CANTONESE_MODULE_START,
        "module_end": ELECTRICIAN_CANTONESE_MODULE_END,
        "module_scope": tutorial_scope,
        "benchmark": chat.format_benchmark_line(benchmark),
        "audio_cache_key": electrician_radio_audio_cache_key(cantonese),
    }
    try:
        history_entry = append_electrician_radio_history(
            cantonese,
            english=english_body,
            glossary=glossary,
            model=tutor_model,
            tts_model=cantonese_tts_label(),
            module_start=ELECTRICIAN_CANTONESE_MODULE_START,
            module_end=ELECTRICIAN_CANTONESE_MODULE_END,
            module_scope=tutorial_scope,
            title=tutorial_title,
        )
        result["history_entry_id"] = str(history_entry.get("id") or "")
    except (OSError, RuntimeError):
        result["history_entry_id"] = ""
    return result


def _split_electrician_english_title(text: str) -> tuple[str, str]:
    """Split the optional TITLE line from the English tutorial body."""
    raw = str(text or "").strip()
    if not raw:
        return "", ""
    match = ELECTRICIAN_ENGLISH_TITLE_RE.match(raw)
    if match is None:
        return "", raw
    title = _electrician_radio_clean_title(match.group(1))
    return title, raw[match.end():].lstrip("\n")


def _split_electrician_cantonese_title(text: str) -> tuple[str, str]:
    """Split the streamed 【標題】 heading from the Cantonese body."""
    raw = str(text or "").strip()
    if not raw:
        return "", ""
    match = ELECTRICIAN_CANTONESE_TITLE_RE.match(raw)
    if match is None:
        return "", raw
    title = _electrician_radio_clean_title(match.group(1))
    return title, raw[match.end():].lstrip("\n")


def _split_electrician_cantonese_glossary(text: str) -> tuple[str, list[dict]]:
    """Split the streamed Cantonese tutorial from its glossary appendix.

    prompts/electrician_university.prompt task."天南地北话电工".improvement2:
    the written tutorial ends with a one-term-per-line English/Cantonese
    list that must be shown but never read aloud. The model is asked for an
    exact header; this helper also tolerates a few common header variants so
    a stray formatting change cannot make the glossary part of the audio.
    """
    raw = str(text or "").strip()
    if not raw:
        return "", []

    marker_match = ELECTRICIAN_CANTONESE_GLOSSARY_RE.search(raw)
    if marker_match is None:
        return raw, []

    tutorial = raw[: marker_match.start()].strip()
    glossary_text = raw[marker_match.end() :]
    glossary: list[dict] = []
    for line in glossary_text.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*•·]+|\d+[.)])\s*", "", line).strip()
        if not cleaned:
            continue
        parts = re.split(r"\s*(?:\||｜|—|–|：|:|\t)\s*", cleaned, maxsplit=1)
        if len(parts) != 2:
            continue
        english = parts[0].strip().strip("*`_ ")
        cantonese_term = parts[1].strip().strip("*`_ ")
        if not english or not cantonese_term:
            continue
        # Stop if the model starts a second prose section after the list.
        if " " in english and not re.search(r"[A-Za-z]", english):
            continue
        glossary.append(
            {"english": english, "cantonese": cantonese_term}
        )

    return tutorial, glossary


def _electrician_local_answer_cache_key(
    question: str, context: str, paragraph: str
) -> str:
    """Return the stable cache name for one local-answer case."""
    material = "\x00".join([question, paragraph, context])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]


def _electrician_local_answer_cache_path(
    question: str, context: str, paragraph: str
) -> Path:
    """Return the case-specific cache file for one local-answer case."""
    key = _electrician_local_answer_cache_key(question, context, paragraph)
    return ELECTRICIAN_LOCAL_ANSWER_CACHE_DIR / f"{key}.json"


def load_electrician_local_answer_cache(
    question: str, context: str, paragraph: str
) -> dict | None:
    """Return the saved answer for this exact case, or None.

    prompts/electrician_university.prompt
    task.case_based_question_local_answer_cache: a cached answer is only
    reused when the case (paragraph, question, and trailing context), cache
    version, and model all still match, so stale entries never leak into a
    different question.
    """
    path = _electrician_local_answer_cache_path(question, context, paragraph)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    if raw.get("version") != ELECTRICIAN_LOCAL_ANSWER_CACHE_VERSION:
        return None
    if raw.get("model") != ELECTRICIAN_LOCAL_ANSWER_MODEL:
        return None
    answer = str(raw.get("answer") or "").strip()
    if not answer:
        return None
    try:
        context_words = int(raw.get("context_words") or 0)
    except (TypeError, ValueError):
        context_words = len(context.split())
    return {
        "answer": answer,
        "model": ELECTRICIAN_LOCAL_ANSWER_MODEL,
        "context_words": context_words,
        "paragraph": str(raw.get("paragraph") or paragraph),
        "cached": True,
        "benchmark": "cache hit",
    }


def save_electrician_local_answer_cache(
    question: str,
    context: str,
    paragraph: str,
    result: dict,
) -> bool:
    """Persist one generated local answer to its case-specific file."""
    answer = str(result.get("answer") or "").strip()
    if not answer:
        return False
    path = _electrician_local_answer_cache_path(question, context, paragraph)
    payload = {
        "version": ELECTRICIAN_LOCAL_ANSWER_CACHE_VERSION,
        "question": question,
        "paragraph": paragraph,
        "context": context,
        "answer": answer,
        "model": ELECTRICIAN_LOCAL_ANSWER_MODEL,
        "context_words": result.get("context_words"),
        "created_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"
        ),
    }
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    except OSError:
        try:
            temporary.unlink()
        except OSError:
            pass
        return False
    return True


def answer_electrician_locally(
    question: str,
    context: str,
    paragraph: str = "",
    emit=None,
) -> dict:
    """Answer the most current paragraph's questions from the trailing 400 words.

    prompts/electrician_university.prompt task.better_local_answer (which
    builds on task.local_instant_answer): the "Local Answer" button sits next
    to every paragraph's YouTube button. It sends the answer text ending at
    that paragraph, then streams qwen4:35b-a3b's reply about the questions in
    the most current paragraph so the apprentice can compare it with the
    knowledge model's answer already on screen.
    """
    question = " ".join(str(question or "").split())
    context = str(context or "").strip()
    paragraph = " ".join(str(paragraph or "").split())
    if not context and paragraph:
        context = paragraph
    if not context:
        raise ValueError("Missing conversation context")
    if not paragraph:
        # The client normally sends the clicked paragraph explicitly. Fall
        # back to the context itself so older clients still work.
        paragraph = context
    # Keep only the trailing 400 words no matter what the client sent.
    words = context.split()
    if len(words) > ELECTRICIAN_LOCAL_ANSWER_CONTEXT_WORDS:
        context = " ".join(words[-ELECTRICIAN_LOCAL_ANSWER_CONTEXT_WORDS:])
    # prompts/electrician_university.prompt
    # task.case_based_question_local_answer_cache: a repeat click on the
    # same case streams the saved answer instead of regenerating it.
    cached = load_electrician_local_answer_cache(question, context, paragraph)
    if cached is not None:
        if emit is not None:
            emit(cached["answer"])
        return cached
    prompt = ELECTRICIAN_LOCAL_ANSWER_PROMPT.format(
        context=context,
        paragraph=paragraph,
        question=question or paragraph,
    )
    stats: dict = {}
    answer = chat.stream_answer(
        prompt,
        model=ELECTRICIAN_LOCAL_ANSWER_MODEL,
        metrics=stats,
        emit=emit,
    )
    answer = chat.strip_supporting_evidence(
        chat.strip_chunk_citations(answer or "")
    ).strip()
    result = {
        "answer": answer,
        "model": ELECTRICIAN_LOCAL_ANSWER_MODEL,
        "context_words": len(context.split()),
        "paragraph": paragraph,
        "cached": False,
        "benchmark": chat.format_benchmark_line(stats),
    }
    if answer:
        save_electrician_local_answer_cache(
            question, context, paragraph, result
        )
    return result


def random_electrician_qa() -> dict:
    """Generate and save one random question across the learned library.

    The question samples passages from up to three different books so the
    aggregate Q&A mode is not tied to whichever NEETS module happens to be
    first in the catalogue.
    """
    passages = _electrician_sample_passages(3)
    prompt = PDF_RANDOM_QA_PROMPT.format(
        title="Electrician University (all learned NEETS modules and NEC guide)",
        page="multiple",
        passage="\n\n".join(passages),
    )
    question = ""
    answer = ""
    for attempt in range(2):
        try:
            reply = chat.generate_text(
                prompt,
                model=chat.ANSWER_MODEL,
                temperature=0.45 + 0.2 * attempt,
                num_predict=420,
            )
        except RuntimeError:
            if attempt:
                raise
            continue
        parsed = _parse_pdf_qa_reply(reply)
        if parsed is not None:
            question, answer = parsed
            break
    if not question or not answer:
        raise RuntimeError(
            "The local model did not return a question and answer."
        )
    entry_id = f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:10]}"
    items = append_electrician_chat_history(
        question, answer, entry_id=entry_id
    )
    return {
        "id": entry_id,
        "question": question,
        "answer": answer,
        "items": items,
    }


def electrician_simplified_pdf_name(name: str) -> str:
    """Return the Simplified Chinese PDF name expected for an English book."""
    return f"{Path(name).stem}.simplified_chinese.pdf"


def electrician_book_entries() -> list[dict]:
    """Return the present electrician books in module order."""
    by_name = {
        entry["name"]: entry
        for entry in list_pdf_books(directory=ELECTRICIAN_BOOKS_DIR)
    }
    entries: list[dict] = []
    for book in ELECTRICIAN_BOOKS:
        entry = by_name.get(book["name"])
        if entry is None:
            continue
        entry = dict(entry)
        entry["title"] = book["title"]
        # NEETS PDF metadata often mislabels the running header as the
        # author; leave it blank so the reader shows "Author unknown".
        entry["author"] = ""
        entry["section"] = "electrician"
        entry["pdf"] = True
        # prompts/electrician_university.prompt task: a book whose
        # .simplified_chinese.pdf exists gets a "Simplified Chinese" button
        # that opens the translated PDF in the same page-by-page reader.
        simplified_name = electrician_simplified_pdf_name(entry["name"])
        simplified_path = ELECTRICIAN_BOOKS_DIR / simplified_name
        if simplified_path.is_file():
            entry["simplified_name"] = simplified_name
            entry["simplified_url"] = (
                f"/api/pdf_book_file?name={quote(simplified_name)}"
            )
        entries.append(entry)
    return entries


def _electrician_book_path(name: str) -> Path:
    """Return one PDF inside the electrician books directory."""
    path = pdf_book_path(name)
    if path is None or not path.is_file():
        raise ValueError("PDF book not found")
    if path.parent.resolve() != ELECTRICIAN_BOOKS_DIR.resolve():
        raise ValueError("Not an electrician book")
    return path


def electrician_translation_dir(name: str) -> Path:
    """Return the page_N.txt directory for one electrician PDF.

    The PDF file itself occupies books/<file>.pdf, so the per-page translation
    directory uses the PDF stem: books/<file>/page_N.txt.
    """
    path = _electrician_book_path(name)
    return path.parent / path.stem


def electrician_translation_page_path(name: str, page: int) -> Path:
    """Return the saved translated page file for one PDF page."""
    return electrician_translation_dir(name) / f"page_{int(page)}.txt"


def _electrician_translation_lock(name: str) -> threading.Lock:
    with _ELECTRICIAN_TRANSLATION_LOCKS_LOCK:
        lock = _ELECTRICIAN_TRANSLATION_LOCKS.get(name)
        if lock is None:
            lock = threading.Lock()
            _ELECTRICIAN_TRANSLATION_LOCKS[name] = lock
        return lock


def electrician_translation_status(name: str) -> dict:
    """Report which pages of an electrician PDF already have a translation."""
    path = _electrician_book_path(name)
    _reader, pages = _pdf_book_reader(path)
    directory = electrician_translation_dir(name)
    translated_pages: list[int] = []
    if directory.is_dir():
        for page in range(1, pages + 1):
            if (directory / f"page_{page}.txt").is_file():
                translated_pages.append(page)
    return {
        "name": path.name,
        "pages": pages,
        "translated": len(translated_pages),
        "translated_pages": translated_pages,
        "complete": pages > 0 and len(translated_pages) == pages,
        "model": ELECTRICIAN_TRANSLATION_MODEL,
    }


def _electrician_page_english(name: str, page: int) -> tuple[int, int, str]:
    """Extract one PDF page as readable English paragraphs."""
    path = _electrician_book_path(name)
    reader, pages = _pdf_book_reader(path)
    if pages <= 0:
        raise RuntimeError("The PDF has no pages")
    page = max(1, min(int(page), pages))
    with _PDF_BOOK_READER_LOCK:
        page_object = reader.pages[page - 1]
        text = page_object.extract_text() or ""
    paragraphs = _pdf_page_paragraphs(text, _pdf_page_glyph_codes(page_object))
    return page, pages, "\n\n".join(paragraphs).strip()


def read_electrician_translation_page(name: str, page: int) -> dict:
    """Return the saved English+Chinese text for one translated page."""
    file_path = electrician_translation_page_path(name, page)
    if not file_path.is_file():
        raise ValueError("This page has not been translated yet")
    return {
        "name": Path(name).name,
        "page": int(page),
        "text": file_path.read_text(encoding="utf-8", errors="replace"),
    }


def translate_electrician_book_page(name: str, page: int) -> dict:
    """Translate one electrician PDF page, save it, and return the result."""
    with _electrician_translation_lock(name):
        path = _electrician_book_path(name)
        file_path = electrician_translation_page_path(name, page)
        if file_path.is_file():
            status = electrician_translation_status(name)
            return {
                "name": path.name,
                "page": int(page),
                "text": file_path.read_text(
                    encoding="utf-8", errors="replace"
                ),
                **status,
            }

        page, pages, english = _electrician_page_english(name, page)
        if not english:
            raise RuntimeError(f"Page {page} has no extractable English text")
        chinese = chat.clean_translation(
            chat.generate_text(
                ELECTRICIAN_TRANSLATION_PROMPT.format(text=english),
                model=ELECTRICIAN_TRANSLATION_MODEL,
                temperature=0.1,
                num_predict=4096,
                num_ctx=chat.ANSWER_NUM_CTX,
            )
        )
        if not chinese:
            raise RuntimeError(
                "The translation model returned an empty answer"
            )
        content = (
            f"Page {page}\n\n"
            f"English:\n{english}\n\n"
            f"简体中文:\n{chinese}\n"
        )
        directory = electrician_translation_dir(name)
        directory.mkdir(parents=True, exist_ok=True)
        temporary = file_path.with_name(file_path.name + ".part")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(file_path)

        # Keep the original page image and readable HTML beside the text.
        try:
            ensure_electrician_page_html(name, page)
        except (OSError, RuntimeError, ValueError):
            pass

        status = electrician_translation_status(name)
        return {
            "name": path.name,
            "page": page,
            "pages": pages,
            "text": content,
            "html_url": (
                "/api/electrician_translation_page_html"
                f"?name={quote(path.name)}&page={page}"
            ),
            **status,
        }


def electrician_page_image_path(name: str, page: int) -> Path:
    """Return the original PDF page image saved beside page_N.html."""
    return electrician_translation_dir(name) / f"page_{int(page)}.png"


def electrician_page_html_path(name: str, page: int) -> Path:
    """Return the figure-preserving HTML page beside page_N.txt."""
    return electrician_translation_dir(name) / f"page_{int(page)}.html"


def _electrician_page_html_lock(name: str) -> threading.Lock:
    with _ELECTRICIAN_PAGE_HTML_LOCKS_LOCK:
        lock = _ELECTRICIAN_PAGE_HTML_LOCKS.get(name)
        if lock is None:
            lock = threading.Lock()
            _ELECTRICIAN_PAGE_HTML_LOCKS[name] = lock
        return lock


def _render_electrician_page_image(name: str, page: int) -> Path:
    """Render one PDF page to page_N.png so all graphs are preserved."""
    target = electrician_page_image_path(name, page)
    try:
        if target.is_file() and target.stat().st_size > 0:
            return target
    except OSError:
        pass
    path = _electrician_book_path(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    prefix = target.with_name(
        f"{target.stem}.tmp-{os.getpid()}-{threading.get_ident()}"
    )
    rendered = Path(str(prefix) + ".png")
    commands = [
        [
            "pdftoppm",
            "-f",
            str(int(page)),
            "-l",
            str(int(page)),
            "-png",
            "-r",
            str(ELECTRICIAN_PAGE_IMAGE_DPI),
            "-singlefile",
            str(path),
            str(prefix),
        ],
        [
            "pdftocairo",
            "-png",
            "-r",
            str(ELECTRICIAN_PAGE_IMAGE_DPI),
            "-f",
            str(int(page)),
            "-l",
            str(int(page)),
            "-singlefile",
            str(path),
            str(prefix),
        ],
    ]
    last_error = ""
    for command in commands:
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=90
            )
        except FileNotFoundError:
            last_error = f"{command[0]} is not installed"
            continue
        except subprocess.SubprocessError as exc:
            last_error = str(exc)
            continue
        if result.returncode == 0 and rendered.is_file():
            try:
                rendered.replace(target)
            except OSError as exc:
                raise RuntimeError(
                    f"Could not store the PDF page image: {exc}"
                ) from exc
            return target
        last_error = " ".join(
            (result.stderr or result.stdout or "").split()
        )[:300]
        try:
            rendered.unlink(missing_ok=True)
        except OSError:
            pass
    raise RuntimeError(
        "Could not render the PDF page image"
        + (f": {last_error}" if last_error else "")
    )


def _split_electrician_bilingual_text(content: str) -> tuple[str, str]:
    """Split one saved page_N.txt into its English and Chinese parts."""
    body = content
    header = re.match(r"\s*Page\s+\d+\s*\n", body, re.I)
    if header:
        body = body[header.end():]
    english, chinese = body, ""
    if "简体中文:" in body:
        english, chinese = body.split("简体中文:", 1)
    if english.lstrip().startswith("English:"):
        english = english.lstrip()[len("English:"):]
    return english.strip(), chinese.strip()


def _electrician_html_paragraphs(text: str) -> str:
    """Render one page's text as escaped HTML paragraphs."""
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        block = " ".join(block.split())
        if block:
            paragraphs.append(f"<p>{escape(block)}</p>")
    return "\n".join(paragraphs) or '<p class="empty">（无内容）</p>'


def _build_electrician_page_html(
    name: str, page: int, image_name: str | None
) -> str:
    """Build the standalone figure-preserving HTML for one page."""
    text_path = electrician_translation_page_path(name, page)
    content = text_path.read_text(encoding="utf-8", errors="replace")
    english, chinese = _split_electrician_bilingual_text(content)
    title = escape(f"{Path(name).stem} — Page {int(page)}")
    figure = ""
    if image_name:
        figure = (
            '<figure class="original">'
            f'<img src="{escape(image_name)}" '
            f'alt="Original PDF page {int(page)}" loading="lazy">'
            f'<figcaption>Original PDF page {int(page)}</figcaption>'
            "</figure>"
        )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{ color-scheme: light; }}
  body {{
    margin: 0;
    padding: 18px 20px 28px;
    background: #f7f5ef;
    color: #1c1c1c;
    font-family: "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei",
      -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 15px;
    line-height: 1.7;
  }}
  header {{
    position: sticky;
    top: 0;
    z-index: 1;
    margin: -18px -20px 16px;
    padding: 10px 20px;
    background: rgba(247, 245, 239, .96);
    border-bottom: 1px solid #d8d2c4;
    font-weight: 700;
    font-size: 13px;
    letter-spacing: .04em;
    color: #6b5b3e;
  }}
  figure.original {{
    margin: 0 0 20px;
    padding: 10px;
    background: #fff;
    border: 1px solid #ddd6c8;
    border-radius: 8px;
    box-shadow: 0 2px 10px rgba(80, 63, 31, .08);
    text-align: center;
  }}
  figure.original img {{
    display: block;
    max-width: 100%;
    height: auto;
    margin: 0 auto;
  }}
  figcaption {{
    margin-top: 8px;
    color: #8a806e;
    font-size: 11px;
    letter-spacing: .03em;
  }}
  section {{ margin-top: 18px; }}
  h2 {{
    margin: 0 0 8px;
    color: #8a5a14;
    font-size: 14px;
    letter-spacing: .06em;
    text-transform: uppercase;
  }}
  section.zh h2 {{ text-transform: none; }}
  p {{ margin: 0 0 .75em; text-align: justify; }}
  p.empty, .missing {{ color: #9b9280; font-style: italic; }}
  .missing {{ margin-bottom: 18px; }}
</style>
</head>
<body>
<header>{title}</header>
{figure}
<section class="en">
<h2>English</h2>
{_electrician_html_paragraphs(english)}
</section>
<section class="zh">
<h2>简体中文</h2>
{_electrician_html_paragraphs(chinese)}
</section>
</body>
</html>
"""


def ensure_electrician_page_html(name: str, page: int) -> Path:
    """Create page_N.html (with the original page image) when needed."""
    page = int(page)
    text_path = electrician_translation_page_path(name, page)
    if not text_path.is_file():
        raise ValueError("This page has not been translated yet")
    html_path = electrician_page_html_path(name, page)
    image_path = electrician_page_image_path(name, page)
    with _electrician_page_html_lock(name):
        try:
            fresh = (
                html_path.is_file()
                and html_path.stat().st_mtime >= text_path.stat().st_mtime
                and image_path.is_file()
                and image_path.stat().st_size > 0
            )
        except OSError:
            fresh = False
        if fresh:
            return html_path
        image_name: str | None = None
        try:
            image_name = _render_electrician_page_image(name, page).name
        except (OSError, RuntimeError):
            image_name = None
        document = _build_electrician_page_html(name, page, image_name)
        html_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = html_path.with_name(html_path.name + ".part")
        temporary.write_text(document, encoding="utf-8")
        temporary.replace(html_path)
        return html_path


def ensure_electrician_book_html(
    name: str, progress=None, force: bool = False
) -> dict:
    """Create page_N.html for every translated page of one book."""
    status = electrician_translation_status(name)
    pages = [int(page) for page in status.get("translated_pages", [])]
    created = 0
    errors: list[dict] = []
    for index, page in enumerate(pages, start=1):
        if not force:
            try:
                html_path = electrician_page_html_path(name, page)
                image_path = electrician_page_image_path(name, page)
                text_path = electrician_translation_page_path(name, page)
                if (
                    html_path.is_file()
                    and html_path.stat().st_mtime >= text_path.stat().st_mtime
                    and image_path.is_file()
                ):
                    continue
            except OSError:
                pass
        try:
            ensure_electrician_page_html(name, page)
            created += 1
        except (OSError, RuntimeError, ValueError) as exc:
            errors.append({"page": page, "error": str(exc)})
        if progress is not None:
            try:
                progress(index, len(pages), page)
            except Exception:
                pass
    return {
        "name": status.get("name", name),
        "pages": len(pages),
        "created": created,
        "errors": errors,
    }


def read_electrician_page_html(
    name: str, page: int, browser: bool = False
) -> str:
    """Return one figure-preserving page_N.html document."""
    path = ensure_electrician_page_html(name, page)
    document = path.read_text(encoding="utf-8", errors="replace")
    if browser:
        image = electrician_page_image_path(name, page)
        url = (
            "/api/electrician_translation_page_image"
            f"?name={quote(Path(name).name)}&page={int(page)}"
        )
        document = document.replace(
            f'src="{escape(image.name)}"', f'src="{escape(url)}"'
        )
    return document


__all__ = [
    "ELECTRICIAN_BOOKS",
    "ELECTRICIAN_BOOKS_DIR",
    "ELECTRICIAN_BOOKS_BY_NAME",
    "ELECTRICIAN_CASE_STUDY_CHAT_NAME",
    "ELECTRICIAN_CASE_STUDY_HISTORY_PATH",
    "ELECTRICIAN_CASE_STUDY_TUTOR_PROMPT",
    "ELECTRICIAN_KNOWLEDGE_DIR",
    "ELECTRICIAN_LEARN_LOG",
    "ELECTRICIAN_ALL_CHAT_NAME",
    "electrician_all_chunks",
    "electrician_case_study_context",
    "electrician_module_scope_details",
    "electrician_module_scope_label",
    "ELECTRICIAN_CHAT_HISTORY_PATH",
    "ELECTRICIAN_RADIO_HISTORY_PATH",
    "ELECTRICIAN_RADIO_DEFINITION_PATH",
    "fill_electrician_radio_definitions",
    "lookup_electrician_radio_definition",
    "ELECTRICIAN_LOCAL_ANSWER_CACHE_DIR",
    "ELECTRICIAN_LOCAL_ANSWER_CONTEXT_WORDS",
    "ELECTRICIAN_LOCAL_ANSWER_MODEL",
    "ELECTRICIAN_TRANSLATION_MODEL",
    "load_electrician_local_answer_cache",
    "save_electrician_local_answer_cache",
    "append_electrician_case_study_history",
    "append_electrician_chat_history",
    "append_electrician_radio_history",
    "answer_electrician_locally",
    "delete_electrician_case_study_history",
    "delete_electrician_chat_history",
    "delete_electrician_radio_history",
    "electrician_book_entries",
    "electrician_simplified_pdf_name",
    "electrician_translation_dir",
    "electrician_translation_page_path",
    "electrician_translation_status",
    "electrician_page_html_path",
    "electrician_page_image_path",
    "ensure_electrician_book_html",
    "ensure_electrician_page_html",
    "read_electrician_page_html",
    "read_electrician_translation_page",
    "translate_electrician_book_page",
    "electrician_university_status",
    "ensure_electrician_books",
    "get_electrician_case_study_history_entry",
    "get_electrician_case_study_state",
    "get_electrician_chat_history_entry",
    "get_electrician_chat_state",
    "learn_electrician_books",
    "load_electrician_case_study_history",
    "load_electrician_chat_history",
    "load_electrician_radio_history",
    "random_electrician_qa",
    "start_electrician_case_study",
    "start_electrician_cantonese_tutorial",
    "start_electrician_learning",
    "start_electrician_image_lookup",
]

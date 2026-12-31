#!/usr/bin/env python3
"""Translate a PDF to Simplified Chinese with a local Ollama model while
preserving every figure, table and diagram of the original.

Pipeline
========
1.  **Extract** every text block (and, more importantly, every *text line*
    with its bbox, font size, colour and bold flag) with PyMuPDF.
2.  **Translate** the segments with Ollama, several per request, each one
    wrapped in ``<<<ITEM n>>> … <<<END n>>>`` tags so multi-line paragraphs
    cannot be mixed up (plain "1. 2. 3." numbering collides with numbered
    lists in the source).  Long blocks are split at sentence boundaries.
    Every result is validated (length ratio, line count, numeric tokens) and
    re-requested until complete.  Results are cached in
    ``<output>.cache.json`` so a run can be resumed.
3.  **Redact** only the original *glyphs*: one redaction annotation per text
    line with ``fill=False`` and text-only removal, so vector artwork
    (table rules, coloured header cells) and raster figures are untouched.
4.  **Typeset** the translation into the block's own rectangle, keeping the
    original text colour, a matching leading (lineheight) and shrinking the
    font only as much as needed.  Fit is computed up front with real font
    metrics, so text is never lost.
5.  Embed a *subset* of Noto Sans CJK SC (regular + bold) containing only the
    glyphs used by the document (a few KB instead of 16 MB).

Usage
=====
::

    .venv/bin/python translate_pdf_to_chinese.py book.pdf            # whole book
    .venv/bin/python translate_pdf_to_chinese.py book.pdf --workers 3
    .venv/bin/python translate_pdf_to_chinese.py --check

Requires: ``pymupdf requests fonttools brotli otf2ttf`` and the font
``/opt/homebrew/Caskroom/font-noto-sans-cjk-sc/2.004/NotoSansCJKsc-Regular.otf``
(``brew install --cask font-noto-sans-cjk-sc``).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterable, Sequence

import pymupdf
import requests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_MODEL = "qwen4:35b-a3b"
FONT_DIR = "/opt/homebrew/Caskroom/font-noto-sans-cjk-sc/2.004"
DEFAULT_CJK_FONT = f"{FONT_DIR}/NotoSansCJKsc-Regular.otf"
DEFAULT_CJK_FONT_BOLD = f"{FONT_DIR}/NotoSansCJKsc-Bold.otf"

DEFAULT_BATCH = 20          # max blocks per Ollama request
MAX_BATCH_CHARS = 4800      # max source characters per Ollama request
CHUNK_CHARS = 600           # split blocks longer than this (at line breaks)
MIN_SCALE = 0.45            # smallest font scale we will typeset at

CJK_RE = re.compile(r"[\u3400-\u9fff]")
WORD_RE = re.compile(r"[A-Za-z][A-Za-z'’\-]*")
TRANS_CHAR_RE = re.compile(r"[A-Za-z]{2,}")
SUPERSCRIPT_TRANS = str.maketrans(
    "⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉", "01234567890123456789"
)

# Fixed strings that must always get the standard Chinese wording.
FIXED_TRANSLATIONS = {
    "unclassified": "非密级",
    "for official use only": "仅供官方使用",
    "confidential": "机密",
    "secret": "秘密",
    "top secret": "绝密",
}
DIST_RE = re.compile(r"^distribution statement ([a-x])$", re.I)

SYSTEM_PROMPT = (
    "You are a professional technical translator. Translate every item "
    "between <<<ITEM n>>> and <<<END n>>> into accurate, fluent Simplified "
    "Chinese (简体中文).\n"
    "Reply with exactly the same structure and the same numbers:\n"
    "<<<ITEM 1>>>\n<translation>\n<<<END 1>>>\n<<<ITEM 2>>>\n...\n"
    "Rules:\n"
    "1. Return every item exactly once, in the original order. Never merge, "
    "split, summarise or omit items. Translate every sentence completely.\n"
    "2. Keep numbers, equations, units (V, A, Ω, °C, m, kg), figure/table "
    "references, question/answer labels (Q1., A2.), acronyms and proper names "
    "intact.\n"
    "3. Use standard mainland-Chinese electrical engineering terminology.\n"
    "4. For a single word or short table cell, output only the Chinese term — "
    "no pinyin, no parentheses, no explanation."
)


# ---------------------------------------------------------------------------
# Step 1 – extraction
# ---------------------------------------------------------------------------
def extract_blocks(page: pymupdf.Page) -> list[dict]:
    """Text blocks of *page* with line-level geometry.

    A block's bbox in this PDF may span a figure because the source contains
    whitespace-only lines around images, so we recompute the bbox from the
    non-empty lines only and keep the individual line rects for redaction.
    """
    blocks: list[dict] = []
    for b in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        if b["type"] != 0:
            continue
        lines: list[dict] = []
        for line in b["lines"]:
            text = "".join(s["text"] for s in line["spans"])
            if not text.strip():
                continue
            spans = [s for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            sizes = [s["size"] for s in spans for _ in s["text"].strip()]
            colors = [s["color"] for s in spans for _ in s["text"].strip()]
            bold = sum(len(s["text"]) for s in spans if s["flags"] & 16) * 2 >= sum(
                len(s["text"]) for s in spans
            )
            lines.append(
                {
                    "text": text,
                    "bbox": pymupdf.Rect(line["bbox"]),
                    "size": sorted(sizes)[len(sizes) // 2],
                    "color": max(set(colors), key=colors.count),
                    "bold": bold,
                }
            )
        if not lines:
            continue
        bbox = pymupdf.Rect(lines[0]["bbox"])
        for ln in lines[1:]:
            bbox |= ln["bbox"]
        sizes = sorted(ln["size"] for ln in lines)
        colors = [ln["color"] for ln in lines]
        blocks.append(
            {
                "bbox": bbox,
                "text": "\n".join(ln["text"].rstrip() for ln in lines),
                "size": sizes[len(sizes) // 2],
                "color": max(set(colors), key=colors.count),
                "bold": sum(ln["bold"] for ln in lines) * 2 >= len(lines),
                "lines": lines,
            }
        )
    return blocks


def needs_translation(text: str) -> bool:
    return bool(TRANS_CHAR_RE.search(text))


_LIST_ITEM = re.compile(r"^\s*(?:\(?\d{1,2}[.)]|\[[0-9]{1,2}\])\s+\S")


def _same_column(a: dict, b: dict, tol: float = 22.0) -> bool:
    """True if two lines visually belong to the same column/cell."""
    ax0, ay0, ax1, ay1 = a["bbox"]
    bx0, by0, bx1, by1 = b["bbox"]
    left = abs(ax0 - bx0) <= tol
    centred = abs((ax0 + ax1) - (bx0 + bx1)) / 2 <= tol
    return left or centred


def page_segments(page: pymupdf.Page) -> list[dict]:
    """Group the page's text lines into translation units.

    Lines are first bucketed into visual rows.  A row with several lines is a
    table row: every cell becomes its own unit (so tabular layout survives).
    Consecutive single-line rows that form a column (same left edge or same
    centre) and follow each other at normal leading are merged into one
    paragraph / cell, even when PyMuPDF reported them as separate blocks —
    this is what keeps split header cells such as "RELIABILITY / LEVEL PER /
    1,000 HRS" together.
    """
    lines = [ln for block in extract_blocks(page) for ln in block["lines"]]
    if not lines:
        return []
    lines.sort(key=lambda ln: (round(ln["bbox"].y0, 1), ln["bbox"].x0))

    rows: list[list[dict]] = []
    for ln in lines:
        placed = False
        for row in rows[-3:]:
            ref = row[0]
            h = min(ref["bbox"].height, ln["bbox"].height) or 1
            overlap = min(ref["bbox"].y1, ln["bbox"].y1) - max(
                ref["bbox"].y0, ln["bbox"].y0)
            if overlap > 0.5 * h:
                row.append(ln)
                placed = True
                break
        if not placed:
            rows.append([ln])

    segments: list[dict] = []

    def _parent(ln: dict) -> dict | None:
        """Find a table cell above that this line continues (centred column)."""
        cb = (ln["bbox"].x0 + ln["bbox"].x1) / 2
        for seg in reversed(segments[-14:]):
            if not seg.get("cell") or not seg["lines"]:
                continue
            p = seg["lines"][-1]
            ca = (p["bbox"].x0 + p["bbox"].x1) / 2
            pitch = ln["bbox"].y0 - p["bbox"].y0
            wa = max(p["bbox"].width, 1.0)
            wb = max(ln["bbox"].width, 1.0)
            if (abs(ca - cb) <= 1.5
                    and len(seg["lines"]) < 4
                    and abs(p["size"] - ln["size"]) <= 0.7
                    and max(wa, wb) / min(wa, wb) <= 1.8
                    and 0.85 * ln["size"] <= pitch <= 1.75 * ln["size"]):
                return seg
        return None

    for row in rows:
        row.sort(key=lambda ln: ln["bbox"].x0)
        if len(row) > 1:                      # table row -> one unit per cell
            for ln in row:
                parent = _parent(ln)
                if parent is not None:
                    parent["lines"].append(ln)
                    parent["stacked"] = True
                else:
                    segments.append({"lines": [ln], "cell": True,
                                     "stacked": False})
            continue
        ln = row[0]
        parent = _parent(ln)
        if parent is not None:
            parent["lines"].append(ln)
            parent["stacked"] = True
            continue
        prev = segments[-1] if segments else None
        if (prev is not None and not prev.get("cell") and prev["lines"]
                and _LIST_ITEM.match(ln["text"])
                and _LIST_ITEM.match(prev["lines"][0]["text"])):
            prev = None          # a new numbered list item starts here
        if prev is not None and not prev.get("cell") and prev["lines"]:
            p = prev["lines"][-1]
            pitch = ln["bbox"].y0 - p["bbox"].y0
            wa = max(p["bbox"].width, 1.0)
            wb = max(ln["bbox"].width, 1.0)
            left_match = abs(p["bbox"].x0 - ln["bbox"].x0) <= 22.0
            ratio_ok = (left_match
                        or max(wa, wb) / min(wa, wb) <= 1.8)
            if (_same_column(p, ln)
                    and abs(p["size"] - ln["size"]) <= 0.7
                    and ratio_ok
                    and 0.85 * ln["size"] <= pitch <= 1.75 * ln["size"]):
                prev["lines"].append(ln)
                continue
        segments.append({"lines": [ln], "cell": False, "stacked": False})

    out: list[dict] = []
    for seg in segments:
        ls = seg["lines"]
        size, color, bold, lh = segment_style(ls)
        rect = segment_rect(ls)
        lefts = [ln["bbox"].x0 for ln in ls]
        centred = (
            len(ls) > 1
            and max(lefts) - min(lefts) > 6.0
            and max(abs((ln["bbox"].x0 + ln["bbox"].x1) / 2
                        - (rect.x0 + rect.x1) / 2) for ln in ls) <= 2.0
        )
        text = "\n".join(l["text"].rstrip() for l in ls)
        out.append({
            "lines": ls,
            "rect": rect,
            "size": size,
            "color": color,
            "bold": bold,
            "lh": lh,
            "align": 1 if centred else 0,
            "keep_lines": seg.get("stacked", False) or _is_listy(ls),
            "text": text,
        })
    return out


_LIST_LINE = re.compile(
    r"^\s*(\(?\w{0,2}\d+[.)]\s|[-•*]\s|"
    r"[A-Z][A-Z0-9 ,&/().'’\-]{2,}\s*[—–])")


def _is_listy(lines: Sequence[dict]) -> bool:
    """Glossaries and answer lists keep their line breaks; prose does not."""
    if len(lines) < 3:
        return False
    hits = sum(bool(_LIST_LINE.match(ln["text"])) for ln in lines)
    return hits >= max(2, int(0.4 * len(lines)))


def _reflow(zh: str) -> str:
    """Collapse the model's line breaks for prose (CJK joins without a space)."""
    def repl(m: re.Match) -> str:
        before = zh[m.start() - 1] if m.start() else ""
        after = zh[m.end()] if m.end() < len(zh) else ""
        if CJK_RE.match(before) or CJK_RE.match(after):
            return ""
        return " "

    s = re.sub(r"[ \t]*\n[ \t]*", repl, zh)
    return re.sub(r"[ \t]{2,}", " ", s).strip()


def segment_rect(lines: Sequence[dict]) -> pymupdf.Rect:
    r = pymupdf.Rect(lines[0]["bbox"])
    for ln in lines[1:]:
        r |= ln["bbox"]
    return r


def segment_style(lines: Sequence[dict]) -> tuple[float, int, bool, float]:
    sizes = sorted(ln["size"] for ln in lines)
    colors = [ln["color"] for ln in lines]
    size = sizes[len(sizes) // 2]
    color = max(set(colors), key=colors.count)
    bold = sum(ln["bold"] for ln in lines) * 2 >= len(lines)
    if len(lines) >= 2:
        ys = [(ln["bbox"].y0 + ln["bbox"].y1) / 2 for ln in lines]
        lh = (ys[-1] - ys[0]) / (len(ys) - 1) / max(size, 1e-3)
        lh = min(1.45, max(1.14, lh))
    else:
        lh = 1.18
    return size, color, bold, lh


def fixed_translation(text: str) -> str | None:
    s = text.strip()
    m = DIST_RE.match(s)
    if m:
        return f"发行声明 {m.group(1).upper()}"
    return FIXED_TRANSLATIONS.get(s.lower())


# ---------------------------------------------------------------------------
# Step 2 – chunking
# ---------------------------------------------------------------------------
def split_chunks(text: str, limit: int = CHUNK_CHARS) -> list[str]:
    """Split *text* into chunks of ~limit chars, ending at sentence boundaries.

    Cutting a paragraph mid-sentence makes the model "finish" the sentence in
    one chunk and repeat it at the start of the next, so a chunk is only closed
    when the last line ends with terminal punctuation (up to 1.6x the limit).
    """
    if len(text) <= limit:
        return [text]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for line in text.split("\n"):
        while len(line) > limit * 2:      # pathological single line
            cut = line.rfind(". ", 0, limit)
            cut = cut + 1 if cut > limit // 3 else limit
            piece, line = line[:cut], line[cut:].lstrip()
            if cur:
                chunks.append("\n".join(cur))
                cur, cur_len = [], 0
            chunks.append(piece)
        cur.append(line)
        cur_len += len(line) + 1
        sentence_end = re.search(r'[.!?;:]["”’)\]]?\s*$', line) is not None
        if cur_len >= limit and sentence_end:
            chunks.append("\n".join(cur))
            cur, cur_len = [], 0
        elif cur_len >= limit * 1.6:
            chunks.append("\n".join(cur))
            cur, cur_len = [], 0
    if cur:
        chunks.append("\n".join(cur))
    return chunks


# ---------------------------------------------------------------------------
# Step 3 – Ollama (tag-delimited batches)
# ---------------------------------------------------------------------------
_SESSION = requests.Session()
_SESSION.headers.update({"Content-Type": "application/json"})

_TAG_RE = re.compile(r"<<<ITEM\s*(\d+)>>>\s*(.*?)\s*<<<END\s*\1>>>", re.S)


def _parse_tagged(raw: str, n: int) -> list[str]:
    parts: dict[int, str] = {}
    for m in _TAG_RE.finditer(raw):
        idx = int(m.group(1))
        if 1 <= idx <= n and idx not in parts:
            parts[idx] = m.group(2).strip()
    if 1 not in parts and n >= 1:
        # the model sometimes omits the opening tag of the first item
        m2 = re.search(r"<<<ITEM\s*2>>>", raw)
        head = raw[: m2.start()] if m2 else raw
        head = re.sub(r"<<<END\s*1>>>", "", head).strip()
        if head and not re.search(r"<<<ITEM", head):
            parts[1] = head
    return [parts.get(i, "") for i in range(1, n + 1)]


def _call_ollama(model: str, texts: Sequence[str], timeout: int = 1800) -> list[str]:
    """Translate a list of items delimited by ITEM/END tags in one request."""
    body = "\n".join(
        f"<<<ITEM {i + 1}>>>\n{t}\n<<<END {i + 1}>>>"
        for i, t in enumerate(texts)
    )
    payload = {
        "model": model,
        "system": SYSTEM_PROMPT,
        "prompt": body,
        "stream": False,
        "think": False,
        "keep_alive": "3h",
        "options": {
            "temperature": 0.1,
            "top_p": 0.9,
            "repeat_penalty": 1.05,
            "num_ctx": 16384,
        },
    }
    r = _SESSION.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=timeout)
    r.raise_for_status()
    raw = r.json().get("response", "")
    out = _parse_tagged(raw, len(texts))
    if not all(out):
        raise ValueError(
            f"only {sum(1 for o in out if o)}/{len(texts)} tagged items returned")
    return out


def _cjk_count(s: str) -> int:
    return len(CJK_RE.findall(s))


def _looks_complete(src: str, zh: str) -> bool:
    """Cheap quality gate to catch truncated or untranslated replies."""
    if not zh or not zh.strip():
        return False
    words = WORD_RE.findall(src)
    if len(words) < 3:
        return True
    cjk = _cjk_count(zh)
    if zh.strip() == src.strip():
        return False
    # Count only multi-letter words: single letters are usually answer
    # choices ("B, C, E, and G") and "and"/"or" may translate to a single
    # Chinese conjunction.  Formula lines such as "... 10.4 ohms" may also
    # keep their numbers and units, so half a CJK character per real word is
    # a safe lower bound.
    meaningful = [w for w in words if len(w) > 1]
    # Formula lines may translate "ohms" to "Ω" rather than "欧姆"; count
    # any non-ASCII character as localised for this gate.
    localised = cjk + len(re.findall(r"[^\x00-\x7f]", zh))
    if meaningful and localised < 0.5 * len(meaningful):
        return False

    def _nums(t: str) -> list[str]:
        # Normalise superscript digits (D² -> D2, 25² -> 252) and leading
        # decimal points (.7854 -> 0.7854), which PDF extraction and the
        # translation often render differently while preserving the value.
        t = t.translate(SUPERSCRIPT_TRANS)
        out = []
        for x in re.findall(
            r"(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?![A-Za-z0-9])", t
        ):
            x = x.replace(",", "")
            digits = sum(ch.isdigit() for ch in x)
            if digits >= 2 or "." in x:
                try:
                    x = format(float(x), ".12g")
                except ValueError:
                    pass
                out.append(x)  # ignore lone digits (list markers)
        return out

    src_nums = _nums(src)
    if src_nums:
        zh_nums = _nums(zh)
        if sum(1 for x in src_nums if x in zh_nums) < 0.9 * len(src_nums):
            return False
    # Source with many lines must not collapse into a handful of characters.
    src_lines = sum(1 for ln in src.splitlines() if ln.strip())
    if src_lines >= 5 and cjk < 1.6 * src_lines:
        return False
    return True


def _translate_group(
    model: str,
    items: list[tuple[str, str]],
    depth: int = 0,
) -> dict[str, str]:
    """Translate [(key, text)]; bisect the group on failure."""
    if not items:
        return {}
    try:
        out = _call_ollama(model, [t for _, t in items])
        good = {
            key: zh
            for (key, src), zh in zip(items, out)
            if _looks_complete(src, zh)
        }
        bad = [(k, s) for k, s in items if k not in good]
        if not bad:
            return good
        if len(items) == 1:
            return good
        # retry only the failed members (bisected for isolation)
        if depth >= 3:
            return good
        mid = len(bad) // 2
        good.update(_translate_group(model, bad[:mid], depth + 1))
        good.update(_translate_group(model, bad[mid:], depth + 1))
        return good
    except Exception:
        if len(items) == 1:
            if depth >= 2:
                return {}
            time.sleep(2 ** depth)
            return _translate_group(model, items, depth + 1)
        if depth >= 3:
            return {}
        mid = len(items) // 2
        res = _translate_group(model, items[:mid], depth + 1)
        res.update(_translate_group(model, items[mid:], depth + 1))
        return res


def make_batches(items: list[tuple[str, str]], max_items: int, max_chars: int):
    batch: list[tuple[str, str]] = []
    chars = 0
    for it in items:
        n = len(it[1])
        if batch and (len(batch) >= max_items or chars + n > max_chars):
            yield batch
            batch, chars = [], 0
        batch.append(it)
        chars += n
    if batch:
        yield batch


# ---------------------------------------------------------------------------
# Step 4 – font subsetting
# ---------------------------------------------------------------------------
_EXTRA_CHARS = (
    "0123456789"
    " -—–•·.,:;/\\()[]{}<>!?\"'“”‘’*+=_~|"
    "，。：；、？！「」『』《》【】（）"
    "°±×÷≈≠≤≥∞∑∏∫√∂"
    "αβγδεζηθικλμνξοπρστυφχψω"
    "ΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ"
    "→←↑↓↔⇒⇔∈∉⊂⊃∪∩∧∨¬∀∃"
    "§¶†‡©®™"
)


def subset_font(src: str, texts: Iterable[str], dst: str) -> None:
    """Subset *src* to the glyphs in *texts* and convert CFF -> glyf (TTF).

    PyMuPDF/mupdf renders subsetted CFF fonts incorrectly, so the subset is
    converted with ``otf2ttf`` before embedding.
    """
    from fontTools.subset import Options, Subsetter
    from fontTools.ttLib import TTFont

    chars = set(_EXTRA_CHARS)
    for t in texts:
        chars.update(t)

    font = TTFont(src)
    sub = Subsetter(options=Options(hinting=False, desubroutinize=True))
    sub.populate(text="".join(sorted(chars)))
    sub.subset(font)
    interim = dst + ".interim.otf"
    font.save(interim)

    otf2ttf = shutil.which("otf2ttf") or str(Path(sys.executable).with_name("otf2ttf"))
    if not Path(otf2ttf).exists():
        os.replace(interim, dst)
        return
    subprocess.run([otf2ttf, interim, "-o", dst], check=True, capture_output=True)
    try:
        os.unlink(interim)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Step 5 – typesetting
# ---------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"\s+|[\x21-\x7e]+|.", re.S)


def _wrap(font: pymupdf.Font, text: str, size: float, width: float) -> list[str]:
    """Greedy wrap using real glyph advances (CJK breaks anywhere)."""
    out: list[str] = []
    for para in text.split("\n"):
        if not para.strip():
            out.append("")
            continue
        line = ""
        for tok in _TOKEN_RE.findall(para):
            cand = line + tok
            if not line or font.text_length(cand, size) <= width:
                line = cand
            else:
                out.append(line.rstrip())
                line = tok.lstrip()
        out.append(line.rstrip())
    # avoid a line that starts with closing punctuation (orphan 。，）…)
    for i in range(1, len(out)):
        if out[i] and out[i][0] in "，。、；：？！）】》’”%" and out[i - 1]:
            out[i - 1] = out[i - 1] + out[i][0]
            out[i] = out[i][1:]
    return [ln for ln in out if ln or True]


def _fits(font: pymupdf.Font, text: str, size: float, lineheight: float,
          rect: pymupdf.Rect) -> bool:
    width = rect.width * 0.97
    lines = _wrap(font, text, size, width)
    if any(font.text_length(ln, size) > width + 0.5 for ln in lines):
        return False
    return len(lines) * size * lineheight <= rect.height * 0.96


def _rgb(color: int) -> tuple[float, float, float]:
    return ((color >> 16) & 255) / 255, ((color >> 8) & 255) / 255, (color & 255) / 255


def typeset_page(
    page: pymupdf.Page,
    jobs_in: Sequence[dict],
    fonts: dict[bool, tuple[str, str, pymupdf.Font]],
) -> tuple[int, list[str]]:
    """Redact original text lines and typeset the Chinese translations."""
    # obstacles below each segment: text lines and artwork already on the page
    obstacles: list[pymupdf.Rect] = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] == 0:
            for ln in b["lines"]:
                obstacles.append(pymupdf.Rect(ln["bbox"]))
        else:
            obstacles.append(pymupdf.Rect(b["bbox"]))

    jobs = []
    skipped: list[str] = []
    for job in jobs_in:
        zh = (job.get("zh") or "").strip()
        if not zh:
            continue
        rect = pymupdf.Rect(job["rect"])
        rect.x0 -= 0.6
        rect.x1 += 0.6
        rect.y0 -= 0.3
        rect.y1 += 0.9
        orig_y1 = rect.y1
        grow_to = page.rect.y1 - 34
        for r in obstacles:
            if (r.y0 > orig_y1 + 1
                    and r.x0 < rect.x1 - 2 and r.x1 > rect.x0 + 2):
                grow_to = min(grow_to, r.y0 - 1.5)
        fontname, fontfile, font = fonts[bool(job["bold"])]
        lh = job["lh"]

        def _best(r: pymupdf.Rect) -> tuple[float | None, float]:
            sc = 1.0
            while sc >= MIN_SCALE - 1e-9:
                if _fits(font, zh, job["size"] * sc, lh, r):
                    return job["size"] * sc, sc
                sc -= 0.05
            return None, sc

        size, s = _best(rect)
        if size is None and grow_to > orig_y1 + 2:
            rect.y1 = grow_to          # use the free space below
            size, s = _best(rect)
        if size is None:
            skipped.append(zh[:40])
            continue
        jobs.append((job, zh, fontname, fontfile, font, lh, size, s, rect))

    if not jobs:
        return 0, skipped

    # 1) remove the original glyphs, text only (keeps figures and vector art)
    for job, *_ in jobs:
        for ln in job["lines"]:
            r = pymupdf.Rect(ln["bbox"])
            r.x0 -= 1.0
            r.x1 += 1.0
            page.add_redact_annot(r)
    page.apply_redactions(
        images=pymupdf.PDF_REDACT_IMAGE_NONE,
        graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
        text=pymupdf.PDF_REDACT_TEXT_REMOVE,
    )

    # 2) draw the translations (embed each font once per page)
    written = 0
    problems: list[str] = []
    embedded: set[str] = set()
    for job, zh, fontname, fontfile, font, lh, size, scale, rect in jobs:
        if fontname not in embedded:
            page.insert_font(fontname=fontname, fontfile=fontfile)
            embedded.add(fontname)
        laid = "\n".join(_wrap(font, zh, size, rect.width * 0.94))
        rc = page.insert_textbox(
            rect,
            laid,
            fontname=fontname,
            fontfile=fontfile,
            fontsize=size,
            lineheight=lh,
            color=_rgb(job["color"]),
            align=job.get("align", 0),
        )
        if rc < 0:
            # PyMuPDF's wrapper disagreed with our fit maths: try smaller.
            s2 = scale - 0.05
            while s2 >= 0.3:
                rc = page.insert_textbox(
                    rect,
                    "\n".join(_wrap(font, zh, job["size"] * s2,
                                     rect.width * 0.94)),
                    fontname=fontname,
                    fontfile=fontfile,
                    fontsize=job["size"] * s2,
                    lineheight=lh,
                    color=_rgb(job["color"]),
                    align=job.get("align", 0),
                )
                if rc >= 0:
                    break
                s2 -= 0.05
            if rc < 0:
                # Last resort: put the English original back (never lose text).
                original = "\n".join(ln["text"].strip() for ln in job["lines"])
                page.insert_textbox(
                    rect,
                    original,
                    fontname="helv",
                    fontsize=job["size"] * 0.9,
                    lineheight=lh,
                    color=_rgb(job["color"]),
                    align=job.get("align", 0),
                )
                problems.append(zh[:40])
        if rc >= 0:
            written += 1
    return written, skipped + problems


# ---------------------------------------------------------------------------
# Step 6 – driver
# ---------------------------------------------------------------------------
def _sha(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:20]


def _save_cache(path: Path, cache: dict[str, str]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("input", nargs="?", help="source PDF")
    ap.add_argument("-o", "--output", help="output PDF")
    ap.add_argument("-m", "--model", default=DEFAULT_MODEL)
    ap.add_argument("--cjk-font", default=DEFAULT_CJK_FONT)
    ap.add_argument("--cjk-font-bold", default=DEFAULT_CJK_FONT_BOLD)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--start-page", type=int, default=1)
    ap.add_argument("--end-page", type=int, default=0)
    ap.add_argument("--cache")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if args.check:
        r = _SESSION.get(f"{OLLAMA_URL}/api/tags", timeout=10)
        r.raise_for_status()
        names = {m["name"] for m in r.json().get("models", [])}
        print(f"Ollama {OLLAMA_URL}: model {args.model} "
              f"{'available' if args.model in names else 'NOT FOUND'}")
        return

    if not args.input:
        ap.error("input PDF is required")

    src = Path(args.input).expanduser().resolve()
    dst = (Path(args.output).expanduser().resolve() if args.output
           else src.with_name(src.stem + ".simplified_chinese.pdf"))
    cache_path = (Path(args.cache).expanduser().resolve() if args.cache
                  else dst.with_suffix(".cache.json"))

    if not src.exists():
        sys.exit(f"input not found: {src}")
    for f in (args.cjk_font, args.cjk_font_bold):
        if not Path(f).exists():
            sys.exit(f"CJK font not found: {f}")

    cache: dict[str, str] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            print(f"[cache] {len(cache)} entries from {cache_path.name}")
        except Exception:
            cache = {}

    doc = pymupdf.open(src)
    total = len(doc)
    start = max(1, args.start_page)
    end = args.end_page if args.end_page > 0 else total
    end = min(end, total)

    # ---- collect segments and the units that still need translation ----
    pages: dict[int, list[dict]] = {}
    units: dict[str, str] = {}       # hash -> source text
    for pno in range(start - 1, end):
        jobs: list[dict] = []
        for seg in page_segments(doc.load_page(pno)):
            text = seg["text"]
            if not needs_translation(text):
                continue          # page numbers, formula fragments …
            job = seg
            fixed = fixed_translation(text)
            if fixed is not None:
                key = _sha("FIXED:" + text.strip().lower())
                cache.setdefault(key, fixed)
                job["keys"] = [key]
            else:
                keys = []
                for chunk in split_chunks(text):
                    key = _sha(chunk)
                    keys.append(key)
                    units.setdefault(key, chunk)
                job["keys"] = keys
            jobs.append(job)
        pages[pno] = jobs

    todo_keys = [k for k in units if k not in cache]
    n_jobs = sum(len(v) for v in pages.values())
    print(f"[plan] pages {start}-{end}/{total}: {n_jobs} translatable "
          f"segments; {len(units)} unique chunks; {len(todo_keys)} to "
          f"translate ({len(units) - len(todo_keys)} cached)")

    # ---- translate ----
    if todo_keys:
        items = [(k, units[k]) for k in todo_keys]
        batches = list(make_batches(items, args.batch_size, MAX_BATCH_CHARS))
        lock = threading.Lock()
        done = 0
        t0 = time.time()

        def work(batch: list[tuple[str, str]]) -> int:
            res = _translate_group(args.model, batch)
            with lock:
                cache.update(res)
                _save_cache(cache_path, cache)
            return len(res)

        with concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
            for n in ex.map(work, batches):
                done += n
                el = time.time() - t0
                rate = done / max(el, 1e-6)
                eta = (len(todo_keys) - done) / rate / 60 if rate else 0
                print(f"[translate] {done}/{len(todo_keys)} chunks, "
                      f"{rate * 60:.0f}/min, eta {eta:.1f} min", flush=True)

    still = [k for k in todo_keys if k not in cache]
    if still:
        print(f"[retry] {len(still)} chunk(s) individually", flush=True)

        def _one(k: str) -> tuple[str, str | None]:
            for attempt in range(2):
                try:
                    out = _call_ollama(args.model, [units[k]])[0]
                    if _looks_complete(units[k], out):
                        return k, out.strip()
                except Exception:
                    pass
                time.sleep(1 + attempt)
            return k, None

        with concurrent.futures.ThreadPoolExecutor(
                max_workers=min(3, args.workers)) as ex:
            futs = [ex.submit(_one, k) for k in still]
            for done, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                k, zh = fut.result()
                if zh:
                    cache[k] = zh
                if done % 10 == 0:
                    _save_cache(cache_path, cache)
                    print(f"[retry] {done}/{len(still)}", flush=True)
        _save_cache(cache_path, cache)

    missing = [k for k in todo_keys if k not in cache]
    if missing:
        print(f"[warn] {len(missing)} chunk(s) could not be translated; "
              f"their English text is kept verbatim")

    # ---- assemble translations per segment ----
    for pno, jobs in pages.items():
        for job in jobs:
            parts = [cache.get(k) for k in job["keys"]]
            if all(p is not None for p in parts):
                zh = "\n".join(parts)     # type: ignore[arg-type]
                job["zh"] = zh if job["keep_lines"] else _reflow(zh)
            else:
                job["zh"] = None

    # ---- fonts ----
    all_zh = [j["zh"] for jobs in pages.values() for j in jobs
              if j.get("zh")]
    tmpdir = Path(tempfile.mkdtemp(prefix="cjk_font_", dir=str(dst.parent)))
    regular = tmpdir / "regular.ttf"
    print("[font] subsetting Noto Sans CJK SC …", end="", flush=True)
    subset_font(args.cjk_font, all_zh, str(regular))
    bold = None
    if any(j["bold"] for jobs in pages.values() for j in jobs if j.get("zh")):
        bold = tmpdir / "bold.ttf"
        subset_font(args.cjk_font_bold, all_zh, str(bold))
    print(f" {regular.stat().st_size / 1024:.0f} KB"
          + (f" + bold {bold.stat().st_size / 1024:.0f} KB" if bold else ""))

    fonts = {False: ("CJK", str(regular), pymupdf.Font(fontfile=str(regular)))}
    if bold is not None:
        fonts[True] = ("CJK-B", str(bold), pymupdf.Font(fontfile=str(bold)))

    # ---- compose ----
    out = pymupdf.open()
    problems_all: list[str] = []
    written_total = 0
    for pno in range(start - 1, end):
        out.insert_pdf(doc, from_page=pno, to_page=pno)
        page = out.load_page(-1)
        n, probs = typeset_page(page, pages[pno], fonts)
        written_total += n
        problems_all.extend(probs)
        if (pno - start + 2) % 25 == 0 or pno == end - 1:
            print(f"[compose] {pno - start + 2}/{end - start + 1} pages")

    out.set_metadata({**doc.metadata, "title": dst.stem})
    out.save(str(dst), deflate=True, garbage=4, clean=True)
    out.close()
    doc.close()
    shutil.rmtree(tmpdir, ignore_errors=True)

    print(f"[done] {dst.name}: {written_total} segments typeset, "
          f"{dst.stat().st_size / 1_048_576:.1f} MiB")
    if problems_all:
        print(f"[warn] {len(problems_all)} segment(s) kept in English "
              f"(would not fit):")
        for p in problems_all[:5]:
            print("   ", p)


if __name__ == "__main__":
    main()

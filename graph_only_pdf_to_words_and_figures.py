#!/usr/bin/env python3
"""Convert image-only PDFs into searchable PDFs made of real text and figures.

The input PDF is expected to be "graph only" -- every page is a scanned or
screenshotted image, so there is no selectable text.  The converter renders
each page, asks a local vision model (``qwen4:35b-a3b`` by default) to identify
the book content area, text blocks, and figure/table regions, then rebuilds a
clean PDF in which:

* the Kindle/browser chrome is removed,
* text is real, selectable, and searchable,
* figures, photos, diagrams, and tables are embedded as cropped images,
* reading order is preserved, and
* long source pages may continue onto extra output pages instead of shrinking
  everything to an unreadable size.

Per-page analysis is cached in a work directory, so an interrupted conversion
can be resumed simply by running the same command again.

Typical use:

    python3 graph_only_pdf_to_words_and_figures.py book.pdf

That writes ``book.texts_and_images.pdf`` next to the source PDF.

Examples:

    # only try a few pages first
    python3 graph_only_pdf_to_words_and_figures.py book.pdf --pages 1-5,39,40

    # four concurrent model requests, then assemble the PDF
    python3 graph_only_pdf_to_words_and_figures.py book.pdf --jobs 4

    # rebuild the PDF from cached page analyses without calling the model
    python3 graph_only_pdf_to_words_and_figures.py book.pdf --assemble-only

Requires: pymupdf, Pillow, and a running Ollama server with a vision model.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

try:
    import pymupdf
except ImportError:  # pragma: no cover - PyMuPDF used to expose itself as fitz
    import fitz as pymupdf  # type: ignore

from PIL import Image


DEFAULT_MODEL = "qwen4:35b-a3b"
DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

# A page analysis is a normalized description of one source page.
# All bboxes are [x0, y0, x1, y1] with values in 0..1000, relative to the
# rendered page image (x relative to width, y relative to height).
ANALYSIS_PROMPT = """\
You are extracting the content of one book page from an image. The image may \
be a Kindle app screenshot, a scanned page, or a normal page render.

Ignore all app/browser chrome: the Kindle top toolbar, the side navigation \
arrows, the bottom slider and status line, and any other UI outside the book \
page. Do not include that chrome in the content box or in the text.

Return ONE JSON object with exactly this shape:
{
  "content_box": [x0, y0, x1, y1],
  "page_type": "cover|text|figure|table|mixed|blank",
  "texts": [
    {"text": "...", "bbox": [x0, y0, x1, y1],
     "role": "heading|subheading|body|caption|list|formula|table",
     "bold": true}
  ],
  "figures": [
    {"bbox": [x0, y0, x1, y1],
     "kind": "figure|table|diagram|photo|formula|cover",
     "description": "short description"}
  ]
}

Coordinate rules:
- Every bbox coordinate MUST be a normalized integer from 0 to 1000,
  relative to the FULL supplied image: x/width*1000 and y/height*1000.
- content_box is the book page only, excluding Kindle/browser chrome and
  blank app margins.

Text rules:
- Put readable prose in "texts", in reading order.
- Return complete lines or paragraphs, never isolated words, single letters,
  or punctuation fragments.
- Preserve line breaks inside lists and poetry.
- Set "bold": true only for visibly bold text.
- Do not transcribe words that are part of a figure, photo, diagram, table,
  or equation; those regions are captured as figures instead.

Figure rules:
- Put every non-text visual region in "figures": photos, diagrams, charts,
  tables, equations/formulas, and full-page cover artwork.
- Any mathematical or electrical equation, formula, or worked calculation is
  a figure -- especially when it contains fractions, radicals, subscripts or
  superscripts, or several aligned lines. Never put equations in "texts".
- A table (including its header and grid) is one figure.
- For a page that is entirely a cover or a single full-page image, put one
  figure and leave texts empty.
- If the page is blank, return empty texts and figures.

Be precise, complete, and return JSON only.
"""

FIGURE_PROMPT = """\
You are locating the visual regions of one book page image. The image may be a \
Kindle app screenshot, a scanned page, or a normal page render.

Ignore all app/browser chrome: the Kindle top toolbar, side navigation arrows, \
the bottom slider and status line, and any other UI outside the book page.

Return ONE JSON object with exactly this shape:
{
  "content_box": [x0, y0, x1, y1],
  "page_type": "cover|text|figure|table|mixed|blank",
  "figures": [
    {"bbox": [x0, y0, x1, y1],
     "kind": "figure|table|diagram|photo|formula|cover"}
  ]
}

Coordinate rules:
- Every bbox coordinate MUST be a normalized integer from 0 to 1000,
  relative to the FULL supplied image: x/width*1000 and y/height*1000.
- content_box is the book page only, excluding Kindle/browser chrome and
  blank app margins.

Figure rules:
- Put every non-text visual region in "figures": photos, diagrams, charts,
  tables, equations/formulas, and full-page cover artwork.
- Any mathematical or electrical equation, formula, or worked calculation is
  a figure -- especially when it contains fractions, radicals, subscripts or
  superscripts, or several aligned lines.
- A table (including its header and grid) is one figure.
- For a page that is entirely a cover or a single full-page image, put one
  figure and set page_type to "cover" or "figure".
- For a text-only page, return an empty figures list and page_type "text".
- If the page is blank, return empty figures and page_type "blank".

Return JSON only. Do not describe the figures.
"""

CHROME_PATTERNS = [
    re.compile(r"^kindle library$", re.I),
    re.compile(r"^learning reading speed", re.I),
    re.compile(r"^back to\b", re.I),
    re.compile(r"^\d+\s*(minute|minutes|hour|hours)\s+left\b", re.I),
    re.compile(r"^location\s+\d+\s+of\s+\d+", re.I),
    re.compile(r"^page\s+\d+\s+of\s+\d+", re.I),
    re.compile(r"^\d{1,3}\s*%\s*$"),
    re.compile(r"^(ugly'?s electrical references.*edition)$", re.I),
]

ROLE_STYLES = {
    "heading": dict(size=14.5, leading=1.18, before=7.0, after=4.0, bold=True, mono=False),
    "subheading": dict(size=11.5, leading=1.16, before=5.0, after=3.0, bold=True, mono=False),
    "body": dict(size=9.6, leading=1.24, before=0.5, after=1.8, bold=False, mono=False),
    "list": dict(size=9.5, leading=1.22, before=0.3, after=1.2, bold=False, mono=False),
    "caption": dict(size=8.3, leading=1.20, before=0.8, after=2.0, bold=False, mono=False),
    "formula": dict(size=9.0, leading=1.18, before=1.5, after=2.5, bold=False, mono=False),
    "table": dict(size=8.0, leading=1.14, before=1.5, after=2.5, bold=False, mono=True),
}

FONT_CANDIDATES = {
    "regular": [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ],
    "bold": [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ],
    "mono": [
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "/Library/Fonts/Courier New.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "C:/Windows/Fonts/cour.ttf",
    ],
}


class ConversionError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Command line / page ranges
# ---------------------------------------------------------------------------


def parse_page_spec(spec: str | None, page_count: int) -> list[int]:
    """Parse ``1-3,7,10-`` into one-based page numbers."""
    if not spec:
        return list(range(1, page_count + 1))

    selected: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, _, right = part.partition("-")
            start = int(left) if left.strip() else 1
            end = int(right) if right.strip() else page_count
            if start > end:
                start, end = end, start
            selected.update(range(start, end + 1))
        else:
            selected.add(int(part))
    return sorted(p for p in selected if 1 <= p <= page_count)


def safe_stem(path: Path) -> str:
    stem = path.stem.strip() or "document"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", stem)


def default_output_path(pdf_path: Path) -> Path:
    return pdf_path.with_name(f"{pdf_path.stem}.texts_and_images.pdf")


def default_work_dir(pdf_path: Path) -> Path:
    return pdf_path.with_name(f"{pdf_path.stem}_texts_and_images")


# ---------------------------------------------------------------------------
# Vision model client
# ---------------------------------------------------------------------------


class OllamaVisionClient:
    def __init__(self, model: str, url: str = DEFAULT_OLLAMA_URL, timeout: int = 900):
        self.model = model
        self.url = url.rstrip("/")
        self.timeout = timeout

    def _chat(
        self,
        prompt: str,
        image_bytes: bytes,
        *,
        page_number: int,
        debug_dir: Path | None,
        debug_name: str,
        num_predict: int,
    ) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": f"Analyze page {page_number} of the book. {prompt}",
                    "images": [base64.b64encode(image_bytes).decode("ascii")],
                }
            ],
            "stream": False,
            "think": False,
            "format": "json",
            "options": {
                "temperature": 0,
                "top_p": 0.9,
                "num_predict": num_predict,
            },
        }
        body = json.dumps(payload).encode("utf-8")
        last_error: Exception | None = None
        for attempt in range(1, 4):
            try:
                request = urllib.request.Request(
                    f"{self.url}/api/chat",
                    data=body,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    result = json.load(response)
                raw_text = str(result.get("message", {}).get("content", "")).strip()
                if debug_dir is not None:
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    (debug_dir / debug_name).write_text(
                        raw_text, encoding="utf-8"
                    )
                parsed = parse_json_object(raw_text)
                if not isinstance(parsed, dict):
                    raise ValueError("model did not return a JSON object")
                return parsed
            except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < 3:
                    time.sleep(1.5 * attempt)
        raise ConversionError(
            f"vision model failed for page {page_number}: {last_error}"
        )

    def analyze_page(
        self,
        image_bytes: bytes,
        *,
        page_number: int,
        debug_dir: Path | None = None,
    ) -> dict[str, Any]:
        return self._chat(
            ANALYSIS_PROMPT,
            image_bytes,
            page_number=page_number,
            debug_dir=debug_dir,
            debug_name=f"page_{page_number:04d}.response.txt",
            num_predict=8192,
        )

    def analyze_figures(
        self,
        image_bytes: bytes,
        *,
        page_number: int,
        debug_dir: Path | None = None,
    ) -> dict[str, Any]:
        return self._chat(
            FIGURE_PROMPT,
            image_bytes,
            page_number=page_number,
            debug_dir=debug_dir,
            debug_name=f"page_{page_number:04d}.figures.txt",
            num_predict=2048,
        )


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse JSON, tolerating markdown fences and small trailing commas."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in model response")
    candidate = cleaned[start : end + 1]
    candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
    return json.loads(candidate)


# ---------------------------------------------------------------------------
# Page analysis normalization
# ---------------------------------------------------------------------------


def _number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_bbox(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    box = [min(1000.0, max(0.0, _number(value[i]))) for i in range(4)]
    if value[2] is None or value[3] is None:
        return None
    # A few models occasionally swap x/y on a single box; keep only boxes
    # that still make sense after clamping.
    x0, y0, x1, y1 = box
    if x1 <= x0:
        x0, x1 = min(x0, x1), max(x0, x1)
    if y1 <= y0:
        y0, y1 = min(y0, y1), max(y0, y1)
    if x1 - x0 < 1.0 or y1 - y0 < 1.0:
        return None
    return [x0, y0, x1, y1]


def normalize_text(value: Any) -> str:
    text = str(value or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ")
    text = text.replace("\ufb01", "fi").replace("\ufb02", "fl")
    text = text.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines).strip()


def is_chrome_text(text: str, bbox: list[float] | None = None) -> bool:
    """Detect Kindle/browser chrome and OCR noise from toolbar icons."""
    first = text.split("\n", 1)[0].strip()
    lowered = first.lower()
    if any(pattern.search(first) for pattern in CHROME_PATTERNS):
        return True
    if "kindle library" in lowered:
        return True
    if "ugly's electrical references" in lowered:
        return True
    if lowered.strip(" .:;-") in {"description", "descriptions"}:
        return True
    if re.search(
        r"\b(back to|left in chapter|left in book|mins? left|minutes? left|hours? left)\b",
        lowered,
    ):
        return True
    if re.search(r"\bpage\s+\S+\s+of\s+\d+", lowered):
        return True
    if re.search(r"\blocation\s+\d+\s+of\s+\d+", lowered):
        return True

    # Toolbar/sidebar icons OCR as a few very short tokens or symbols.  Only
    # treat these as chrome near the top/bottom edges, so a legitimate short
    # line in the body is not discarded.
    tokens = re.findall(r"[A-Za-z0-9]+", first)
    if bbox is not None and (bbox[1] < 45.0 or bbox[3] > 955.0):
        if len(first) <= 4:
            return True
        if len(tokens) <= 5 and max((len(t) for t in tokens), default=0) <= 3:
            return True
    if not tokens and len(first) <= 4:
        return True
    return False


class SwiftOCRLayout:
    """Fast, local OCR with bounding boxes using Apple's Vision framework."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir
        self.source = (
            Path(__file__).resolve().parent
            / "app"
            / "server_parts"
            / "ocr_layout.swift"
        )
        self.binary = work_dir / "ocr_layout"
        self.error: str | None = None
        self._prepare()

    def _prepare(self) -> None:
        swiftc = shutil.which("swiftc")
        if not swiftc or not self.source.is_file():
            self.error = "swiftc or ocr_layout.swift is unavailable"
            return
        try:
            if (
                self.binary.is_file()
                and self.binary.stat().st_mtime >= self.source.stat().st_mtime
            ):
                return
            process = subprocess.run(
                [swiftc, "-O", str(self.source), "-o", str(self.binary)],
                capture_output=True,
                text=True,
                timeout=180,
            )
            if process.returncode != 0:
                self.error = (process.stderr or "swiftc failed").strip()
        except (OSError, subprocess.SubprocessError) as exc:
            self.error = str(exc)

    @property
    def available(self) -> bool:
        return self.error is None and self.binary.is_file()

    def recognize(self, image_path: Path) -> list[dict[str, Any]]:
        if not self.available:
            raise ConversionError(f"OCR unavailable: {self.error}")
        process = subprocess.run(
            [str(self.binary), str(image_path)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if process.returncode != 0:
            raise ConversionError(
                f"OCR failed for {image_path.name}: "
                f"{(process.stderr or '').strip()}"
            )
        try:
            rows = json.loads(process.stdout or "[]")
        except json.JSONDecodeError as exc:
            raise ConversionError(f"OCR returned invalid JSON: {exc}") from exc
        if not isinstance(rows, list):
            raise ConversionError("OCR did not return a JSON array")
        return rows


def bbox_area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def bbox_intersection_area(a: list[float], b: list[float]) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )


def bbox_center(box: list[float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def line_is_inside_figure(
    line_box: list[float],
    figure_boxes: list[list[float]],
) -> bool:
    """True when an OCR line belongs to a figure/table rather than prose."""
    line_area = max(1.0, bbox_area(line_box))
    cx, cy = bbox_center(line_box)
    for figure_box in figure_boxes:
        # A generous center test catches labels that sit just outside the
        # model's crop box.
        pad_x = (figure_box[2] - figure_box[0]) * 0.035 + 2.0
        pad_y = (figure_box[3] - figure_box[1]) * 0.06 + 2.0
        if (
            figure_box[0] - pad_x <= cx <= figure_box[2] + pad_x
            and figure_box[1] - pad_y <= cy <= figure_box[3] + pad_y
        ):
            return True
        if bbox_intersection_area(line_box, figure_box) / line_area > 0.40:
            return True
    return False


def _ocr_mergeable(
    previous: dict[str, Any],
    current: dict[str, Any],
    content_box: list[float],
) -> bool:
    prev_box = previous["bbox"]
    cur_box = current["bbox"]
    content_width = max(1.0, content_box[2] - content_box[0])
    prev_height = max(1.0, prev_box[3] - prev_box[1])
    cur_height = max(1.0, cur_box[3] - cur_box[1])
    line_height = max(prev_height, cur_height)

    gap = cur_box[1] - prev_box[3]
    if gap < -line_height * 0.35 or gap > line_height * 0.42:
        return False

    prev_width = prev_box[2] - prev_box[0]
    cur_width = cur_box[2] - cur_box[0]
    if prev_width < content_width * 0.55:
        return False
    if abs(cur_box[0] - prev_box[0]) > content_width * 0.035:
        overlap = max(
            0.0, min(prev_box[2], cur_box[2]) - max(prev_box[0], cur_box[0])
        )
        if overlap / max(1.0, min(prev_width, cur_width)) < 0.55:
            return False

    text = previous["text"].strip()
    next_text = current["text"].lstrip()
    if next_text.startswith(("•", "-", "*")):
        return False
    # Only join when the next line is an obvious continuation.  This keeps
    # one-entry-per-line structures such as a table of contents from being
    # collapsed into one giant paragraph.
    if not (
        next_text[:1].islower()
        or text.endswith(("-", ",", ";", ":", "and", "or", "of", "the", "to", "for"))
    ):
        return False
    return True


def ocr_lines_to_analysis(
    ocr_rows: list[dict[str, Any]],
    figure_raw: dict[str, Any],
    page_number: int,
) -> dict[str, Any]:
    """Combine fast OCR text with the vision model's figure boxes."""
    raw_figures: list[dict[str, Any]] = []
    for item in figure_raw.get("figures") or []:
        if not isinstance(item, dict):
            continue
        box = normalize_bbox(item.get("bbox"))
        if box is None:
            continue
        kind = str(item.get("kind", "figure") or "figure").lower().strip()
        if kind not in {"figure", "table", "diagram", "photo", "formula", "cover"}:
            kind = "figure"
        raw_figures.append({"bbox": box, "kind": kind})
    figure_boxes = [f["bbox"] for f in raw_figures]

    def looks_like_math(text: str) -> bool:
        words = text.split()
        if len(words) > 10:
            return False
        if "=" not in text and not re.search(
            r"\b(Volts?|Ohms?|Amps?|Microfarads?|Farads?)\b", text
        ):
            return False
        return bool(re.search(r"\d", text))

    lines: list[dict[str, Any]] = []
    for item in ocr_rows:
        if not isinstance(item, dict):
            continue
        text = normalize_text(item.get("text"))
        text = text.strip(" |")
        box = normalize_bbox(item.get("bbox"))
        if not text or box is None or is_chrome_text(text, box):
            continue
        if line_is_inside_figure(box, figure_boxes):
            continue
        confidence = _number(item.get("confidence"), 1.0)
        if confidence < 0.15:
            continue

        # A formula sometimes spills just outside the model's bbox (for
        # example the final "= 3 Microfarads").  If an OCR line looks like
        # math and sits beside a formula figure, absorb it into that figure so
        # the crop and the text layer do not split the equation.
        if looks_like_math(text) and raw_figures:
            cy = (box[1] + box[3]) / 2.0
            candidates: list[tuple[float, dict[str, Any]]] = []
            for figure in raw_figures:
                if figure["kind"] != "formula":
                    continue
                fb = figure["bbox"]
                vertical_gap = 0.0
                if cy < fb[1]:
                    vertical_gap = fb[1] - cy
                elif cy > fb[3]:
                    vertical_gap = cy - fb[3]
                horizontal_gap = 0.0
                if box[2] < fb[0]:
                    horizontal_gap = fb[0] - box[2]
                elif box[0] > fb[2]:
                    horizontal_gap = box[0] - fb[2]
                if vertical_gap <= 2.0 and horizontal_gap <= 35.0:
                    candidates.append((vertical_gap + horizontal_gap / 10.0, figure))
            if candidates:
                _, figure = min(candidates, key=lambda pair: pair[0])
                fb = figure["bbox"]
                figure["bbox"] = [
                    min(fb[0], box[0]),
                    min(fb[1], box[1]),
                    max(fb[2], box[2]),
                    max(fb[3], box[3]),
                ]
                continue

        lines.append({"text": text, "bbox": box, "confidence": confidence})

    lines.sort(key=lambda line: (line["bbox"][1], line["bbox"][0]))

    # Figure boxes may have grown while absorbing math lines.
    figure_boxes = [f["bbox"] for f in raw_figures]

    # Build a content box from everything that survived chrome/figure removal.
    all_boxes = [line["bbox"] for line in lines] + figure_boxes
    if all_boxes:
        content_box = union_bbox(all_boxes)
        if content_box is None:
            content_box = [40.0, 40.0, 960.0, 960.0]
        else:
            pad = 12.0
            content_box = [
                max(0.0, content_box[0] - pad),
                max(0.0, content_box[1] - pad),
                min(1000.0, content_box[2] + pad),
                min(1000.0, content_box[3] + pad),
            ]
    else:
        content_box = [40.0, 40.0, 960.0, 960.0]

    # Merge OCR lines that are clearly continuations of the same paragraph.
    blocks: list[dict[str, Any]] = []
    for line in lines:
        if blocks and _ocr_mergeable(blocks[-1], line, content_box):
            previous = blocks[-1]
            prev_text = previous["text"].rstrip()
            next_text = line["text"].lstrip()
            if prev_text.endswith("-") and next_text[:1].islower():
                merged_text = prev_text[:-1] + next_text
            else:
                merged_text = f"{prev_text} {next_text}"
            previous["text"] = merged_text
            previous["bbox"] = [
                min(previous["bbox"][0], line["bbox"][0]),
                min(previous["bbox"][1], line["bbox"][1]),
                max(previous["bbox"][2], line["bbox"][2]),
                max(previous["bbox"][3], line["bbox"][3]),
            ]
        else:
            block = dict(line)
            block["line_height"] = max(1.0, line["bbox"][3] - line["bbox"][1])
            blocks.append(block)
        if blocks:
            prev_line_height = blocks[-1].get(
                "line_height", max(1.0, blocks[-1]["bbox"][3] - blocks[-1]["bbox"][1])
            )
            blocks[-1]["line_height"] = max(
                prev_line_height, max(1.0, line["bbox"][3] - line["bbox"][1])
            )

    heights = [max(1.0, b.get("line_height", b["bbox"][3] - b["bbox"][1])) for b in blocks]
    median_height = statistics.median(heights) if heights else 10.0
    content_width = max(1.0, content_box[2] - content_box[0])

    texts: list[dict[str, Any]] = []
    for index, block in enumerate(blocks):
        text = block["text"].strip()
        if not text:
            continue
        box = block["bbox"]
        height = max(1.0, block.get("line_height", box[3] - box[1]))
        letters = [ch for ch in text if ch.isalpha()]
        uppercase_ratio = (
            sum(1 for ch in letters if ch.isupper()) / len(letters)
            if letters
            else 0.0
        )

        if (
            len(text) <= 160
            and uppercase_ratio > 0.82
            and len(letters) >= 3
            and re.match(r"^\d+\s+[A-Z]", text)
        ):
            text = re.sub(r"^\d+\s+", "", text, count=1)

        if (
            (len(text) <= 160 and uppercase_ratio > 0.82 and len(letters) >= 3)
            or (height > median_height * 1.8 and len(text) < 100)
        ):
            role = "heading"
        elif (
            box[0] - content_box[0] > content_width * 0.045
            and len(text) < 240
        ):
            role = "list"
        else:
            role = "body"

        # A short line immediately after an all-caps section heading is
        # usually its subheading (e.g. "Capacitance (C)").
        if (
            role == "body"
            and index > 0
            and texts
            and texts[-1]["role"] == "heading"
            and len(text) < 90
            and not text.endswith((".", ":", ";"))
        ):
            role = "subheading"

        texts.append(
            {
                "text": text,
                "bbox": box,
                "role": role,
                "bold": role in {"heading", "subheading"},
            }
        )

    page_type = str(figure_raw.get("page_type", "text") or "text").lower().strip()
    if page_type not in {"cover", "text", "figure", "table", "mixed", "blank"}:
        page_type = "text"
    if not texts and not raw_figures:
        page_type = "blank"
    elif raw_figures and texts:
        page_type = "mixed"
    elif raw_figures and not texts:
        page_type = "cover" if raw_figures[0]["kind"] == "cover" else "figure"
    elif texts and not raw_figures:
        page_type = "text"

    return {
        "page": page_number,
        "page_type": page_type,
        "content_box": content_box,
        "texts": texts,
        "figures": [
            {
                "type": "figure",
                "bbox": figure["bbox"],
                "kind": figure["kind"],
                "description": "",
            }
            for figure in raw_figures
        ],
    }


def clean_analysis(
    raw: dict[str, Any],
    page_number: int,
) -> dict[str, Any]:
    page_type = str(raw.get("page_type", "text") or "text").lower().strip()
    if page_type not in {"cover", "text", "figure", "table", "mixed", "blank"}:
        page_type = "text"

    content_box = normalize_bbox(raw.get("content_box"))
    text_items: list[dict[str, Any]] = []
    figure_items: list[dict[str, Any]] = []

    seen_texts: set[str] = set()
    for item in raw.get("texts") or []:
        if not isinstance(item, dict):
            continue
        text = normalize_text(item.get("text"))
        bbox = normalize_bbox(item.get("bbox"))
        if not text or bbox is None or is_chrome_text(text, bbox):
            continue
        role = str(item.get("role", "body") or "body").lower().strip()
        if role not in ROLE_STYLES:
            role = "body"
        key = re.sub(r"\s+", " ", text).casefold()
        if key in seen_texts:
            continue
        seen_texts.add(key)
        text_items.append(
            {
                "type": "text",
                "text": text,
                "bbox": bbox,
                "role": role,
                "bold": bool(item.get("bold", role in {"heading", "subheading"})),
            }
        )

    for item in raw.get("figures") or []:
        if not isinstance(item, dict):
            continue
        bbox = normalize_bbox(item.get("bbox"))
        if bbox is None:
            continue
        kind = str(item.get("kind", "figure") or "figure").lower().strip()
        if kind not in {"figure", "table", "diagram", "photo", "formula", "cover"}:
            kind = "figure"
        figure_items.append(
            {
                "type": "figure",
                "bbox": bbox,
                "kind": kind,
                "description": normalize_text(item.get("description")),
            }
        )

    all_boxes = [item["bbox"] for item in text_items + figure_items]
    if content_box is None:
        content_box = union_bbox(all_boxes) or [25.0, 45.0, 975.0, 965.0]

    # Trust a model box only when it has a plausible page-sized shape.
    cb_w = content_box[2] - content_box[0]
    cb_h = content_box[3] - content_box[1]
    if cb_w < 300 or cb_h < 300:
        content_box = union_bbox(all_boxes) or [25.0, 45.0, 975.0, 965.0]
        cb_w = content_box[2] - content_box[0]
        cb_h = content_box[3] - content_box[1]

    # If the model identified a full-page figure on a page that also has lots
    # of text, prefer the text and ignore the redundant full-page figure.
    if text_items and figure_items:
        filtered: list[dict[str, Any]] = []
        for figure in figure_items:
            fx0, fy0, fx1, fy1 = figure["bbox"]
            area = max(0.0, fx1 - fx0) * max(0.0, fy1 - fy0)
            content_area = max(1.0, cb_w * cb_h)
            if area / content_area > 0.92 and figure["kind"] not in {"cover", "photo"}:
                continue
            filtered.append(figure)
        figure_items = filtered

    # Blank pages should not produce phantom content.
    if not text_items and not figure_items:
        page_type = "blank"

    # A single full-page cover/figure page is treated specially at assembly.
    if (
        not text_items
        and len(figure_items) == 1
        and page_type in {"cover", "figure", "text", "mixed"}
    ):
        fx0, fy0, fx1, fy1 = figure_items[0]["bbox"]
        area = max(0.0, fx1 - fx0) * max(0.0, fy1 - fy0) / max(1.0, cb_w * cb_h)
        if area > 0.82:
            page_type = "cover" if figure_items[0]["kind"] == "cover" else "figure"

    return {
        "page": page_number,
        "page_type": page_type,
        "content_box": content_box,
        "texts": text_items,
        "figures": figure_items,
    }


def union_bbox(boxes: Iterable[list[float]]) -> list[float] | None:
    boxes = list(boxes)
    if not boxes:
        return None
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


# ---------------------------------------------------------------------------
# Rendering and figure extraction
# ---------------------------------------------------------------------------


def render_page(page: "pymupdf.Page", dpi: int) -> Image.Image:
    pixmap = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
    return Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)


def crop_box_pixels(
    bbox: list[float],
    image_size: tuple[int, int],
    padding_fraction: float = 0.0,
    *,
    top_fraction: float | None = None,
    bottom_fraction: float | None = None,
) -> tuple[int, int, int, int]:
    width, height = image_size
    x0 = bbox[0] / 1000.0 * width
    y0 = bbox[1] / 1000.0 * height
    x1 = bbox[2] / 1000.0 * width
    y1 = bbox[3] / 1000.0 * height
    if padding_fraction:
        pad_x = padding_fraction * width
        top = (padding_fraction if top_fraction is None else top_fraction) * height
        bottom = (
            padding_fraction if bottom_fraction is None else bottom_fraction
        ) * height
        x0 -= pad_x
        y0 -= top
        x1 += pad_x
        y1 += bottom
    x0 = max(0, int(math.floor(x0)))
    y0 = max(0, int(math.floor(y0)))
    x1 = min(width, int(math.ceil(x1)))
    y1 = min(height, int(math.ceil(y1)))
    if x1 <= x0:
        x1 = min(width, x0 + 1)
    if y1 <= y0:
        y1 = min(height, y0 + 1)
    return x0, y0, x1, y1


def extract_figures(
    analysis: dict[str, Any],
    page_image: Image.Image,
    page_dir: Path,
    *,
    padding_fraction: float,
    jpeg_quality: int,
) -> None:
    """Crop figures out of a high-resolution page render."""
    figure_dir = page_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for index, figure in enumerate(analysis.get("figures", []), start=1):
        # Equations and tables are tightly bounded. Add a little space at the
        # bottom (descenders and table borders) but never at the top, where it
        # would pull in the neighboring line of prose. Figures/photos get air
        # on every side.
        kind = figure.get("kind")
        if kind in {"formula", "table"}:
            box = list(figure["bbox"])
            content_box = analysis["content_box"]
            content_width = max(1.0, content_box[2] - content_box[0])
            width_fraction = (box[2] - box[0]) / content_width
            if width_fraction > 0.45:
                # The model's box for a wide equation/table often stops at the
                # middle of the line. A wide element is safe to extend to the
                # full content width; a narrow one in a two-column layout is
                # not, so those only get a small side margin.
                box[0] = min(box[0], content_box[0])
                box[2] = max(box[2], content_box[2])
            else:
                side_pad = 40.0  # 4% of the page width on each side
                box[0] = max(0.0, box[0] - side_pad)
                box[2] = min(1000.0, box[2] + side_pad)
            box[1] = max(0.0, box[1])
            box[3] = min(1000.0, box[3] + padding_fraction * 1000.0)
            crop = crop_box_pixels(box, page_image.size, padding_fraction=0.0)
        else:
            crop = crop_box_pixels(
                figure["bbox"],
                page_image.size,
                padding_fraction=padding_fraction,
            )
        image = page_image.crop(crop)
        # Very thin regions (a stray rule, for instance) are better dropped.
        if image.width < 8 or image.height < 8:
            figure["file"] = ""
            continue
        filename = f"figure_{index:02d}.jpg"
        image.save(figure_dir / filename, "JPEG", quality=jpeg_quality, optimize=True)
        figure["file"] = f"figures/{filename}"


# ---------------------------------------------------------------------------
# PDF assembly
# ---------------------------------------------------------------------------


class FontSet:
    def __init__(self) -> None:
        self.regular = self._load("regular", "helv")
        self.bold = self._load("bold", "hebo")
        self.mono = self._load("mono", "cour")

    @staticmethod
    def _load(kind: str, fallback: str) -> "pymupdf.Font":
        for candidate in FONT_CANDIDATES[kind]:
            path = Path(candidate)
            if path.is_file():
                try:
                    return pymupdf.Font(fontfile=str(path))
                except Exception:
                    continue
        return pymupdf.Font(fallback)

    def font_for(self, role: str, bold: bool) -> "pymupdf.Font":
        if role == "table" or ROLE_STYLES.get(role, {}).get("mono"):
            return self.mono
        if bold or ROLE_STYLES.get(role, {}).get("bold"):
            return self.bold
        return self.regular


def wrap_line(
    text: str,
    font: "pymupdf.Font",
    size: float,
    width: float,
    *,
    allow_wrap: bool,
) -> list[str]:
    if not text:
        return [""]
    if not allow_wrap:
        return [text]

    # Preserve leading indentation when wrapping.
    indent_match = re.match(r"^(\s+)", text)
    indent = indent_match.group(1) if indent_match else ""
    words = text.split(" ")
    lines: list[str] = []
    current = ""
    for word in words:
        trial = word if not current else f"{current} {word}"
        if font.text_length(trial, fontsize=size) <= width or not current:
            current = trial
        else:
            lines.append(current)
            current = (indent + word) if indent else word
    if current:
        lines.append(current)
    return lines


def layout_text(
    text: str,
    font: "pymupdf.Font",
    max_width: float,
    max_height: float,
    start_size: float,
    *,
    allow_wrap: bool,
    leading: float,
) -> tuple[float, list[str]]:
    """Choose the largest font size that fits the given box."""
    size = max(5.0, start_size)
    min_size = 4.8
    while size >= min_size:
        lines: list[str] = []
        for paragraph in text.split("\n"):
            lines.extend(
                wrap_line(
                    paragraph,
                    font,
                    size,
                    max_width,
                    allow_wrap=allow_wrap,
                )
            )
        widest = max((font.text_length(line, fontsize=size) for line in lines), default=0.0)
        height = len(lines) * size * leading
        if widest <= max_width + 0.2 and height <= max_height + 0.2:
            return size, lines
        size -= 0.25

    # Last resort: shrink hard and clip with the caller's height budget.
    size = min_size
    lines = []
    for paragraph in text.split("\n"):
        lines.extend(
            wrap_line(paragraph, font, size, max_width, allow_wrap=allow_wrap)
        )
    max_lines = max(1, int(max_height / (size * leading)))
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        if lines:
            lines[-1] = lines[-1].rstrip() + "…"
    return size, lines


@dataclass
class PageBuilder:
    page: "pymupdf.Page"
    content_rect: "pymupdf.Rect"
    fonts: FontSet
    writer: "pymupdf.TextWriter" = field(init=False)
    y: float = field(init=False)

    def __post_init__(self) -> None:
        self.writer = pymupdf.TextWriter(self.page.rect)
        self.writer.color = (0.08, 0.08, 0.08)
        self.y = self.content_rect.y0

    @property
    def bottom(self) -> float:
        return self.content_rect.y1

    @property
    def width(self) -> float:
        return self.content_rect.width

    def remaining(self) -> float:
        return self.bottom - self.y

    def space(self, amount: float) -> None:
        self.y += max(0.0, amount)

    def draw_paragraph(
        self,
        text: str,
        role: str,
        *,
        bold: bool = False,
        indent: float = 0.0,
    ) -> None:
        style = ROLE_STYLES.get(role, ROLE_STYLES["body"])
        font = self.fonts.font_for(role, bold)
        start_size = float(style["size"])
        allow_wrap = role not in {"formula", "table"}
        leading = float(style["leading"])
        before = float(style["before"])
        after = float(style["after"])

        if self.remaining() < start_size * 2:
            return

        available_width = max(20.0, self.width - indent)
        available_height = max(start_size, self.remaining() - before)
        size, lines = layout_text(
            text,
            font,
            available_width,
            available_height,
            start_size,
            allow_wrap=allow_wrap,
            leading=leading,
        )

        self.space(before)
        line_height = size * leading
        for line in lines:
            if self.y + line_height > self.bottom + 0.5:
                break
            self.writer.append(
                (self.content_rect.x0 + indent, self.y + size),
                line,
                font=font,
                fontsize=size,
            )
            self.y += line_height
        self.space(after)

    def draw_figure(
        self,
        image_path: Path,
        *,
        full_page: bool = False,
        max_width: float | None = None,
        max_height: float | None = None,
    ) -> None:
        if not image_path.is_file():
            return
        with Image.open(image_path) as image:
            image_width, image_height = image.size
        if image_width <= 0 or image_height <= 0:
            return

        if max_width is None:
            max_width = self.width
        if full_page:
            max_height = self.content_rect.height
        elif max_height is None:
            max_height = min(self.content_rect.height * 0.68, self.remaining() - 10)
            if max_height < 40:
                max_height = min(self.content_rect.height * 0.68, 300)

        scale = min(max_width / image_width, max_height / image_height)
        draw_width = image_width * scale
        draw_height = image_height * scale
        x0 = self.content_rect.x0 + (self.width - draw_width) / 2.0
        y0 = self.y
        if not full_page and y0 + draw_height > self.bottom:
            # Let the caller start a new page by clamping; the caller checks
            # fit before calling, but this keeps direct calls safe.
            y0 = max(self.content_rect.y0, self.bottom - draw_height)
        rect = pymupdf.Rect(x0, y0, x0 + draw_width, y0 + draw_height)
        self.page.insert_image(rect, filename=str(image_path))
        self.y = rect.y1 + 6.0

    def finish(self) -> None:
        self.writer.write_text(self.page)


def source_page_size(doc: "pymupdf.Document") -> tuple[float, float]:
    rect = doc[0].rect
    width, height = float(rect.width), float(rect.height)
    # Keep unusual PDF sizes but normalize degenerate values.
    if width < 100 or height < 100:
        return 612.0, 792.0
    return width, height


def item_y(item: dict[str, Any], content_box: list[float]) -> float:
    box = item.get("bbox") or [0, 0, 0, 0]
    cy = (box[1] + box[3]) / 2.0
    height = max(1.0, content_box[3] - content_box[1])
    return (cy - content_box[1]) / height


def merge_reading_order(
    texts: list[dict[str, Any]],
    figures: list[dict[str, Any]],
    content_box: list[float],
) -> list[dict[str, Any]]:
    """Interleave figures into the model's text reading order by vertical position."""
    figure_queue = sorted(figures, key=lambda f: item_y(f, content_box))
    merged: list[dict[str, Any]] = []
    index = 0
    for text in texts:
        text_y = item_y(text, content_box)
        while index < len(figure_queue) and item_y(figure_queue[index], content_box) <= text_y:
            merged.append(figure_queue[index])
            index += 1
        merged.append(text)
    merged.extend(figure_queue[index:])
    return merged


def indent_for(
    item: dict[str, Any],
    content_box: list[float],
    role: str,
    content_width: float,
) -> float:
    if role in {"heading", "subheading", "body"}:
        return 0.0
    x0 = (item["bbox"][0] - content_box[0]) / max(1.0, content_box[2] - content_box[0])
    indent = min(max(0.0, x0), 0.22) * content_width
    if role == "list":
        indent += 6.0
    return indent


def build_pdf(
    input_pdf: Path,
    output_pdf: Path,
    analyses: list[dict[str, Any]],
    work_dir: Path,
    *,
    margin_fraction: float,
) -> None:
    src = pymupdf.open(input_pdf)
    page_width, page_height = source_page_size(src)
    out = pymupdf.open()
    fonts = FontSet()

    margin_x = page_width * margin_fraction
    margin_y = page_height * margin_fraction
    content_rect = pymupdf.Rect(
        margin_x, margin_y, page_width - margin_x, page_height - margin_y
    )

    total = len(analyses)
    for analysis_index, analysis in enumerate(analyses, start=1):
        page_number = analysis["page"]
        page_type = analysis.get("page_type", "text")
        texts = analysis.get("texts", [])
        figures = analysis.get("figures", [])
        page_dir = work_dir / f"page_{page_number:04d}"

        if not texts and not figures:
            out.new_page(width=page_width, height=page_height)
            print(f"\rAssembling page {analysis_index}/{total} (blank)…", end="", flush=True)
            continue

        # Full-page cover/photo: use the cropped content image without margins.
        if page_type in {"cover", "figure"} and not texts and len(figures) == 1:
            figure = figures[0]
            rel = figure.get("file") or ""
            image_path = page_dir / rel if rel else None
            if image_path is not None and image_path.is_file():
                page = out.new_page(width=page_width, height=page_height)
                with Image.open(image_path) as image:
                    image_width, image_height = image.size
                scale = min(page_width / image_width, page_height / image_height)
                draw_width = image_width * scale
                draw_height = image_height * scale
                rect = pymupdf.Rect(
                    (page_width - draw_width) / 2.0,
                    (page_height - draw_height) / 2.0,
                    (page_width + draw_width) / 2.0,
                    (page_height + draw_height) / 2.0,
                )
                page.insert_image(rect, filename=str(image_path))
                print(
                    f"\rAssembling page {analysis_index}/{total} (image)…",
                    end="",
                    flush=True,
                )
                continue

        items = merge_reading_order(texts, figures, analysis["content_box"])
        builder: PageBuilder | None = None
        first_on_page = True

        for item in items:
            if item["type"] == "figure":
                image_path = page_dir / item.get("file", "") if item.get("file") else None
                if image_path is None or not image_path.is_file():
                    continue

                if builder is None:
                    page = out.new_page(width=page_width, height=page_height)
                    builder = PageBuilder(page, content_rect, fonts)

                # A figure that does not fit gets its own continuation page
                # (unless it is the first item, in which case we shrink it).
                with Image.open(image_path) as image:
                    image_width, image_height = image.size

                # Keep a cropped figure close to the size it had on the page.
                # Equations in particular often have a narrow bbox; drawing
                # every crop edge-to-edge would blow them up and cause pages
                # of giant symbols.
                content_box = analysis["content_box"]
                box_width_fraction = (item["bbox"][2] - item["bbox"][0]) / max(
                    1.0, content_box[2] - content_box[0]
                )
                target_width = content_rect.width * min(
                    1.0, max(0.16, box_width_fraction * 1.25)
                )
                max_height = min(
                    content_rect.height * 0.68, builder.remaining() - 8
                )
                if max_height < 30:
                    max_height = 30
                projected_height = image_height * min(
                    target_width / image_width, max_height / image_height
                )
                if not first_on_page and projected_height > builder.remaining() - 8:
                    builder.finish()
                    page = out.new_page(width=page_width, height=page_height)
                    builder = PageBuilder(page, content_rect, fonts)
                    first_on_page = True
                    max_height = min(
                        content_rect.height * 0.75, builder.remaining() - 8
                    )
                    if max_height < 30:
                        max_height = 30

                builder.draw_figure(
                    image_path,
                    max_width=target_width,
                    max_height=max_height,
                )
                first_on_page = False
                continue

            # Text item.
            text = item["text"]
            role = item.get("role", "body")
            style = ROLE_STYLES.get(role, ROLE_STYLES["body"])
            indent = indent_for(item, analysis["content_box"], role, content_rect.width)

            if builder is None:
                page = out.new_page(width=page_width, height=page_height)
                builder = PageBuilder(page, content_rect, fonts)

            # Start a continuation page before a paragraph if only a sliver is
            # left, unless this is the only thing on the page.
            min_needed = float(style["size"]) * 2.2
            if not first_on_page and builder.remaining() < min_needed:
                builder.finish()
                page = out.new_page(width=page_width, height=page_height)
                builder = PageBuilder(page, content_rect, fonts)
                first_on_page = True

            builder.draw_paragraph(
                text,
                role,
                bold=bool(item.get("bold")),
                indent=indent,
            )
            first_on_page = False

        if builder is not None:
            builder.finish()
        else:
            out.new_page(width=page_width, height=page_height)

        print(
            f"\rAssembling page {analysis_index}/{total}…",
            end="",
            flush=True,
        )

    if out.page_count == 0:
        out.new_page(width=page_width, height=page_height)
    out.set_metadata(
        {
            "title": input_pdf.stem,
            "subject": "Text and figures extracted from an image-only PDF",
            "producer": "graph_only_pdf_to_words_and_figures.py",
        }
    )
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    out.save(output_pdf, garbage=4, deflate=True)
    out.close()
    src.close()


# ---------------------------------------------------------------------------
# Analysis orchestration
# ---------------------------------------------------------------------------


def analyze_page(
    pdf_path: Path,
    page_number: int,
    work_dir: Path,
    *,
    model: str,
    ollama_url: str,
    analysis_dpi: int,
    crop_dpi: int,
    figure_padding: float,
    jpeg_quality: int,
    force: bool,
    debug: bool,
    pipeline: str,
    ocr: SwiftOCRLayout | None,
) -> dict[str, Any]:
    page_dir = work_dir / f"page_{page_number:04d}"
    analysis_path = page_dir / "analysis.json"
    if analysis_path.is_file() and not force:
        try:
            cached = json.loads(analysis_path.read_text(encoding="utf-8"))
            # Make sure cached figure files still exist.
            figures = cached.get("figures", [])
            if all(
                not f.get("file") or (page_dir / f["file"]).is_file()
                for f in figures
            ):
                return cached
        except (json.JSONDecodeError, OSError):
            pass

    page_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf_path)
    try:
        page = doc[page_number - 1]

        # A modest render is enough for the vision model; figures are cropped
        # from a higher-resolution render.
        vision_image = render_page(page, analysis_dpi)
        vision_buffer = page_dir / "vision.jpg"
        vision_image.save(vision_buffer, "JPEG", quality=88, optimize=True)
        image_bytes = vision_buffer.read_bytes()

        client = OllamaVisionClient(model=model, url=ollama_url)
        debug_dir = (page_dir / "debug") if debug else None
        if pipeline == "hybrid" and ocr is not None and ocr.available:
            figure_raw = client.analyze_figures(
                image_bytes,
                page_number=page_number,
                debug_dir=debug_dir,
            )
            ocr_rows = ocr.recognize(vision_buffer)
            raw = ocr_lines_to_analysis(ocr_rows, figure_raw, page_number)
        else:
            raw = client.analyze_page(
                image_bytes,
                page_number=page_number,
                debug_dir=debug_dir,
            )
        analysis = clean_analysis(raw, page_number)

        crop_image = (
            vision_image
            if crop_dpi <= analysis_dpi
            else render_page(page, crop_dpi)
        )
        extract_figures(
            analysis,
            crop_image,
            page_dir,
            padding_fraction=figure_padding,
            jpeg_quality=jpeg_quality,
        )

        analysis_path.write_text(
            json.dumps(analysis, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return analysis
    finally:
        doc.close()


def load_analyses(
    work_dir: Path,
    pages: list[int],
) -> list[dict[str, Any]]:
    analyses: list[dict[str, Any]] = []
    for page_number in pages:
        path = work_dir / f"page_{page_number:04d}" / "analysis.json"
        if not path.is_file():
            raise ConversionError(
                f"missing analysis for page {page_number}: {path}\n"
                "Run without --assemble-only first."
            )
        analyses.append(json.loads(path.read_text(encoding="utf-8")))
    return analyses


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Convert an image-only PDF into a PDF containing real, searchable "
            "text and cropped figures/tables."
        )
    )
    parser.add_argument("pdf", type=Path, help="source image-only PDF")
    parser.add_argument(
        "--output",
        type=Path,
        help="output PDF (default: <source>.texts_and_images.pdf)",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        help="cache directory for per-page analyses and figures",
    )
    parser.add_argument(
        "--pages",
        help="one-based pages to process, e.g. 1-5,9,20- (default: all)",
    )
    parser.add_argument(
        "--pipeline",
        choices=["hybrid", "vision"],
        default="hybrid",
        help=(
            "hybrid = fast Apple Vision OCR for words + the local vision model "
            "for figures (default); vision = the vision model extracts both"
        ),
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Ollama vision model (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help=f"Ollama base URL (default: {DEFAULT_OLLAMA_URL})",
    )
    parser.add_argument(
        "--analysis-dpi",
        type=int,
        default=150,
        help="resolution sent to the vision model (default: 150)",
    )
    parser.add_argument(
        "--crop-dpi",
        type=int,
        default=300,
        help="resolution used to crop figures (default: 300)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="concurrent vision requests; try 2-4 if the server has headroom (default: 1)",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.065,
        help="output page margin as a fraction of page size (default: 0.065)",
    )
    parser.add_argument(
        "--figure-padding",
        type=float,
        default=0.004,
        help="padding around cropped figures as a fraction of page size (default: 0.004)",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=88,
        help="JPEG quality for cropped figures (default: 88)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-analyze pages even when a cached analysis exists",
    )
    parser.add_argument(
        "--assemble-only",
        action="store_true",
        help="do not call the model; rebuild the PDF from cached analyses",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="analyze pages and cache figures, but do not build the PDF",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="save raw model responses under each page's debug/ directory",
    )
    args = parser.parse_args(argv)

    pdf_path: Path = args.pdf.expanduser().resolve()
    if not pdf_path.is_file():
        print(f"Error: PDF not found: {pdf_path}", file=sys.stderr)
        return 2

    output_path = (args.output or default_output_path(pdf_path)).expanduser().resolve()
    work_dir = (args.work_dir or default_work_dir(pdf_path)).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    pipeline = args.pipeline
    ocr: SwiftOCRLayout | None = None
    if pipeline == "hybrid":
        ocr = SwiftOCRLayout(work_dir)
        if not ocr.available:
            print(
                "Warning: Apple Vision OCR is unavailable "
                f"({ocr.error}); falling back to the vision-model pipeline.",
                file=sys.stderr,
            )
            pipeline = "vision"
    if pipeline == "hybrid":
        print("Text engine: Apple Vision OCR; figures: " + args.model)
    else:
        print("Text and figures: " + args.model)

    src = pymupdf.open(pdf_path)
    page_count = src.page_count
    src.close()
    if page_count == 0:
        print("Error: the PDF has no pages", file=sys.stderr)
        return 2

    pages = parse_page_spec(args.pages, page_count)
    if not pages:
        print("Error: no pages selected", file=sys.stderr)
        return 2

    if not args.assemble_only:
        print(
            f"Analyzing {len(pages)} page(s) with {args.model} "
            f"({args.jobs} job(s))…"
        )
        started = time.time()
        total = len(pages)
        completed = 0
        failures: list[tuple[int, str]] = []

        def work(page_number: int) -> dict[str, Any]:
            return analyze_page(
                pdf_path,
                page_number,
                work_dir,
                model=args.model,
                ollama_url=args.ollama_url,
                analysis_dpi=max(72, args.analysis_dpi),
                crop_dpi=max(args.analysis_dpi, args.crop_dpi),
                figure_padding=max(0.0, args.figure_padding),
                jpeg_quality=max(40, min(100, args.jpeg_quality)),
                force=args.force,
                debug=args.debug,
                pipeline=pipeline,
                ocr=ocr,
            )

        if args.jobs <= 1:
            for page_number in pages:
                try:
                    analysis = work(page_number)
                    completed += 1
                    print(
                        f"\rAnalyzed page {completed}/{total} "
                        f"(source page {page_number}, "
                        f"{len(analysis.get('texts', []))} text blocks, "
                        f"{len(analysis.get('figures', []))} figures)…",
                        end="",
                        flush=True,
                    )
                except Exception as exc:  # keep going so one bad page is not fatal
                    failures.append((page_number, str(exc)))
                    print(
                        f"\nPage {page_number} failed: {exc}", file=sys.stderr
                    )
        else:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=args.jobs
            ) as executor:
                future_to_page = {
                    executor.submit(work, page_number): page_number
                    for page_number in pages
                }
                for future in concurrent.futures.as_completed(future_to_page):
                    page_number = future_to_page[future]
                    try:
                        analysis = future.result()
                        completed += 1
                        print(
                            f"\rAnalyzed {completed}/{total} pages "
                            f"(last source page {page_number}, "
                            f"{len(analysis.get('texts', []))} text blocks, "
                            f"{len(analysis.get('figures', []))} figures)…",
                            end="",
                            flush=True,
                        )
                    except Exception as exc:
                        failures.append((page_number, str(exc)))
                        print(
                            f"\nPage {page_number} failed: {exc}", file=sys.stderr
                        )
        print()
        elapsed = time.time() - started
        print(f"Analysis finished in {elapsed:.1f}s; {len(failures)} failure(s).")
        if failures:
            print(
                "Re-run the same command to retry failed pages.",
                file=sys.stderr,
            )
        if args.analyze_only:
            print(f"Cache: {work_dir}")
            return 1 if failures else 0

    try:
        analyses = load_analyses(work_dir, pages)
    except ConversionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(f"Building PDF with {len(analyses)} page(s)…")
    build_pdf(
        pdf_path,
        output_path,
        analyses,
        work_dir,
        margin_fraction=max(0.02, min(0.2, args.margin)),
    )
    print()
    print(f"Output: {output_path}")
    print(f"Cache:  {work_dir}")
    if not args.assemble_only:
        print("Tip: use --assemble-only to rebuild without calling the model again.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

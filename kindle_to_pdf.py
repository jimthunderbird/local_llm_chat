#!/usr/bin/env python3
"""Snapshot every page of a Kindle Cloud Reader book and merge them into a PDF.

Usage:
    ./kindle_to_pdf.prompt <kindle_book_id>
    ./kindle_to_pdf.prompt --merge-only <kindle_book_id>
    ./kindle_to_pdf.prompt --headed <kindle_book_id>

The CLI drives the same headless Chrome reader used by the /kindle command.
Every visible page is captured to::

    kindle_to_pdf/book/<ASIN>/snapshot/page_N.jpg

and all snapshots are merged into::

    kindle_to_pdf/book/<ASIN>/pdf/<ASIN>.pdf

The walk always starts at the book's first page.  The driver opens the
first table-of-contents entry, hovers the page, and then keeps clicking the
reader's left chevron until that chevron disappears, so the first snapshot is
page 1 even when the book has an unlisted cover.  It then hovers and clicks
the right chevron for each following page; when the right chevron is gone the
book is finished.  A missing chevron is the primary first/last-page signal,
with the reader's live "Location N of M · P%" footer (returned as DOM text by
the Chrome driver) and OCR of the screenshot as fallbacks.  Each snapshot
waits for a real page advance and for rendering to settle, so captures never
duplicate or skip a page, and the pointer is moved away from the page before
the screenshot so hover-only arrows never appear in the PDF.

Progress is printed as a percentage while the book is being captured.  The
Amazon sign-in cookies live in the shared Kindle Chrome profile
(``.chat/kindle/screens/chrome-profile``).  If Amazon asks for a sign-in, run
once with ``--headed`` and complete the sign-in in the visible Chrome window.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROMPT_DIR = ROOT / "prompts"
BOOK_ROOT = ROOT / "kindle_to_pdf" / "book"
KINDLE_READER = ROOT / "app" / "server_parts" / "kindle_reader.js"
OCR_SCRIPT = ROOT / "app" / "server_parts" / "ocr_image.swift"
SHARED_SCREENSHOT_DIR = ROOT / ".chat" / "kindle" / "screens"
KINDLE_STATE_DIR = ROOT / ".chat" / "kindle"
ASIN_RE = re.compile(r"^[A-Za-z0-9]{10}$")
LOCATION_RE = re.compile(
    r"Location\s+([\d,]+)\s+of\s+([\d,]+)(?:\D{0,8}(\d{1,3})\s*%)?",
    re.IGNORECASE,
)
END_OF_BOOK_RE = re.compile(
    r"end\s+of\s+(?:the\s+)?book"
    r"|you(?:'|’)?ve\s+(?:reached|finished)\s+(?:the\s+)?(?:end|book)"
    r"|you\s+have\s+(?:reached|finished)\s+(?:the\s+)?(?:end|book)"
    r"|no\s+more\s+pages"
    r"|back\s+to\s+(?:the\s+)?(?:beginning|start)",
    re.IGNORECASE,
)
NODE_TIMEOUT = 300
OCR_TIMEOUT = 180
MAX_PAGES_DEFAULT = 5000
SNAPSHOT_DIRNAME = "snapshot"
LEGACY_SNAPSHOT_DIRNAME = "snapshots"
PAGE_WIDTH = 612.0
PAGE_HEIGHT = 792.0


class KindleToPdfError(RuntimeError):
    pass


def normalize_asin(value: str) -> str:
    text = str(value or "").strip()
    match = re.search(r"(?:[?&]asin=|/dp/|/gp/product/)([A-Za-z0-9]{10})", text)
    if match:
        text = match.group(1)
    asin = text.strip().upper()
    if not ASIN_RE.fullmatch(asin):
        raise KindleToPdfError(
            "Expected a 10-character Amazon book id (ASIN), for example "
            "B08N5WRWNW, or a read.amazon.com URL containing ?asin=..."
        )
    return asin


def parse_node_result(stdout: str) -> dict:
    for line in reversed(str(stdout or "").splitlines()):
        if not line.startswith("RESULT "):
            continue
        try:
            payload = json.loads(line[len("RESULT "):])
        except json.JSONDecodeError:
            continue
        return payload if isinstance(payload, dict) else {}
    return {}


def run_kindle_reader(
    action: str,
    asin: str,
    direction: str = "current",
    steps: int = 0,
    headed: bool = False,
) -> dict:
    node = shutil.which("node")
    if not node:
        raise KindleToPdfError("Node.js is not installed")
    if not KINDLE_READER.is_file():
        raise KindleToPdfError(f"The Kindle Chrome driver is missing: {KINDLE_READER}")

    SHARED_SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    screenshot = SHARED_SCREENSHOT_DIR / f"pdf-{asin}-{uuid.uuid4().hex}.png"
    command = [
        node,
        str(KINDLE_READER),
        action,
        asin,
        direction,
        str(screenshot),
        str(int(steps)),
    ]
    env = os.environ.copy()
    env["KINDLE_HEADLESS"] = "0" if headed else "1"
    try:
        process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=NODE_TIMEOUT,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        screenshot.unlink(missing_ok=True)
        raise KindleToPdfError("The Kindle Chrome driver timed out") from exc
    except OSError as exc:
        screenshot.unlink(missing_ok=True)
        raise KindleToPdfError(f"Could not start the Kindle Chrome driver: {exc}") from exc

    result = parse_node_result(process.stdout)
    if not result:
        screenshot.unlink(missing_ok=True)
        detail = (process.stderr or process.stdout or "").strip()
        raise KindleToPdfError(
            "The Kindle Chrome driver returned no result"
            + (f": {detail[-500:]}" if detail else "")
        )
    if not result.get("ok"):
        screenshot.unlink(missing_ok=True)
        raise KindleToPdfError(str(result.get("error") or "The Kindle reader failed"))
    if screenshot.is_file():
        result["screenshot"] = str(screenshot)
    return result


def close_reader() -> None:
    """Close the shared reader Chrome so a headless launch can reuse its profile."""
    node = shutil.which("node")
    if not node or not KINDLE_READER.is_file():
        return
    try:
        subprocess.run(
            [node, str(KINDLE_READER), "close", "", "current", "", "0"],
            capture_output=True,
            text=True,
            timeout=30,
            env={**os.environ, "KINDLE_HEADLESS": "1"},
        )
    except (subprocess.SubprocessError, OSError):
        pass


def ocr_text(path: Path) -> str:
    swift = shutil.which("swift")
    if not swift or not OCR_SCRIPT.is_file():
        return ""
    try:
        process = subprocess.run(
            [swift, str(OCR_SCRIPT), str(path)],
            capture_output=True,
            text=True,
            timeout=OCR_TIMEOUT,
        )
    except (subprocess.TimeoutExpired, OSError):
        return ""
    if process.returncode != 0:
        return ""
    return process.stdout.strip()


def parse_location(text: str) -> dict:
    match = LOCATION_RE.search(str(text or ""))
    if not match:
        return {"location": None, "total": None, "percent": None, "at_end": False}
    try:
        location = int(match.group(1).replace(",", ""))
        total = int(match.group(2).replace(",", ""))
    except (TypeError, ValueError):
        return {"location": None, "total": None, "percent": None, "at_end": False}
    displayed = None
    if match.group(3) is not None:
        try:
            displayed = int(match.group(3))
        except ValueError:
            displayed = None
    percent = None
    if total > 0:
        percent = round(min(100.0, max(0.0, location * 100.0 / total)), 2)
    if displayed is not None:
        percent = float(displayed)
    at_end = bool(
        (displayed is not None and displayed >= 100)
        or (percent is not None and percent >= 99.5)
        or (total > 0 and location >= total)
        or END_OF_BOOK_RE.search(str(text or "")[-600:])
    )
    return {
        "location": location,
        "total": total,
        "percent": percent,
        "at_end": at_end,
        "source": "ocr",
    }


def _as_int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def reader_location(result: dict) -> dict | None:
    """Read the Kindle footer the Chrome driver scraped from the live DOM.

    This is the primary last-page signal: the reader's footer always carries
    "Location N of M · P%", so no OCR is needed to know how far along we are.
    """
    location = _as_int(result.get("location"))
    total = _as_int(result.get("total"))
    displayed = _as_int(result.get("displayed_percent"))
    end_screen = bool(result.get("end_of_book"))
    if location is None and total is None and displayed is None and not end_screen:
        return None
    percent = None
    if location is not None and total is not None and total > 0:
        percent = round(min(100.0, max(0.0, location * 100.0 / total)), 2)
    if displayed is not None:
        percent = float(displayed)
    at_end = bool(
        end_screen
        or (displayed is not None and displayed >= 100)
        or (percent is not None and percent >= 99.5)
        or (
            location is not None
            and total is not None
            and total > 0
            and location >= total
        )
    )
    return {
        "location": location,
        "total": total,
        "percent": percent,
        "at_end": at_end,
        "end_screen": end_screen,
        "source": "reader",
    }


def page_location(result: dict, png: Path) -> tuple[dict, str]:
    """Prefer the DOM footer; fall back to OCR only when it is unavailable."""
    location = reader_location(result)
    if location is not None:
        return location, ""
    text = ocr_text(png)
    return parse_location(text), text


def state_percent(asin: str) -> float | None:
    """Fallback progress from the Kindle state written by the chat server."""
    path = KINDLE_STATE_DIR / asin / "state.json"
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    try:
        return max(0.0, min(100.0, float(state.get("percent"))))
    except (TypeError, ValueError):
        return None


def png_to_jpg(png: Path, jpg: Path) -> None:
    jpg.parent.mkdir(parents=True, exist_ok=True)
    sips = shutil.which("sips")
    if sips:
        process = subprocess.run(
            [
                sips,
                "-s",
                "format",
                "jpeg",
                "-s",
                "formatOptions",
                "85",
                str(png),
                "--out",
                str(jpg),
            ],
            capture_output=True,
            text=True,
        )
        if process.returncode == 0 and jpg.is_file() and jpg.stat().st_size:
            return
    # Fallback: keep the PNG bytes with a .jpg suffix if sips is unavailable.
    jpg.write_bytes(png.read_bytes())


def jpeg_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    if not data.startswith(b"\xff\xd8"):
        raise KindleToPdfError(f"Not a JPEG image: {path}")
    index = 2
    sof_markers = set(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
    while index + 9 < len(data):
        if data[index] != 0xFF:
            index += 1
            continue
        marker = data[index + 1]
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            index += 2
            continue
        length = int.from_bytes(data[index + 2:index + 4], "big")
        if marker in sof_markers:
            height = int.from_bytes(data[index + 5:index + 7], "big")
            width = int.from_bytes(data[index + 7:index + 9], "big")
            if width and height:
                return width, height
        index += 2 + length
    raise KindleToPdfError(f"Could not read JPEG dimensions: {path}")


def write_pdf(images: list[Path], output: Path) -> None:
    """Merge JPEG snapshots into a multi-page PDF with no external PDF library."""
    if not images:
        raise KindleToPdfError("There are no snapshots to merge")
    output.parent.mkdir(parents=True, exist_ok=True)

    count = len(images)
    objects: dict[int, bytes] = {}
    page_ids: list[int] = []
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"

    next_id = 3
    for image_path in images:
        width, height = jpeg_size(image_path)
        image_id = next_id
        content_id = next_id + 1
        page_id = next_id + 2
        next_id += 3
        page_ids.append(page_id)

        jpeg = image_path.read_bytes()
        objects[image_id] = (
            f"<< /Type /XObject /Subtype /Image /Width {width} /Height {height} "
            f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode "
            f"/Length {len(jpeg)} >>\nstream\n"
        ).encode("ascii") + jpeg + b"\nendstream"

        scale = min(PAGE_WIDTH / width, PAGE_HEIGHT / height)
        draw_width = width * scale
        draw_height = height * scale
        tx = (PAGE_WIDTH - draw_width) / 2.0
        ty = (PAGE_HEIGHT - draw_height) / 2.0
        content = (
            "q\n"
            f"{draw_width:.4f} 0 0 {draw_height:.4f} {tx:.4f} {ty:.4f} cm\n"
            "/Im0 Do\n"
            "Q\n"
        ).encode("ascii")
        objects[content_id] = (
            f"<< /Length {len(content)} >>\nstream\n".encode("ascii")
            + content
            + b"endstream"
        )
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_WIDTH:g} {PAGE_HEIGHT:g}] "
            f"/Resources << /XObject << /Im0 {image_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")

    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects[2] = f"<< /Type /Pages /Kids [{kids}] /Count {count} >>".encode("ascii")

    buffer = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    for object_id in range(1, next_id):
        offsets[object_id] = len(buffer)
        buffer += f"{object_id} 0 obj\n".encode("ascii")
        buffer += objects[object_id]
        buffer += b"\nendobj\n"

    xref_offset = len(buffer)
    buffer += f"xref\n0 {next_id}\n".encode("ascii")
    buffer += b"0000000000 65535 f \n"
    for object_id in range(1, next_id):
        buffer += f"{offsets[object_id]:010d} 00000 n \n".encode("ascii")
    buffer += (
        f"trailer\n<< /Size {next_id} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("ascii")
    output.write_bytes(buffer)


def report(percent: float, page: int) -> None:
    value = max(0.0, min(100.0, float(percent)))
    line = f"Progress: {value:6.2f}%  (page {page})"
    print("\r" + line, end="", flush=True)


def snapshot_dir(asin: str) -> Path:
    return BOOK_ROOT / asin / SNAPSHOT_DIRNAME


def existing_snapshot_dir(asin: str) -> Path:
    """Prefer the current snapshot directory, but keep old captures readable."""
    preferred = snapshot_dir(asin)
    if any(preferred.glob("page_*.jpg")):
        return preferred
    legacy = BOOK_ROOT / asin / LEGACY_SNAPSHOT_DIRNAME
    if any(legacy.glob("page_*.jpg")):
        return legacy
    return preferred


def snapshot_images(snapshots: Path) -> list[Path]:
    return sorted(
        snapshots.glob("page_*.jpg"),
        key=lambda path: int(re.search(r"(\d+)", path.stem).group(1)),
    )


def capture_book(
    asin: str, max_pages: int, headed: bool
) -> tuple[Path, Path]:
    book_dir = BOOK_ROOT / asin
    snapshots = snapshot_dir(asin)
    pdf_path = book_dir / "pdf" / f"{asin}.pdf"
    snapshots.mkdir(parents=True, exist_ok=True)
    for old in snapshots.glob("page_*.jpg"):
        old.unlink(missing_ok=True)

    close_reader()
    print(f"Opening Kindle book {asin} in {'headful' if headed else 'headless'} Chrome...")
    navigation: dict = {}
    for attempt in range(2):
        navigation = run_kindle_reader("restart", asin, headed=headed)
        status = str(navigation.get("status") or "")
        if status == "login_required":
            raise KindleToPdfError(
                "Amazon requires a sign-in. Run this command once with --headed "
                "and complete the sign-in in the Chrome window, then rerun it."
            )
        if status not in {"ready", "loading"}:
            raise KindleToPdfError(
                f"Unexpected Kindle reader status: {status or 'unknown'}"
            )
        start = reader_location(navigation)
        start_location = start["location"] if start else None
        # The driver hovers and clicks the left chevron until it disappears.
        # Trust that boundary signal even if the footer's location is unusual;
        # accept location 1 (or an unknown footer) as a fallback. Retry once if
        # Kindle reported that it was still further in the book.
        if (
            navigation.get("at_start") is True
            or start_location is None
            or start_location <= 1
        ):
            break
        if attempt == 0:
            print(
                "Kindle did not settle on page 1; restarting the reader...",
                flush=True,
            )
    else:
        raise KindleToPdfError(
            "Could not return the Kindle reader to page 1 of the book. "
            "Open the book in Chrome, then rerun."
        )

    start = reader_location(navigation)
    if start and start["location"] is not None:
        print(
            f"Starting at page 1 (location {start['location']}"
            + (f" of {start['total']}" if start["total"] else "")
            + ")",
            flush=True,
        )

    page = 0
    previous_hash = ""
    previous_location = None
    percent = 0.0
    stalled_turns = 0
    last_known_percent = state_percent(asin) or 0.0
    report(0.0, 0)

    while page < max_pages:
        action = "capture"
        direction = "current" if page == 0 else "next"
        result = run_kindle_reader(action, asin, direction, headed=headed)
        if result.get("status") == "login_required":
            raise KindleToPdfError(
                "Amazon asked for a sign-in during capture. Rerun with --headed."
            )
        screenshot_value = str(result.get("screenshot") or "")
        png = Path(screenshot_value) if screenshot_value else None
        if png is None or not png.is_file():
            raise KindleToPdfError("The Kindle screenshot was not created")

        try:
            digest = hashlib.sha256(png.read_bytes()).hexdigest()
            location, text = page_location(result, png)

            if page > 0 and result.get("turned") is False:
                # The driver could not find or click a right chevron: this is
                # the book's final page, and the previous snapshot was the
                # last real page.
                print(
                    "\rStopped: the right page arrow is gone; last page "
                    f"after page {page}." + " " * 20,
                    flush=True,
                )
                break

            if page > 0:
                # A page turn that does not advance means the reader is on
                # its last page (or showing its end-of-book screen). Do not
                # save that repeated/terminal screen as another page.
                if location["location"] is not None and previous_location is not None:
                    advanced = location["location"] > previous_location
                    wrapped = location["location"] < previous_location
                else:
                    advanced = digest != previous_hash
                    wrapped = False
                if wrapped:
                    # Some readers wrap to the beginning when the final page is
                    # turned. The last real page was already captured.
                    print(
                        "\rStopped: the reader wrapped past page "
                        f"{page}; final page already captured." + " " * 20,
                        flush=True,
                    )
                    break
                if not advanced:
                    if location["at_end"] or location.get("end_screen"):
                        print(
                            "\rStopped: the reader reached the last page "
                            f"after page {page}." + " " * 20,
                            flush=True,
                        )
                        break
                    # A dropped key event can look like the end of the book.
                    # Retry the turn a couple of times before concluding that
                    # the final page has been captured.
                    stalled_turns += 1
                    if stalled_turns <= 2:
                        print(
                            "\rPage turn did not advance; retrying..." + " " * 20,
                            flush=True,
                        )
                        continue
                    print(
                        "\rStopped: the reader did not advance past page "
                        f"{page}; last page detected." + " " * 20,
                        flush=True,
                    )
                    break
                stalled_turns = 0
                if location.get("end_screen") and location["location"] is None:
                    print(
                        "\rStopped: the reader reached its end-of-book "
                        "screen." + " " * 20,
                        flush=True,
                    )
                    break

            page += 1
            jpg = snapshots / f"page_{page}.jpg"
            png_to_jpg(png, jpg)

            if location["percent"] is not None:
                last_known_percent = float(location["percent"])
                percent = last_known_percent
            elif location["at_end"]:
                percent = 100.0
            elif page > 1:
                percent = max(percent, min(99.0, percent + 1.0))
            report(percent, page)

            if location["location"] is not None:
                previous_location = location["location"]
            previous_hash = digest
            if location["at_end"]:
                print(
                    "\rStopped: Kindle reported the last page." + " " * 20,
                    flush=True,
                )
                break
            if (
                result.get("used_arrow")
                and result.get("has_next") is False
            ):
                # The right chevron disappeared after this page was saved, so
                # this snapshot is the book's true final page.
                print(
                    "\rStopped: the last page was captured." + " " * 20,
                    flush=True,
                )
                break
        finally:
            png.unlink(missing_ok=True)

    if page == 0:
        raise KindleToPdfError("No Kindle pages were captured")

    images = snapshot_images(snapshots)
    print("\rMerging %d snapshots into %s..." % (len(images), pdf_path), flush=True)
    write_pdf(images, pdf_path)
    report(100.0, page)
    print()
    return snapshots, pdf_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Snapshot every page of a Kindle book and merge them into a PDF."
    )
    parser.add_argument("book_id", help="Amazon ASIN (10 characters) or Kindle reader URL")
    parser.add_argument(
        "--headed",
        action="store_true",
        help="show Chrome (use once to complete Amazon sign-in); default is headless",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=MAX_PAGES_DEFAULT,
        help=f"stop after this many pages (default: {MAX_PAGES_DEFAULT})",
    )
    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="skip Chrome and rebuild the PDF from existing snapshots",
    )
    args = parser.parse_args()

    try:
        asin = normalize_asin(args.book_id)
        if args.merge_only:
            snapshots = existing_snapshot_dir(asin)
            images = snapshot_images(snapshots)
            if not images:
                raise KindleToPdfError(f"No snapshots found in {snapshots}")
            pdf_path = BOOK_ROOT / asin / "pdf" / f"{asin}.pdf"
            write_pdf(images, pdf_path)
            report(100.0, len(images))
            print()
        else:
            try:
                snapshots, pdf_path = capture_book(
                    asin, max(1, int(args.max_pages)), bool(args.headed)
                )
            finally:
                close_reader()
        print(f"Snapshots: {snapshots}")
        print(f"PDF:       {pdf_path}")
        return 0
    except KindleToPdfError as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

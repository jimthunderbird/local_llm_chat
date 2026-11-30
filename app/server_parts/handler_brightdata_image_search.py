"""The /brightdata_image_search command."""

from __future__ import annotations

from .core import *
from .brightdata_image_search import (
    BRIGHTDATA_ANSWER_MODEL,
    BrightDataImageSearchError,
    brightdata_image_answer_prompt,
    brightdata_image_search,
)


class HandlerBrightDataImageSearchMixin:
    def _command_brightdata_image_search(self, argument: str) -> None:
        """Search the web by image through Bright Data and Google Lens."""
        try:
            tokens = shlex.split(str(argument or ""))
        except ValueError:
            tokens = []
        if len(tokens) >= 2 and tokens[0].casefold() == "imagedata":
            image_path = " ".join(tokens[1:]).strip()
        elif len(tokens) == 1 and tokens[0].casefold() not in {
            "help",
            "usage",
        }:
            # A bare path is accepted as a convenience.
            image_path = tokens[0]
        else:
            image_path = ""

        if not image_path:
            self._sse_text(
                "output",
                "\nUsage: /brightdata_image_search imagedata "
                "<local_image_filepath>\n"
                "Example: /brightdata_image_search imagedata "
                "~/Pictures/landmark.jpg\n"
                "Copies the image into app/public/images/search, exposes it "
                "through a temporary Cloudflare tunnel, and fetches Google "
                "Lens results through the Bright Data MCP server.\n",
            )
            return

        self._run_brightdata_image_search(image_path)

    def _run_brightdata_image_search(self, image_path: str) -> None:
        state = self.state
        stop_progress = threading.Event()

        def report_progress() -> None:
            seconds = 0
            while not stop_progress.wait(3.0):
                seconds += 3
                self._sse_text(
                    "log",
                    "[brightdata_image_search: still working… "
                    f"{seconds}s]",
                )

        progress_thread = threading.Thread(
            target=report_progress, daemon=True
        )
        progress_thread.start()
        try:
            result = brightdata_image_search(
                image_path,
                on_progress=lambda text: self._sse_text("log", text),
            )
        except BrightDataImageSearchError as exc:
            message = f"Bright Data image search failed: {exc}"
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(
                f"/brightdata_image_search imagedata {image_path}",
                f"/brightdata_image_search imagedata {image_path}",
                message,
            )
            return
        finally:
            stop_progress.set()
            progress_thread.join(timeout=0.2)

        lens_content = result.get("lens_content", "")
        prompt = brightdata_image_answer_prompt(
            lens_content,
            "Identify what this image is and summarize the most relevant "
            "visual matches, places, products, people, logos, or text.",
        )
        self._sse_answer_source(
            source="brightdata_image_search",
            label="Bright Data image search",
            model=BRIGHTDATA_ANSWER_MODEL,
            detail=(
                "Google Lens reverse-image-search results fetched through "
                "the Bright Data MCP server"
            ),
        )
        metrics: dict = {}
        try:
            answer = chat.stream_answer(
                prompt,
                model=BRIGHTDATA_ANSWER_MODEL,
                metrics=metrics,
                emit=lambda text: self._sse_text("delta", text),
                think=False,
            )
        except Exception as exc:
            message = f"Bright Data image search answer failed: {exc}"
            self._sse_text("output", f"\n{message}\n")
            state.latest_answer = message
            state.latest_sources = []
            state.latest_benchmark = None
            state.record_turn(
                f"/brightdata_image_search imagedata {image_path}",
                f"/brightdata_image_search imagedata {image_path}",
                message,
            )
            return

        state.latest_answer = answer
        state.latest_sources = []
        metrics["context_tokens"] = chat.estimate_tokens(prompt)
        metrics["trunks"] = 1
        metrics["candidates"] = 1
        state.latest_benchmark = metrics
        state.record_turn(
            f"/brightdata_image_search imagedata {image_path}",
            f"/brightdata_image_search imagedata {image_path}",
            answer,
        )

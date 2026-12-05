"""The /google_ai_image_search command."""

from __future__ import annotations

from .core import *
from .google_ai_search import google_ai_image_search


class HandlerGoogleAIImageSearchMixin:
    def _command_google_ai_image_search(self, argument: str) -> None:
        try:
            tokens = shlex.split(str(argument or ""))
        except ValueError:
            tokens = []
        image_path = " ".join(tokens).strip()
        if not image_path:
            self._sse_text(
                "output",
                "\nUsage: /google_ai_image_search <local_image_filepath>\n"
                "Example: /google_ai_image_search ~/Pictures/landmark.jpg\n"
                "Uploads the image into Google AI Mode in headless Chrome, "
                "presses Enter in the AI Mode textbox, and streams the "
                "resulting answer.\n",
            )
            return
        self._run_google_ai_image_search(image_path)

    def _run_google_ai_image_search(self, image_path: str) -> None:
        state = self.state
        self._sse_text(
            "log",
            f"[google_ai_image_search: preparing to upload {image_path}]",
        )
        try:
            result = google_ai_image_search(
                image_path,
                log=lambda text: self._sse_text("log", text),
                session_id=state.session_id,
            )
        except (ValueError, RuntimeError, OSError) as exc:
            self._sse_text("error", f"\n/google_ai_image_search: {exc}\n")
            return

        answer = str(result.get("answer") or "").strip()
        screenshot = str(result.get("screenshot") or "").strip()
        if screenshot:
            self._sse_text(
                "log", f"[google_ai_image_search: saved {screenshot}]"
            )
        if not answer:
            reason = str(
                result.get("reason")
                or "AI Mode did not return any answer text for the image"
            )
            self._sse_text(
                "output",
                f"\nGoogle AI Mode image search: {reason}\n",
            )
            return

        self._sse_answer_source(
            source="google_ai_image_search",
            label="Google AI Mode image search",
            model="",
            detail=(
                "Answer produced by Google AI Mode after uploading the "
                "local image in headless Chrome"
            ),
        )
        self._sse_text("delta", answer + "\n")
        sources = [
            source
            for source in (result.get("sources") or [])
            if isinstance(source, dict) and source.get("link")
        ]
        if sources:
            self._sse("web_sources", {"items": sources})
            self._sse_text(
                "log",
                f"[google_ai_image_search: {len(sources)} source(s) "
                "available to learn]",
            )
        images = result.get("images")
        if isinstance(images, list) and images:
            self._sse("gallery", {"items": images})
            self._sse_text(
                "log",
                f"[google_ai_image_search: {len(images)} carousel image(s)]",
            )
        state.latest_answer = answer
        state.latest_sources = []
        state.latest_benchmark = None
        state.record_turn(
            f"/google_ai_image_search {image_path}",
            f"/google_ai_image_search {image_path}",
            answer,
            engine="google_ai_image_search",
        )

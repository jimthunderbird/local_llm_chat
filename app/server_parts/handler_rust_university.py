"""HTTP handler for the /rust_university chat modal."""

from __future__ import annotations

from .core import *
from .retrieval import ClientDisconnected
from .rust_university import (
    RUST_UNIVERSITY_MODEL,
    build_rust_university_messages,
    stream_rust_university_answer,
)


class HandlerRustUniversityMixin:
    def _handle_rust_university_chat(self, question: str, history=None) -> None:
        """Stream one Rust University answer from the Rust-specialized model."""
        question = " ".join(str(question or "").split())
        if not question:
            self._send_error_json("Missing question", 400)
            return
        messages = build_rust_university_messages(question, history)
        self._begin_sse()
        try:
            self._sse(
                "meta",
                {
                    "model": RUST_UNIVERSITY_MODEL,
                    "label": "Rust University",
                },
            )
            answer = stream_rust_university_answer(
                messages,
                lambda text: self._sse_text("delta", text),
            )
            self._sse(
                "done",
                {
                    "answer": answer,
                    "model": RUST_UNIVERSITY_MODEL,
                },
            )
        except ClientDisconnected:
            return
        except Exception as exc:
            try:
                self._sse(
                    "error",
                    {"message": f"Rust University answer failed: {exc}"},
                )
                self._sse("done", {})
            except ClientDisconnected:
                pass

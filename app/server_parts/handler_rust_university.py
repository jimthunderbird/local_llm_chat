"""HTTP handler for the /rust_university chat modal."""

from __future__ import annotations

from .core import *
from .retrieval import ClientDisconnected
from .rust_university import (
    RUST_UNIVERSITY_MODEL,
    add_rust_university_followup,
    build_rust_university_messages,
    load_rust_university_chat,
    save_rust_university_chat,
    stream_rust_university_answer,
)
from .rust_university_graph import (
    ensure_rust_university_knowledge_graph,
    related_rust_context,
)


class HandlerRustUniversityMixin:
    def _handle_rust_university_chat(
        self,
        question: str,
        history=None,
        regenerate_id: str = "",
        followup_id: str = "",
    ) -> None:
        """Stream one Rust University answer from the Rust-specialized model."""
        question = str(question or "").strip()
        if not question:
            self._send_error_json("Missing question", 400)
            return
        self._begin_sse()
        try:
            self._sse(
                "meta",
                {
                    "model": RUST_UNIVERSITY_MODEL,
                    "label": "Rust University",
                },
            )
            context = ""
            try:
                ensure_rust_university_knowledge_graph(
                    log=lambda text: self._sse_text("log", text)
                )
                context = related_rust_context(question)
            except Exception as exc:
                self._sse_text(
                    "log",
                    "[rust_university: knowledge graph unavailable: "
                    f"{exc}]",
                )
            if context:
                self._sse_text(
                    "log",
                    "[rust_university: knowledge graph supplied "
                    f"{len(context)} characters of Rust documentation "
                    "context]",
                )
            effective_history = history
            if followup_id:
                main_entry = load_rust_university_chat(followup_id)
                effective_history = [
                    {
                        "role": "user",
                        "content": str(main_entry.get("question") or ""),
                    },
                    {
                        "role": "assistant",
                        "content": str(main_entry.get("answer") or ""),
                    },
                ]
                for item in main_entry.get("follow_ups") or []:
                    if not isinstance(item, dict):
                        continue
                    effective_history.append(
                        {
                            "role": "user",
                            "content": str(item.get("question") or ""),
                        }
                    )
                    effective_history.append(
                        {
                            "role": "assistant",
                            "content": str(item.get("answer") or ""),
                        }
                    )
            messages = build_rust_university_messages(
                question, effective_history, context=context
            )
            answer = stream_rust_university_answer(
                messages,
                lambda text: self._sse_text("delta", text),
            )
            history_entry = None
            if answer:
                try:
                    if followup_id:
                        history_entry = add_rust_university_followup(
                            followup_id,
                            question,
                            answer,
                        )
                    else:
                        history_entry = save_rust_university_chat(
                            question,
                            answer,
                            entry_id=regenerate_id,
                        )
                except Exception as exc:
                    self._sse_text(
                        "log",
                        "[rust_university: could not cache the chat "
                        f"history: {exc}]",
                    )
            self._sse(
                "done",
                {
                    "answer": answer,
                    "model": RUST_UNIVERSITY_MODEL,
                    "history_id": (
                        history_entry.get("id")
                        if isinstance(history_entry, dict)
                        else ""
                    ),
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

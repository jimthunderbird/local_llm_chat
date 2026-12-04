"""HTTP command and modal handlers for /code_review_graph."""

from __future__ import annotations

from .core import *
from .retrieval import ClientDisconnected
from .code_review_graph import (
    CODE_REVIEW_GRAPH_MODEL,
    _resolve_repo,
    answer_codebase_question,
    browse_directories,
    build_graph_stream,
)


class HandlerCodeReviewGraphMixin:
    def _handle_code_review_graph_browse(
        self, path: str, show_all: bool = False
    ) -> None:
        try:
            payload = browse_directories(path, show_all)
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        self._send_json(payload)

    def _handle_code_review_graph_prepare(self, repo_path: str) -> None:
        try:
            repo = _resolve_repo(repo_path)
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        self._begin_sse()
        try:
            self._sse("meta", {"repo_path": str(repo)})
            self._sse_text("status", "Building the code graph…")
            stats = build_graph_stream(
                str(repo),
                lambda line: self._sse_text("log", line),
            )
            self._sse(
                "done",
                {"repo_path": str(repo), "stats": stats},
            )
        except ClientDisconnected:
            return
        except Exception as exc:
            try:
                self._sse(
                    "error",
                    {"message": f"Code graph preparation failed: {exc}"},
                )
                self._sse("done", {})
            except ClientDisconnected:
                pass

    def _handle_code_review_graph_chat(
        self, repo_path: str, question: str, history=None
    ) -> None:
        try:
            repo = _resolve_repo(repo_path)
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        question = str(question or "").strip()
        if not question:
            self._send_error_json("Missing question", 400)
            return
        self._begin_sse()
        try:
            self._sse(
                "meta",
                {
                    "repo_path": str(repo),
                    "model": CODE_REVIEW_GRAPH_MODEL,
                    "label": "Code Review Graph",
                },
            )
            self._sse_text("status", "Preparing the code graph…")
            result = answer_codebase_question(
                str(repo),
                question,
                history,
                on_delta=lambda text: self._sse_text("delta", text),
                on_log=lambda text: self._sse_text("log", text),
            )
            self._sse(
                "done",
                {
                    "answer": result.get("answer", ""),
                    "stats": result.get("stats", {}),
                    "repo_path": str(repo),
                },
            )
        except ClientDisconnected:
            return
        except Exception as exc:
            try:
                self._sse(
                    "error",
                    {
                        "message": (
                            "Code review graph answer failed: "
                            f"{exc}"
                        )
                    },
                )
                self._sse("done", {})
            except ClientDisconnected:
                pass

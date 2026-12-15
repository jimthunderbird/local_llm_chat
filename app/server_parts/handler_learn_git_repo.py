"""HTTP command and modal handlers for /learn_git_repo."""

from __future__ import annotations

from .core import *
from .retrieval import ClientDisconnected
from .learn_git_repo import (
    GIT_REPO_PI_MODEL_9B,
    begin_git_repo_pi_turn,
    build_code9b_question_prompt,
    build_git_repo_question_prompt,
    clear_rolling_chat_context_file,
    delete_git_repo_history,
    forget_git_repo_chat_state,
    get_git_repo_chat_state,
    get_git_repo_context_text,
    get_git_repo_history_entry,
    git_repo_title,
    is_local_git_repo,
    is_repo_overview_question,
    list_git_repo_history,
    list_recent_git_repos,
    normalize_git_repo_url,
    normalize_git_repo_model,
    prepare_git_repo,
    record_git_repo_turn,
    record_recent_git_repo,
    reset_git_repo_rolling_context,
    stop_git_repo_turn,
    stream_code9b_cli_answer,
    stream_pi_git_repo_answer,
)


class HandlerLearnGitRepoMixin:
    def _handle_learn_git_repo_prepare(
        self, url: str, refresh: bool = False
    ) -> None:
        """Clone and index one repository, streaming progress to the modal."""
        try:
            normalized = normalize_git_repo_url(url)
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        self._begin_sse()
        try:
            # Opening this modal starts a brand-new pi conversation. Close any
            # previous session for the same repository before preparing it.
            forget_git_repo_chat_state(normalized)
            self._sse(
                "meta",
                {
                    "url": normalized,
                    "title": git_repo_title(normalized),
                    "local": is_local_git_repo(normalized),
                    "refresh": bool(refresh),
                },
            )
            meta = prepare_git_repo(
                normalized,
                refresh=refresh,
                on_log=lambda text: self._sse_text("log", text),
            )
            record_recent_git_repo(meta)
            # Create the modal's pi session as soon as the modal is ready.
            # Opening a repository always starts a brand-new conversation, so
            # the rolling context file is deleted even when it belongs to a
            # different repository from the one being opened.
            session = get_git_repo_chat_state(normalized)
            clear_rolling_chat_context_file()
            self._sse("ready", meta)
            self._sse("done", meta)
        except ClientDisconnected:
            return
        except Exception as exc:
            try:
                self._sse(
                    "error",
                    {
                        "message": (
                            "Could not learn this repository: "
                            f"{exc}"
                        )
                    },
                )
                self._sse("done", {})
            except ClientDisconnected:
                pass

    def _handle_learn_git_repo_chat(
        self,
        url: str,
        question: str,
        reset: bool = False,
        model: str = "",
        history_entry_id: str = "",
    ) -> None:
        """Stream one answer scoped to a learned repository."""
        try:
            session = get_git_repo_chat_state(url)
        except (RuntimeError, ValueError) as exc:
            self._begin_sse()
            try:
                self._sse("error", {"message": str(exc)})
                self._sse("done", {})
            except ClientDisconnected:
                pass
            return

        previous_state = self.state
        self.state = session
        try:
            with session.lock:
                if reset:
                    session.reset_conversation()
                    session.git_repo_turns = []
                    session.git_repo_round = 0
                    reset_git_repo_rolling_context(session)
                    session.git_repo_overview_used = False
                    session.cache.clear()
                    session.latest_answer = None
                    session.latest_sources = []
                    session.latest_benchmark = None
                self._begin_sse()
                try:
                    self._sse("meta", session.snapshot())
                    # Every question gets a brand-new pi session. Follow-up
                    # questions carry the rolling N-pair context file instead
                    # of relying on pi's session history.
                    answer_model = normalize_git_repo_model(model)
                    session.git_repo_model = answer_model
                    session.git_repo_cancel_requested = False
                    self._sse(
                        "rewritten",
                        {
                            "question": question,
                            "original": question,
                        },
                    )
                    if answer_model == GIT_REPO_PI_MODEL_9B:
                        # The 9b option runs the standalone code9b_cli agent
                        # instead of pi. It streams assistant text on stdout
                        # and tool progress on stderr.
                        prompt_question = build_code9b_question_prompt(
                            question,
                            session=session,
                            history_entry_id=history_entry_id,
                        )
                        answer = stream_code9b_cli_answer(
                            session.git_repo_url,
                            prompt_question,
                            on_delta=lambda text: self._sse_text(
                                "delta", text
                            ),
                            on_log=lambda text: self._sse_text("log", text),
                            on_progress=lambda text: self._sse_text(
                                "progress", text
                            ),
                            on_process=lambda process: setattr(
                                session, "git_repo_pi_process", process
                            ),
                        )
                    else:
                        # The pi-backed models (qwen4:35b-a3b,
                        # ornith-1.5:35b, and mimo-v2.6-flash:cloud) use the
                        # exact same pi tool flow; switching models only
                        # changes the pi --model argument.
                        prompt_question = build_git_repo_question_prompt(
                            question,
                            session=session,
                            model=answer_model,
                            history_entry_id=history_entry_id,
                        )
                        # Clear the previous pi session before starting.
                        session_id, session_dir = begin_git_repo_pi_turn(
                            session
                        )
                        fast_overview = (
                            is_repo_overview_question(question)
                            and not getattr(
                                session, "git_repo_overview_used", False
                            )
                        )
                        session.git_repo_overview_used = True
                        answer = stream_pi_git_repo_answer(
                            session.git_repo_url,
                            prompt_question,
                            on_delta=lambda text: self._sse_text(
                                "delta", text
                            ),
                            on_log=lambda text: self._sse_text("log", text),
                            on_progress=lambda text: self._sse_text(
                                "progress", text
                            ),
                            on_activity=lambda kind, payload: self._sse(
                                "activity", {**payload, "kind": kind}
                            ),
                            session_id=session_id,
                            session_dir=session_dir,
                            fast_overview=fast_overview,
                            on_process=lambda process: setattr(
                                session, "git_repo_pi_process", process
                            ),
                            model=answer_model,
                        )
                    if getattr(session, "git_repo_cancel_requested", False):
                        self._sse(
                            "cancelled", {"message": "Stopped by user."}
                        )
                        self._sse("done", {"state": session.snapshot()})
                        return
                    saved_entry_id = record_git_repo_turn(
                        session,
                        question,
                        answer,
                        history_entry_id=history_entry_id,
                    )
                    done_payload = {
                        "state": session.snapshot(),
                        "history_entry_id": saved_entry_id,
                        "benchmark": (
                            chat.format_benchmark_line(
                                session.latest_benchmark
                            )
                            if session.latest_benchmark is not None
                            else ""
                        ),
                    }
                    self._sse("done", done_payload)
                except ClientDisconnected:
                    pass
                except Exception as exc:
                    if getattr(session, "git_repo_cancel_requested", False):
                        try:
                            self._sse(
                                "cancelled", {"message": "Stopped by user."}
                            )
                            self._sse(
                                "done", {"state": session.snapshot()}
                            )
                        except ClientDisconnected:
                            pass
                    else:
                        try:
                            self._sse("error", {"message": str(exc)})
                            self._sse(
                                "done", {"state": session.snapshot()}
                            )
                        except ClientDisconnected:
                            pass
        finally:
            self.state = previous_state

    def _handle_learn_git_repo_recent(self) -> None:
        self._send_json({"items": list_recent_git_repos()})

    def _handle_learn_git_repo_history(self, url: str) -> None:
        try:
            items = list_git_repo_history(url)
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        self._send_json({"items": items})

    def _handle_learn_git_repo_history_entry(
        self, url: str, entry_id: str
    ) -> None:
        try:
            item = get_git_repo_history_entry(url, entry_id)
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        if item is None:
            self._send_error_json("Saved question not found", 404)
            return
        self._send_json({"item": item})

    def _handle_learn_git_repo_history_delete(
        self, url: str, ids: list[str]
    ) -> None:
        try:
            removed = delete_git_repo_history(url, ids)
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        self._send_json({"removed": removed})

    def _handle_learn_git_repo_context(self, url: str) -> None:
        try:
            text = get_git_repo_context_text(url)
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        self._send_json({"url": url, "text": text})

    def _handle_learn_git_repo_stop(self, url: str) -> None:
        try:
            stopped = stop_git_repo_turn(url)
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        self._send_json({"stopped": bool(stopped), "url": url})

    def _handle_learn_git_repo_close(self, url: str) -> None:
        forget_git_repo_chat_state(url)
        self._send_json({"closed": True, "url": url})

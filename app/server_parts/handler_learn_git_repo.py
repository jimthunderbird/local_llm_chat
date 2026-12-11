"""HTTP command and modal handlers for /learn_git_repo."""

from __future__ import annotations

from .core import *
from .retrieval import ClientDisconnected
from .learn_git_repo import (
    begin_git_repo_pi_turn,
    build_git_repo_question_prompt,
    clear_rolling_chat_context_file,
    forget_git_repo_chat_state,
    get_git_repo_chat_state,
    get_git_repo_context_text,
    git_repo_title,
    is_local_git_repo,
    is_repo_overview_question,
    list_recent_git_repos,
    normalize_git_repo_url,
    normalize_git_repo_model,
    prepare_git_repo,
    prepare_git_repo_fast_answer,
    record_git_repo_turn,
    record_recent_git_repo,
    reset_git_repo_rolling_context,
    stream_git_repo_fast_answer,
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
        self, url: str, question: str, reset: bool = False, model: str = ""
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
                    fast_answer = prepare_git_repo_fast_answer(
                        session, question, model=answer_model
                    )
                    prompt_question = (
                        build_git_repo_question_prompt(
                            question,
                            session=session,
                        )
                        if fast_answer is None
                        else ""
                    )
                    self._sse(
                        "rewritten",
                        {
                            "question": question,
                            "original": question,
                        },
                    )
                    # Clear the previous pi session before starting this turn.
                    session_id, session_dir = begin_git_repo_pi_turn(session)
                    if fast_answer is not None:
                        self._sse_text(
                            "progress",
                            "answering from the repository overview…",
                        )
                        fast_emitted = False

                        def on_fast_delta(text: str) -> None:
                            nonlocal fast_emitted
                            if text:
                                fast_emitted = True
                                self._sse_text("delta", text)

                        try:
                            answer = stream_git_repo_fast_answer(
                                session.git_repo_url,
                                str(fast_answer.get("prompt") or ""),
                                on_delta=on_fast_delta,
                                session_dir=session_dir,
                                model=answer_model,
                            )
                            session.git_repo_overview_used = True
                        except Exception as exc:
                            if fast_emitted:
                                raise
                            self._sse_text(
                                "log",
                                "[learn_git_repo: fast answer unavailable, "
                                f"using pi tools: {exc}]",
                            )
                            prompt_question = build_git_repo_question_prompt(
                                question,
                                session=session,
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
                                on_log=lambda text: self._sse_text(
                                    "log", text
                                ),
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
                    else:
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
                            on_delta=lambda text: self._sse_text("delta", text),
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
                    record_git_repo_turn(
                        session,
                        question,
                        answer,
                    )
                    done_payload = {
                        "state": session.snapshot(),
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
                    try:
                        self._sse("error", {"message": str(exc)})
                        self._sse("done", {"state": session.snapshot()})
                    except ClientDisconnected:
                        pass
        finally:
            self.state = previous_state

    def _handle_learn_git_repo_recent(self) -> None:
        self._send_json({"items": list_recent_git_repos()})

    def _handle_learn_git_repo_context(self, url: str) -> None:
        try:
            text = get_git_repo_context_text(url)
        except ValueError as exc:
            self._send_error_json(str(exc), 400)
            return
        self._send_json({"url": url, "text": text})

    def _handle_learn_git_repo_close(self, url: str) -> None:
        forget_git_repo_chat_state(url)
        self._send_json({"closed": True, "url": url})

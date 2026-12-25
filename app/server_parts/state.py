"""Server-side chat state, retrieval, and answer streaming."""

from __future__ import annotations

from .core import *
from .local_llm_chat import LOCAL_LLM_CHAT_MODEL


# The global trunk corpus is shared by every chat session. It used to be
# loaded while the server started, before the browser had chosen a mode. The
# main chat defaults to Online, so loading it eagerly wasted both startup time
# and hundreds of megabytes until the user actually switched to Local mode.
# ``load_shared_global_corpus`` loads it once, on first demand, and every
# session shares the same immutable list of chunk objects.
_GLOBAL_CORPUS_LOCK = threading.RLock()
_GLOBAL_CORPUS: list[chat.Chunk] | None = None
# Learning a chat answer adds trunks to .chat/articles_cache. Bump this
# generation so Local-mode sessions reload the shared corpus and can retrieve
# the newly learned exa_knowledge_* trunks.
_GLOBAL_CORPUS_GENERATION = 0


def invalidate_shared_global_corpus() -> None:
    """Mark the shared Local corpus as stale after learning new knowledge."""
    global _GLOBAL_CORPUS, _GLOBAL_CORPUS_GENERATION
    with _GLOBAL_CORPUS_LOCK:
        _GLOBAL_CORPUS = None
        _GLOBAL_CORPUS_GENERATION += 1


def shared_global_corpus_generation() -> int:
    return _GLOBAL_CORPUS_GENERATION


def load_shared_global_corpus() -> list[chat.Chunk]:
    """Load (once) and return the process-wide global corpus."""
    global _GLOBAL_CORPUS
    if _GLOBAL_CORPUS is not None:
        return _GLOBAL_CORPUS
    with _GLOBAL_CORPUS_LOCK:
        if _GLOBAL_CORPUS is None:
            chunks, _printed, error = load_all_chunks_captured()
            if error or chunks is None:
                raise RuntimeError(
                    error or "No trunks found in the global corpus"
                )
            _GLOBAL_CORPUS = chunks
    return _GLOBAL_CORPUS


# The Google AI Mode browser page is an optional accelerator.  The app only
# continues it while its own per-session fence still matches; the page itself
# is never the source of truth for conversation state.
NATIVE_THREAD_TTL_SECONDS = 30 * 60


class ChatState:
    """The server-side equivalent of chat.py's interactive session state."""

    def __init__(
        self,
        max_context_tokens: int = chat.MAX_CONTEXT_TOKENS,
        progressive: bool = False,
        chunks: list[chat.Chunk] | None = None,
        *,
        lazy_corpus: bool = False,
        session_id: str = "",
    ) -> None:
        self.lock = threading.RLock()
        self.max_context_tokens = max_context_tokens
        self.progressive = progressive
        # Isolated in-modal sessions can bound one answer generation so a
        # local model that stalls without emitting tokens cannot leave the
        # browser on "thinking..." forever. Regular chat leaves this None.
        self.answer_deadline_seconds: float | None = None
        # Each browser tab is a chat session with its own conversation and a
        # directory under .chat/session/<session_id>/.
        self.session_id = str(session_id or "")
        self.created_at = __import__("time").time()
        self.depth: int | None = chat.DEFAULT_DEPTH
        # The language of the most recent code question, when one was named.
        # It lets a follow-up such as "now add error handling" keep using the
        # same official documentation.
        self.code_language: str = ""
        self.transcript: str | None = None
        # Set on an isolated in-modal session for one learned news story.
        self.news_id: str | None = None
        # Set on an isolated in-modal session for one learned Kindle book.
        self.kindle_asin: str | None = None
        self.kindle_title: str = ""
        self.kindle_thread_id: str = ""
        self.pdf_name: str | None = None
        # Set on an isolated in-modal session for one learned git repository.
        self.git_repo_url: str | None = None
        self.git_repo_title: str = ""
        # One pi conversation session per open /learn_git_repo modal. Every
        # question in the modal uses the same session id and directory.
        self.git_repo_pi_session_id: str = ""
        self.git_repo_pi_session_dir: str = ""
        self.git_repo_pi_process: subprocess.Popen | None = None
        # Previous repository questions and answers. Every new pi session is
        # fresh, so the last few turns are persisted to the rolling context
        # file and prepended to follow-up questions.
        self.git_repo_turns: list[dict] = []
        self.git_repo_round: int = 0
        self.git_repo_model: str = ""
        self.article_path: str | None = None
        self.article_title: str = ""
        self.article_structure: dict | None = None
        self.article_iterative = False
        # /code_meditate uses its own indexed chunks for the app source tree
        # instead of replacing the main corpus in self.chunks.
        self.code_meditate_mode = False
        self.code_meditate_chunks: list[chat.Chunk] = []
        # /local_llm_chat answers every question directly from the local
        # model without retrieval until it is turned off.
        self.local_llm_chat_mode = False
        # /exa answers questions from fresh Exa MCP web results in its own
        # conversation thread until /exa off is entered. The main Mode selector
        # defaults to Online, which runs this path by default.
        self.exa_mode = True
        # The /mathtutor session the browser is currently using. Sessions are
        # also discoverable on disk, so a server restart resumes the latest
        # uploaded test papers.
        self.mathtutor_session_id: str | None = None
        self.cache = chat.AnswerCache()
        # /youtube search results are reused by the "More" button instead of
        # rerunning the (network-bound) YouTube search from scratch.
        self.youtube_search_cache: dict[str, list[dict]] = {}
        # In-progress background cache growth, keyed by search keyword.
        # The More handler waits on the event instead of starting a duplicate
        # search for the same keyword.
        self.youtube_prefetch: dict[str, threading.Event] = {}
        # Background /youtube search card "Learn" jobs, keyed by video id.
        self.video_learn_jobs: dict[str, dict] = {}
        self.video_learn_lock = threading.Lock()
        self.latest_answer: str | None = None
        self.latest_sources: list[tuple[chat.Chunk, float]] = []
        self.latest_benchmark: dict | None = None
        self.benchmark_mode = False
        # /anthem keeps a provider-directory thread. While the mode is on,
        # ordinary questions are answered by the Anthem search path until
        # the user enters /anthem off. The last directory context is retained
        # so a follow-up such as "what is his phone number?" can be answered.
        self.anthem_mode = False
        self.anthem_context = ""
        self.anthem_plan: dict[str, str] = {}
        self.anthem_providers: list[dict] = []
        self.anthem_source = ""
        self.anthem_records = 0
        self.anthem_items_sent = False
        # /united_healthcare uses the public UnitedHealthcare Plan-Net FHIR
        # directory. It has its own mode and conversation thread.
        self.united_healthcare_mode = False
        self.united_healthcare_context = ""
        self.united_healthcare_plan: dict[str, str] = {}
        self.united_healthcare_providers: list[dict] = []
        self.united_healthcare_source = ""
        self.united_healthcare_records = 0
        # /research_with_the_news keeps answering every following question in
        # the accumulated research context until the user turns it off. This is
        # an explicit research command; the Online Mode selector uses /exa by
        # default instead.
        self.research_with_news_mode = False
        # /moonbit answers questions from the official MoonBit documentation
        # in its own conversation thread until /moonbit off.
        self.moonbit_mode = False
        # /sat answers SAT math questions using the PineSAT question bank.
        self.sat_mode = False
        # /claude_university answers questions from claude.com in its own
        # conversation thread until /claude_university off.
        self.claude_university_mode = False
        # A question shown without its answer can be revealed on a follow-up.
        self.sat_pending_question: dict | None = None
        # Recently presented question IDs, so "show me a new question"
        # returns a different bank question.
        self.sat_recent_question_ids: list[str] = []
        self.conversation: list[dict] = []
        self.conversation_summary: str = ""
        self.conversation_summary_turns: int = 0
        self.conversation_revision = 0
        # Canonical cross-engine context.  Every answer engine receives a
        # projection of this state; provider-native threads only accelerate a
        # turn when the fence in can_continue_native() still matches.
        self.turn_seq = 0
        self.last_engine = ""
        self.engine_threads: dict[str, dict] = {}
        # Short-lived, in-memory engine pauses after provider failures.  This
        # avoids paying the same blocked-provider timeout on every follow-up.
        self.engine_cooldowns: dict[str, float] = {}
        # Rewrite provenance for the current turn and a small cache keyed by
        # conversation revision + normalized question.
        self.pending_rewrite: dict | None = None
        self.rewrite_cache: dict[tuple[int, str], ConversationResolution] = {}
        self.topic = ""
        self.topic_entity = ""
        self.entities: list[dict] = []
        self.constraints: list[str] = []
        self.route = {
            "primary": "keenable",
            "fallback": ["ornith_web_search", "parallel_ai", "exa"],
            "sticky": True,
        }
        # English Corner: corpus band highlighted in article readers. Shared
        # through .chat/english_corner_settings.json so a server restart keeps
        # the learner's chosen difficulty band. When the setting has never
        # been written, highlighting starts at the documented default band;
        # an explicitly saved empty value/"off" keeps it disabled.
        saved_english_range = _load_english_corner_settings().get(
            "english_words_to_learn"
        )
        if saved_english_range is None:
            self.english_words_to_learn = ENGLISH_CORNER_DEFAULT_RANGE
        else:
            self.english_words_to_learn = str(saved_english_range).strip()
        self.english_words_label = ""
        chat.HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        chat.HISTORY_FILE.touch(exist_ok=True)
        self.lazy_corpus = bool(lazy_corpus and chunks is None)
        self._corpus_loaded = chunks is not None
        self._corpus_generation = shared_global_corpus_generation()
        if chunks is None and not self.lazy_corpus:
            chunks, _printed, error = load_all_chunks_captured()
            if error or chunks is None:
                raise SystemExit(error or "No trunks found in the global corpus")
            self._corpus_loaded = True
        if chunks is None:
            chunks = []
        self.chunks = chunks
        # The global corpus stays loaded even while /transcript or /article uses
        # a narrower in-memory scope.
        # An explicitly supplied corpus (the in-video chat) is also used as the
        # fallback corpus.
        self.global_chunks = chunks
        self.history: list[str] = self.read_history()
        self.started_at = __import__("time").time()

    # ---- corpus ------------------------------------------------------
    def corpus_stale(self) -> bool:
        """Whether Local mode has a loaded corpus older than learned answers."""
        if not self._corpus_loaded or not self.chunks:
            return False
        if (
            self.article_path is not None
            or self.transcript is not None
            or self.news_id is not None
            or self.kindle_asin is not None
            or self.pdf_name is not None
            or self.git_repo_url is not None
        ):
            return False
        return self._corpus_generation != shared_global_corpus_generation()

    def ensure_corpus(self) -> bool:
        """Load or refresh the shared global corpus for Local mode.

        Returns True when a corpus is available. An explicit scope such as a
        transcript or article already carries its own chunks, so it does not
        need the global corpus.
        """
        if self._corpus_loaded and self.chunks and not self.corpus_stale():
            return True
        if self.chunks and not self.corpus_stale():
            self._corpus_loaded = True
            return True
        if self.transcript:
            try:
                chunks = chat.load_chunks(
                    {self.transcript}, announce=False
                )
            except SystemExit:
                chunks = []
            if chunks:
                self.chunks = chunks
                self.global_chunks = chunks
                self._corpus_loaded = True
                self._corpus_generation = shared_global_corpus_generation()
                chat.clear_bm25_cache()
                return True
        if self.article_path is not None:
            return False
        if self.git_repo_url is not None:
            return False
        chunks = load_shared_global_corpus()
        self.chunks = chunks
        self.global_chunks = chunks
        self._corpus_loaded = True
        self._corpus_generation = shared_global_corpus_generation()
        chat.clear_bm25_cache()
        return True

    # ---- session persistence ----------------------------------------
    @property
    def session_dir(self) -> Path | None:
        if not self.session_id:
            return None
        return chat.CHAT_DIR / "session" / self.session_id

    def load_session(self) -> None:
        """Restore this session's saved conversation from disk, if present."""
        directory = self.session_dir
        if directory is None:
            return
        path = directory / "context.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return
        conversation = data.get("conversation")
        if isinstance(conversation, list):
            self.conversation = [
                turn for turn in conversation if isinstance(turn, dict)
            ]
        self.conversation_summary = str(
            data.get("conversation_summary") or ""
        )
        try:
            self.conversation_summary_turns = int(
                data.get("conversation_summary_turns") or 0
            )
        except (TypeError, ValueError):
            self.conversation_summary_turns = 0
        self.latest_answer = data.get("latest_answer")
        if not isinstance(self.latest_answer, str):
            self.latest_answer = None
        self.exa_mode = bool(data.get("exa_mode", True))
        depth = data.get("depth")
        if depth is None or isinstance(depth, int):
            self.depth = depth
        self.transcript = (
            str(data.get("transcript"))
            if data.get("transcript")
            else None
        )
        # Canonical cross-engine fields.  Older context.json files do not have
        # them, so every read is defensive and can be reconstructed.
        try:
            turn_seq = int(data.get("turn_seq") or 0)
        except (TypeError, ValueError):
            turn_seq = 0
        for index, turn in enumerate(self.conversation, 1):
            if not isinstance(turn, dict):
                continue
            try:
                turn_id = int(turn.get("turn_id") or 0)
            except (TypeError, ValueError):
                turn_id = 0
            if turn_id <= 0:
                turn["turn_id"] = index
                turn_id = index
            turn_seq = max(turn_seq, turn_id)
        self.turn_seq = turn_seq
        self.last_engine = str(data.get("last_engine") or "")
        if not self.last_engine and self.conversation:
            last = self.conversation[-1]
            if isinstance(last, dict):
                self.last_engine = str(last.get("engine") or "")
        self.topic = str(data.get("topic") or "")
        self.topic_entity = str(data.get("topic_entity") or "")
        if not self.topic_entity and self.conversation:
            for turn in reversed(self.conversation):
                if not isinstance(turn, dict):
                    continue
                if turn.get("topic_entity"):
                    self.topic_entity = str(turn["topic_entity"])
                    break
                derived = derive_topic_entity(
                    str(turn.get("question") or ""),
                    str(turn.get("resolved_question") or ""),
                    str(turn.get("answer") or ""),
                )
                if derived:
                    self.topic_entity = derived
                    break
        entities = data.get("entities")
        self.entities = (
            [item for item in entities if isinstance(item, dict)]
            if isinstance(entities, list)
            else []
        )
        constraints = data.get("constraints")
        self.constraints = (
            [str(item) for item in constraints if str(item).strip()]
            if isinstance(constraints, list)
            else []
        )
        self.engine_threads = {}
        threads = data.get("engine_threads")
        if isinstance(threads, dict):
            for engine, meta in threads.items():
                if not isinstance(meta, dict):
                    continue
                if str(meta.get("session_id") or "") != self.session_id:
                    continue
                # A process restart invalidates browser/provider handles even
                # when the detached Chrome process survived.  Keep the record
                # for diagnostics but force a fresh native thread.
                record = dict(meta)
                record["expires_at"] = 0
                self.engine_threads[str(engine)] = record
        route = data.get("route")
        if isinstance(route, dict):
            primary = str(route.get("primary") or "keenable")
            if primary == "google_ai_mode":
                primary = "keenable"
            self.route = {
                "primary": primary,
                "fallback": [
                    str(item)
                    for item in (route.get("fallback") or [])
                    if str(item).strip() and str(item) != "google_ai_mode"
                ]
                or ["ornith_web_search", "parallel_ai", "exa"],
                "sticky": bool(route.get("sticky", True)),
            }
        self.conversation_revision += 1

    def save_session(self) -> None:
        """Persist the conversation context for this browser tab."""
        directory = self.session_dir
        if directory is None:
            return
        try:
            directory.mkdir(parents=True, exist_ok=True)
            payload = {
                "session_id": self.session_id,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "conversation": self.conversation,
                "conversation_summary": self.conversation_summary,
                "conversation_summary_turns": self.conversation_summary_turns,
                "turn_seq": self.turn_seq,
                "last_engine": self.last_engine,
                "engine_threads": self.engine_threads,
                "topic": self.topic,
                "topic_entity": self.topic_entity,
                "entities": self.entities,
                "constraints": self.constraints,
                "route": self.route,
                "latest_answer": self.latest_answer,
                "exa_mode": self.exa_mode,
                "depth": self.depth,
                "transcript": self.transcript,
            }
            path = directory / "context.json"
            temp = directory / ".context.json.tmp"
            temp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temp.replace(path)
        except OSError:
            return

    def delete_session(self) -> None:
        """Close this tab's session and clear its saved context."""
        directory = self.session_dir
        if directory is None:
            return
        session_id = self.session_id
        if session_id:
            try:
                from .google_ai_search import close_google_ai_session

                close_google_ai_session(session_id)
            except Exception:
                pass
        try:
            shutil.rmtree(directory, ignore_errors=True)
        except OSError:
            pass
        self.session_id = ""

    # ---- history -----------------------------------------------------
    def read_history(self) -> list[str]:
        try:
            lines = chat.HISTORY_FILE.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
        except OSError:
            return []
        return [line for line in lines if line.strip()]

    def append_history(self, entry: str) -> None:
        entry = entry.replace("\n", " ").strip()
        if not entry:
            return
        try:
            with chat.HISTORY_FILE.open("a", encoding="utf-8") as handle:
                handle.write(entry + "\n")
        except OSError:
            return
        if not self.history or self.history[-1] != entry:
            self.history.append(entry)
            if len(self.history) > 2000:
                self.history = self.history[-2000:]

    # ---- conversation ------------------------------------------------
    def reset_conversation(self) -> None:
        self.conversation.clear()
        self.conversation_summary = ""
        self.conversation_summary_turns = 0
        self.turn_seq = 0
        self.last_engine = ""
        self.engine_threads.clear()
        self.topic = ""
        self.topic_entity = ""
        self.entities = []
        self.constraints = []
        self.pending_rewrite = None
        self.rewrite_cache.clear()
        self.conversation_revision += 1
        # The user cleared or changed the topic.  Invalidate the provider's
        # browser thread so it cannot be continued with stale context.
        if self.session_id:
            try:
                from .google_ai_search import invalidate_google_ai_thread

                invalidate_google_ai_thread(self.session_id)
            except Exception:
                pass

    def can_continue_native(self, engine: str = "google_ai_mode") -> bool:
        """Whether a provider-native thread is safe to continue this turn.

        Native threads are only accelerators.  A thread may be reused only
        when the previous committed turn was answered by the same engine, the
        thread belongs to this session, and its turn/revision fence matches the
        canonical conversation.  Anything else starts a fresh provider thread.
        """
        engine = str(engine or "")
        if not engine or self.last_engine != engine:
            return False
        meta = self.engine_threads.get(engine)
        if not isinstance(meta, dict):
            return False
        if str(meta.get("session_id") or "") != self.session_id:
            return False
        try:
            last_turn_id = int(meta.get("last_turn_id") or 0)
            revision = int(meta.get("revision") or 0)
            expires_at = float(meta.get("expires_at") or 0)
        except (TypeError, ValueError):
            return False
        return (
            last_turn_id == self.turn_seq
            and revision == self.conversation_revision
            and expires_at > time.time()
        )

    def _remember_engine_turn(self, engine: str) -> None:
        """Advance the native-thread fence after one committed turn."""
        engine = str(engine or "")
        if engine == "google_ai_mode":
            now = time.time()
            self.engine_threads["google_ai_mode"] = {
                "engine": engine,
                "session_id": self.session_id,
                "last_turn_id": self.turn_seq,
                "revision": self.conversation_revision,
                "last_activity": now,
                "expires_at": now + NATIVE_THREAD_TTL_SECONDS,
            }
        elif engine:
            # A different engine answered the latest turn, so the Google
            # browser thread is no longer the current conversation path.
            self.engine_threads.pop("google_ai_mode", None)

    def clear_context(self) -> None:
        """Drop every conversational/answer context and start fresh.

        Used by ``/refresh``: the next question must not inherit earlier
        questions, answers, sources, follow-up rewrites, or a provider-mode
        thread. Knowledge scopes (global corpus, transcript, article) and the
        active mode flags are deliberately left in place; the caller decides
        which corpus to reload.
        """
        self.reset_conversation()
        self.cache.clear()
        self.latest_answer = None
        self.latest_sources = []
        self.latest_benchmark = None
        self.code_language = ""
        # Provider directories keep their own accumulated search thread.
        self.anthem_context = ""
        self.anthem_plan = {}
        self.anthem_providers = []
        self.anthem_source = ""
        self.anthem_records = 0
        self.anthem_items_sent = False
        self.united_healthcare_context = ""
        self.united_healthcare_plan = {}
        self.united_healthcare_providers = []
        self.united_healthcare_source = ""
        self.united_healthcare_records = 0
        # A pending SAT question/reveal history belongs to the old thread.
        self.sat_pending_question = None
        self.sat_recent_question_ids = []

    def default_to_online_mode(self) -> None:
        """Reset the knowledge mode to Online for a fresh chat load.

        The chat state is shared by the browser and the server, so a provider
        mode left active in an earlier session must not become the default
        mode a newly loaded page sees.
        """
        was_default_exa = self.exa_mode and not self.research_with_news_mode
        provider_mode_was_on = (
            self.anthem_mode
            or self.united_healthcare_mode
            or self.moonbit_mode
            or self.sat_mode
            or self.claude_university_mode
            or self.code_meditate_mode
            or self.local_llm_chat_mode
            or self.exa_mode
            or self.research_with_news_mode
        )
        self.moonbit_mode = False
        self.sat_mode = False
        self.claude_university_mode = False
        self.code_meditate_mode = False
        self.code_meditate_chunks = []
        self.local_llm_chat_mode = False
        # Online is the default main chat mode, and its default behavior is
        # /exa web search rather than the explicit news-research pipeline.
        self.exa_mode = True
        self.research_with_news_mode = False
        self.anthem_mode = False
        self.anthem_context = ""
        self.anthem_plan = {}
        self.anthem_providers = []
        self.anthem_source = ""
        self.anthem_records = 0
        self.anthem_items_sent = False
        self.united_healthcare_mode = False
        self.united_healthcare_context = ""
        self.united_healthcare_plan = {}
        self.united_healthcare_providers = []
        self.united_healthcare_source = ""
        self.united_healthcare_records = 0
        if provider_mode_was_on or not was_default_exa:
            self.reset_conversation()
        self.cache.clear()

    def _remember_rewrite(
        self,
        question: str,
        resolution: ConversationResolution,
    ) -> ConversationResolution:
        self.pending_rewrite = {
            "user_question": question,
            "resolved_question": resolution.question,
            "is_follow_up": bool(resolution.is_follow_up),
            "is_unrelated": bool(resolution.is_unrelated),
            "tier": resolution.tier or "none",
            "model": resolution.model or "",
            "validated": bool(resolution.validated),
        }
        return resolution

    def resolve_question(self, question: str) -> ConversationResolution:
        """Interpret a question against the recent conversation.

        A related follow-up is rewritten into a standalone retrieval question.
        A question that is completely unrelated to the previous turns starts a
        fresh context, so stale names and pronouns cannot leak into later
        retrieval.

        Rewrite provenance is kept in ``pending_rewrite`` for the committed
        turn, and successful resolutions are cached for the current
        conversation revision.
        """
        self.pending_rewrite = None
        if not self.conversation:
            return self._remember_rewrite(
                question, ConversationResolution(question)
            )
        if not question_needs_context(question, self.conversation):
            overlap = conversation_overlap_ratio(question, self.conversation)
            if overlap > 0.5:
                return self._remember_rewrite(
                    question, ConversationResolution(question)
                )
            if overlap == 0.0 and not self.conversation_summary:
                # No shared topic at all: confidently a fresh question.
                self.reset_conversation()
                return self._remember_rewrite(
                    question,
                    ConversationResolution(
                        question, is_follow_up=False, is_unrelated=True
                    ),
                )
            # Partial overlap is ambiguous: ask the conversation model instead
            # of guessing, so a longer follow-up is not dropped and a longer
            # unrelated question does not inherit stale context.
        cache_key = (
            self.conversation_revision,
            normalize_question_for_comparison(question),
        )
        cached = self.rewrite_cache.get(cache_key)
        if cached is not None:
            return self._remember_rewrite(question, cached)
        resolution = rewrite_follow_up(
            question, self.conversation, self.conversation_summary
        )
        if resolution is None:
            return self._remember_rewrite(
                question, ConversationResolution(question)
            )
        if resolution.is_unrelated:
            self.reset_conversation()
            return self._remember_rewrite(question, resolution)
        if len(self.rewrite_cache) >= 64:
            self.rewrite_cache.pop(next(iter(self.rewrite_cache)), None)
        self.rewrite_cache[cache_key] = resolution
        return self._remember_rewrite(question, resolution)

    def compact_conversation(self, force: bool = False) -> bool:
        """Fold older turns into a compact running summary.

        The newest turns stay verbatim. Compaction triggers only after the
        conversation has grown past ``CONVERSATION_COMPACT_AFTER_TURNS``; a
        manual ``/compact`` can force it earlier. The summary model is the small
        helper that is already resident, so this does not add an answer-model
        call. If summarization fails, a deterministic question list is kept so
        no history is silently lost.
        """
        if len(self.conversation) <= 1:
            return False
        if (
            not force
            and len(self.conversation) <= CONVERSATION_COMPACT_AFTER_TURNS
        ):
            return False
        keep_count = min(
            CONVERSATION_RECENT_TURNS_AFTER_COMPACT,
            len(self.conversation) - 1,
        )
        if keep_count < 1:
            return False
        evicted = self.conversation[:-keep_count]
        recent = self.conversation[-keep_count:]
        if not evicted:
            return False

        summary = ""
        try:
            prompt = CONVERSATION_SUMMARY_PROMPT.format(
                summary=self.conversation_summary or "(none)",
                turns=format_conversation(evicted, limit=None),
            )
            summary = chat.generate_text(
                prompt,
                model=CONVERSATION_MODEL,
                temperature=0.0,
                num_predict=CONVERSATION_SUMMARY_NUM_PREDICT,
                num_ctx=chat.ANSWER_NUM_CTX,
                stop=["</summary>"],
            )
        except Exception:
            # A summarization failure must never block the chat. The fallback
            # below keeps the questions and any existing summary.
            summary = ""
        summary = clean_conversation_summary(summary)
        if not summary:
            summary = fallback_conversation_summary(
                evicted, self.conversation_summary
            )
        self.conversation_summary = clamp_conversation_summary(summary)
        self.conversation = recent
        self.conversation_summary_turns += len(evicted)
        self.conversation_revision += 1
        return True

    def record_turn(
        self,
        question: str,
        resolved_question: str,
        answer: str,
        *,
        engine: str = "local",
        attempts: list[dict] | None = None,
    ) -> None:
        self.turn_seq += 1
        self.last_engine = str(engine or "local")
        self.topic = " ".join(
            str(resolved_question or question or "").split()
        )[:200]
        rewrite_meta = self.pending_rewrite or {}
        is_follow_up = bool(rewrite_meta.get("is_follow_up"))
        previous_topic_entity = self.topic_entity
        if is_follow_up and previous_topic_entity:
            topic_entity = previous_topic_entity
        else:
            topic_entity = derive_topic_entity(
                question, resolved_question, answer
            ) or previous_topic_entity
        self.topic_entity = topic_entity
        candidate_text = f"{question}\n{resolved_question}\n{str(answer or '')[:800]}"
        self.entities = merge_entity_list(
            self.entities, extract_entities(candidate_text)
        )
        self.constraints = merge_constraint_list(
            self.constraints, extract_constraints(question)
        )
        self.conversation.append(
            {
                "turn_id": self.turn_seq,
                "question": question,
                "resolved_question": resolved_question,
                "answer": answer,
                "engine": self.last_engine,
                "topic_entity": self.topic_entity,
                "attempts": list(attempts or []),
                "rewrite": dict(self.pending_rewrite or {}),
            }
        )
        self.pending_rewrite = None
        if len(self.conversation) > CONVERSATION_COMPACT_AFTER_TURNS:
            self.compact_conversation()
        self.conversation_revision += 1
        self._remember_engine_turn(self.last_engine)

    # ---- state -------------------------------------------------------
    def replace_chunks(
        self,
        chunks: list[chat.Chunk],
        article_path: str | None = None,
        article_title: str = "",
        article_structure: dict | None = None,
        article_iterative: bool = False,
    ) -> None:
        """Install a new knowledge scope and drop the current conversation.

        Switching transcripts or articles starts a fresh chain of questions.
        Passing an ``article_path`` enters article mode; every other caller
        leaves article mode.
        """
        self.chunks = chunks
        self.article_path = article_path
        self.article_title = article_title
        self.article_structure = article_structure
        self.article_iterative = bool(article_iterative and article_path)
        chat.clear_bm25_cache()
        self.reset_conversation()
        gc.collect()

    def use_scoped_corpus_mode(self) -> None:
        """Restrict this session to its own in-memory corpus.

        Isolated modal sessions (a learned news story, video, PDF book, or
        Project Gutenberg book) must not inherit the main chat's Online
        defaults. The Online paths short-circuit local retrieval, so a modal
        question such as "what is this about?" would otherwise be answered
        from the web instead of the opened source.
        """
        self.exa_mode = False
        self.research_with_news_mode = False

    @property
    def depth_label(self) -> str:
        if self.depth is None:
            return "auto"
        return str(self.depth)

    def snapshot(self, include_history: bool = False) -> dict:
        all_ids = {chunk.video_id for chunk in self.chunks}
        news_ids = {video_id for video_id in all_ids if NEWS_ID_PATTERN.fullmatch(video_id)}
        repo_ids = {video_id for video_id in all_ids if video_id.startswith("git_")}
        video_ids = all_ids - news_ids - repo_ids
        summary_tokens = (
            chat.estimate_tokens(self.conversation_summary)
            if self.conversation_summary
            else 0
        )
        recent_tokens = chat.estimate_tokens(
            format_conversation(self.conversation)
        )
        data = {
            "session_id": self.session_id,
            "transcript": self.transcript,
            "depth": self.depth,
            "depth_label": self.depth_label,
            "default_depth": chat.DEFAULT_DEPTH,
            "max_context_tokens": self.max_context_tokens,
            "context_tokens": int(
                (self.latest_benchmark or {}).get("context_tokens") or 0
            ),
            "progressive": self.progressive,
            "chunks": len(self.chunks),
            "videos": len(video_ids),
            "news": len(news_ids),
            "code_language": self.code_language or "",
            "scope": (
                "Online: Keenable web search"
                if self.exa_mode
                else (
                "code meditation (app/chat.html, app/chat_server.py, "
                "app/server_parts/*.py, chat.py)"
                if self.code_meditate_mode
                else (
                "local_llm_chat (local model, no retrieval)"
                if self.local_llm_chat_mode
                else (
                    f"git repository {self.git_repo_title or self.git_repo_url!r}"
                    if self.git_repo_url is not None
                    else (
                    f"news {self.news_id!r}"
                    if self.news_id is not None
                    else (
                        f"Kindle book {self.kindle_title or self.kindle_asin!r}"
                        if self.kindle_asin is not None
                        else (
                        f"PDF book {self.pdf_name!r}"
                        if self.pdf_name is not None
                        else (
                            f"article {self.article_path!r}"
                            if self.article_path is not None
                            else (
                                f"transcript {self.transcript!r}"
                                if self.transcript is not None
                                else "global corpus (all learned trunks)"
                            )
                        )
                        )
                    )
                    )
                )
                )
                )
            ),
            "kindle_asin": self.kindle_asin,
            "kindle_title": self.kindle_title,
            "pdf_name": self.pdf_name,
            "git_repo": self.git_repo_url,
            "git_repo_title": self.git_repo_title,
            "article": self.article_path,
            "article_title": self.article_title,
            "article_iterative": self.article_iterative,
            "article_sections": len(
                (self.article_structure or {}).get("sections", [])
            ),
            "models": {
                "chat": language_chat_model(self.code_language),
                "coding": language_coding_model(self.code_language),
                "line_explain": language_coding_model(self.code_language),
                "expansion": chat.EXPANSION_MODEL,
                "filter": chat.FILTER_MODEL,
                "translation": chat.TRANSLATION_MODEL,
                "translation_to_chinese": ANSWER_TRANSLATION_MODEL,
                "conversation": CONVERSATION_MODEL,
                "dict": chat.DICT_MODEL,
                "code_meditate": CODE_MEDITATE_MODEL,
                "local_llm_chat": LOCAL_LLM_CHAT_MODEL,
                "exa": EXA_ANSWER_MODEL,
            },
            "code_meditate_mode": self.code_meditate_mode,
            "code_meditate_chunks": len(self.code_meditate_chunks),
            "local_llm_chat_mode": self.local_llm_chat_mode,
            "local_llm_chat_model": LOCAL_LLM_CHAT_MODEL,
            "exa_mode": self.exa_mode,
            "benchmark_mode": self.benchmark_mode,
            "anthem_mode": self.anthem_mode,
            "anthem_has_context": bool(self.anthem_context),
            "united_healthcare_mode": self.united_healthcare_mode,
            "united_healthcare_has_context": bool(
                self.united_healthcare_context
            ),
            "research_with_news_mode": self.research_with_news_mode,
            "moonbit_mode": self.moonbit_mode,
            "sat_mode": self.sat_mode,
            "claude_university_mode": self.claude_university_mode,
            "english_words_to_learn": self.english_words_to_learn,
            "english_words_label": self.english_words_label,
            "has_answer": self.latest_answer is not None,
            "source_count": len(self.latest_sources),
            "history_count": len(self.history),
            "conversation_turns": len(self.conversation),
            "conversation_max_turns": CONVERSATION_MAX_TURNS,
            "conversation_summary_tokens": summary_tokens,
            "conversation_recent_tokens": recent_tokens,
            "conversation_context_tokens": summary_tokens + recent_tokens,
            "conversation_summary_turns": self.conversation_summary_turns,
            "conversation_turn_seq": self.turn_seq,
            "topic_entity": self.topic_entity,
            "last_engine": self.last_engine,
            "native_thread_ready": self.can_continue_native("google_ai_mode"),
            "route": dict(self.route),
            "conversation_compact_after_turns": CONVERSATION_COMPACT_AFTER_TURNS,
            "commands": [
                {"name": name, "description": description}
                for name, description in sorted(WEB_COMMANDS.items())
            ],
            "argument_commands": sorted(COMMAND_ARGUMENTS),
            "news_sources": [
                {"name": name, "label": label}
                for name, label in sorted(NEWS_SOURCES.items())
            ],
        }
        if include_history:
            data["history"] = self.history[-1000:]
            # The browser uses this to restore a tab's visible conversation
            # after a page reload. Per-turn SSE metadata never includes it.
            data["conversation"] = list(self.conversation)
            data["conversation_summary"] = self.conversation_summary
        return data

    def cache_key(
        self,
        question: str,
        answer_language: str | None,
        conversation_revision: int | None = None,
        language: str | None = None,
        coding_mode: bool = False,
        prompt_variant: str = "",
        memory_revision: int = 0,
    ) -> tuple:
        key = chat.make_cache_key(
            self.transcript,
            self.depth,
            self.max_context_tokens,
            answer_language,
            question,
            self.progressive,
        )
        if conversation_revision is not None:
            # Context-dependent questions must not hit an answer cached for a
            # different "he", "that book", etc.
            key += (conversation_revision,)
        if memory_revision:
            # The running summary is part of the answer prompt. Invalidate a
            # cached answer when compaction changes that memory block.
            key += ("conversation-memory", memory_revision)
        if self.article_path is not None:
            # Article answers depend on the section map and route, not only on
            # the scope that happened to be active when /article was entered.
            key += (
                "article",
                self.article_path,
                (self.article_structure or {}).get("video_id", ""),
                self.article_iterative,
            )
        if self.news_id is not None:
            key += ("news", self.news_id)
        if coding_mode:
            # The coding model and prompt differ from the regular RAG answer.
            key += ("coding", language_coding_model(language))
        else:
            # The model differs when a documentation-backed language is
            # active.
            key += ("model", language_chat_model(language))
        if prompt_variant:
            # Documentation-first answers use the official docs as prompt
            # context, so they must not reuse a plain coding-mode answer.
            key += (prompt_variant,)
        return key


# Cross-component imports are placed after the definitions so a
# feature module can depend on another feature module safely.
from .command_config import COMMAND_ARGUMENTS
from .code_meditate import CODE_MEDITATE_MODEL
from .exa import EXA_ANSWER_MODEL
from .config import CONVERSATION_COMPACT_AFTER_TURNS, CONVERSATION_MAX_TURNS, CONVERSATION_MODEL, CONVERSATION_RECENT_TURNS_AFTER_COMPACT, CONVERSATION_SUMMARY_NUM_PREDICT
from .conversation import CONVERSATION_SUMMARY_PROMPT, ConversationResolution, clamp_conversation_summary, clean_conversation_summary, conversation_overlap_ratio, derive_topic_entity, extract_constraints, extract_entities, fallback_conversation_summary, format_conversation, merge_constraint_list, merge_entity_list, normalize_question_for_comparison, question_needs_context, rewrite_follow_up
from .core import WEB_COMMANDS
from .english_corner import ENGLISH_CORNER_DEFAULT_RANGE, _load_english_corner_settings
from .news_research import NEWS_SOURCES
from .programming import language_chat_model, language_coding_model
from .retrieval import NEWS_ID_PATTERN, load_all_chunks_captured
from .translation import ANSWER_TRANSLATION_MODEL

"""Direct local-model answers for the /local_llm_chat command.

prompts/local_llm_chat.prompt: every question gets one answer, produced
directly by the local chat model from its own knowledge. There is no
retrieval over books, articles, or any other corpus.
"""

from __future__ import annotations

from .core import *

LOCAL_LLM_CHAT_MODEL = chat.SIMPLE_ANSWER_MODEL
local_llm_chat_model = LOCAL_LLM_CHAT_MODEL

# prompts/local_llm_chat.prompt task.chat_not_working: a local answer must
# always finish. Without a deadline a model that keeps reasoning without
# emitting answer tokens can leave the browser on "thinking..." forever.
LOCAL_LLM_CHAT_DEADLINE_SECONDS = 180

# Automatic related-video lookup is optional decoration, not part of the
# answer. Keep its live search short so it can never hold the chat request
# open for the full YouTube-search timeout.
RELATED_VIDEO_TIMEOUT_SECONDS = 40

# prompts/local_llm_chat.prompt task.small_rolling_context: every question
# keeps the last 400 words spoken before it as rolling context, so follow-up
# questions and references stay coherent without any retrieval.
ROLLING_CONTEXT_WORDS = 400
ROLLING_CONTEXT_PROMPT = """Answer the question below directly and concisely from your own knowledge.
Use the rolling conversation context only to understand references, follow-up
questions, and the user's constraints. Do not mention retrieval context,
chunks, documents, or a knowledge base. Reply in the same language as the
question. If you do not know the answer, say so plainly instead of inventing
facts.

<rolling_context>
{context}
</rolling_context>

<question>
{question}
</question>

### RESPONSE:"""


def last_words(text: str, limit: int = ROLLING_CONTEXT_WORDS) -> str:
    """Keep only the last ``limit`` whitespace-separated words of ``text``."""
    words = str(text or "").split()
    if len(words) > limit:
        words = words[-limit:]
    return " ".join(words)


def build_rolling_context(
    conversation: list[dict],
    summary: str = "",
    limit: int = ROLLING_CONTEXT_WORDS,
) -> str:
    """Render the last ``limit`` words spoken before the current question."""
    lines: list[str] = []
    summary_text = " ".join(str(summary or "").split())
    if summary_text:
        lines.append(f"Earlier context: {summary_text}")
    for turn in conversation or []:
        asked = " ".join(str(turn.get("question") or "").split())
        answer = " ".join(str(turn.get("answer") or "").split())
        if asked:
            lines.append(f"User: {asked}")
        if answer:
            lines.append(f"Assistant: {answer}")
    return last_words("\n".join(lines), limit)


def answer_direct(
    question: str,
    emit: Callable[[str], None],
    context: str = "",
    deadline_seconds: float | None = LOCAL_LLM_CHAT_DEADLINE_SECONDS,
) -> str:
    """Answer from the local model's own knowledge, with no retrieval."""
    context = str(context or "").strip()
    if context:
        return chat.stream_answer(
            ROLLING_CONTEXT_PROMPT.format(
                context=context,
                question=question.strip(),
            ),
            model=LOCAL_LLM_CHAT_MODEL,
            emit=emit,
            deadline_seconds=deadline_seconds,
        )
    prompt = chat.SIMPLE_ANSWER_PROMPT.format(question=question.strip())
    return chat.stream_answer(
        prompt,
        model=LOCAL_LLM_CHAT_MODEL,
        emit=emit,
        deadline_seconds=deadline_seconds,
    )

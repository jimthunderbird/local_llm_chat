"""Direct local-model answers for the /local_llm_chat command.

prompts/local_llm_chat.prompt: every question gets one answer, produced
directly by the local chat model from its own knowledge. There is no
retrieval over books, articles, or any other corpus.
"""

from __future__ import annotations

from .core import *

LOCAL_LLM_CHAT_MODEL = chat.SIMPLE_ANSWER_MODEL
local_llm_chat_model = LOCAL_LLM_CHAT_MODEL


def answer_direct(question: str, emit: Callable[[str], None]) -> str:
    """Answer from the local model's own knowledge, with no retrieval."""
    return chat.answer_simple_question(
        question,
        model=LOCAL_LLM_CHAT_MODEL,
        emit=emit,
    )

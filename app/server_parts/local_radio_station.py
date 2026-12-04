"""/local_radio_station planning and prompt constants."""

from __future__ import annotations

from .core import *

# /local_radio_station searches Google News for a topic, keeps the top five
# stories, and turns their article bodies into a single spoken radio bulletin.
# The browser starts reading as soon as roughly twenty words have streamed and
# alternates between a male and a female voice while the rest keeps arriving.
LOCAL_RADIO_STATION_LIMIT = 5

LOCAL_RADIO_STATION_WORDS = 400

LOCAL_RADIO_STATION_MODEL = os.environ.get(
    "OLLAMA_LOCAL_RADIO_MODEL", chat.ANSWER_MODEL
)

LOCAL_RADIO_STATION_SOURCE_CHARS = 24_000

LOCAL_RADIO_STATION_NUM_PREDICT = 1_200

LOCAL_RADIO_STATION_NUM_CTX = chat.ANSWER_NUM_CTX

LOCAL_RADIO_STATION_PROMPT = """You are writing a spoken radio news bulletin
about {topic}.

Below is the source material: up to five current news stories with their
title, source, summary, and full article paragraphs.

Write one continuous radio bulletin of at least {words} words (between 400
and 430 words). It will be read aloud by two alternating announcers, so it
must sound natural when spoken.

Rules (follow them exactly):
- Cover every story in the source material, in order, and never invent facts
  that are absent from the source.
- Write only the words to be spoken. Do not include a title, headings,
  bullet points, markdown, speaker labels, stage directions, timestamps, or
  sound-effect notes.
- Use complete, clear sentences and short paragraphs.
- Open with a brief welcome that names the topic and close with a short
  sign-off.
- Use this word budget: a short welcome of about 25 words, then one
  paragraph of about 75 words for each of the five stories, then a sign-off
  of about 25 words. This produces roughly 425 words.
- Do not stop before the sign-off and do not write fewer than 400 words.

Source material:
{source}

Radio bulletin:
"""

"""/local_radio_station planning and prompt constants."""

from __future__ import annotations

from .core import *

# /local_radio_station has two modes:
# - with a topic: search Google News, keep the top two stories, and summarize
#   them into one 400-word bulletin;
# - without a topic (rundown mode): read the top three stories from each of
#   CNN, KQED, KrASIA, TechCrunch, WCCFtech, and Yahoo Finance, channel by
#   channel. The next channel is fetched while the current channel's
#   150-word summaries are being prepared and played.
# Both modes use three male KCBS-style voices (an energetic host, a more
# senior David Letterman-like host, and a charming Frank Abagnale Jr-like
# host) and sentence-aligned playback. Rundown mode gives each entire story
# summary to one host and rotates through the three hosts between summaries.
LOCAL_RADIO_STATION_LIMIT = 2

LOCAL_RADIO_NEWS_CHANNELS = (
    "cnn",
    "kqed",
    "krasia",
    "techcrunch",
    "wccftech",
    "yahoo_finance",
)

LOCAL_RADIO_CHANNEL_LIMIT = 3

LOCAL_RADIO_CHANNEL_LABELS = {
    "cnn": "CNN",
    "kqed": "KQED",
    "krasia": "KrASIA",
    "techcrunch": "TechCrunch",
    "wccftech": "WCCFtech",
    "yahoo_finance": "Yahoo Finance",
}

LOCAL_RADIO_CNN_WORDS = 150

LOCAL_RADIO_CNN_NUM_PREDICT = 500

LOCAL_RADIO_STATION_WORDS = 400

LOCAL_RADIO_STATION_MODEL = os.environ.get(
    "OLLAMA_LOCAL_RADIO_MODEL", chat.ANSWER_MODEL
)

LOCAL_RADIO_STATION_SOURCE_CHARS = 24_000

LOCAL_RADIO_STATION_NUM_PREDICT = 1_200

LOCAL_RADIO_STATION_NUM_CTX = chat.ANSWER_NUM_CTX

LOCAL_RADIO_STATION_PROMPT = """You are writing a spoken radio news bulletin
about {topic}.

Below is the source material: up to two current news stories with their
title, source, summary, and full article paragraphs.

Write one continuous radio bulletin of at least {words} words (between 400
and 430 words). It will be read aloud by a professional news host in the
brisk, energetic style of a KCBS talk-show and traffic-news team, with a
slightly excited and upbeat tone. Write the words without speaker labels.
Use short, punchy sentences that sound natural at a fast pace.

Rules (follow them exactly):
- Cover every story in the source material, in order, and never invent facts
  that are absent from the source.
- Write only the words to be spoken. Do not include a title, headings,
  bullet points, markdown, speaker labels, stage directions, timestamps, or
  sound-effect notes.
- Use complete, clear sentences and short paragraphs made of ordinary
  English words (avoid URLs, symbols, and all-caps abbreviations).
- Keep the delivery lively, urgent, and a little excited, like a fast
  talk-show and traffic report, but never sacrifice clarity.
- Open with a brief welcome that names the topic and close with a short
  sign-off.
- Use this word budget: a welcome of 25-30 words, then one paragraph of
  about 170-180 words for each of the two stories, then a sign-off of 25-30
  words. This produces about 400 words.
- Length is a hard requirement. Before finishing, count the words. If the
  bulletin is below 400 words, add more detail from the source until it
  reaches at least 400 words. Do not stop before the sign-off.

Source material:
{source}

Radio bulletin:
"""

LOCAL_RADIO_CNN_PROMPT = """You are writing one spoken news summary for a
fast KCBS-style radio news team with three male hosts: an energetic host, a
more senior host with a mature David Letterman-like voice, and a charming,
smooth-talking host in the style of Frank Abagnale Jr.

This is story {index} of {total} from {channel}. Headline: {title}

Below is the source material for this story.

{source}

Write one continuous spoken summary of about {words} words (between 140 and
170 words). It will be read aloud by one of the three hosts in the brisk,
energetic, upbeat and slightly excited style of a KCBS talk-show and
traffic-news team. Write the words without speaker labels.

Rules (follow them exactly):
- Cover only this story and never invent facts that are absent from the
  source.
- If this is story 1, open with a short welcome that names the broadcast.
  Otherwise open with a brief natural handoff such as “Next up” or
  “Meanwhile”. Do not say “story {index}” or read the headline as a title.
- If this is the last story, end with a short sign-off. Otherwise end in a
  way that leads naturally into the next story.
- Write only the words to be spoken. Do not include a title, headings,
  bullet points, markdown, speaker labels, stage directions, timestamps, or
  sound-effect notes.
- Use short, punchy sentences and ordinary English words (avoid URLs,
  symbols, and all-caps abbreviations).
- Keep the delivery lively, urgent, a little excited, and clear.
- Target 150 words and do not exceed 170 words.

Spoken summary:
"""

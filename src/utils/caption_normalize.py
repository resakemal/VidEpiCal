"""
caption_normalize.py
======================
Shared format-normalization step applied to raw VLM captions before PIU
extraction (run_piu_extraction.py) or any text analysis. Both consuming
scripts import this module so normalization happens exactly once, in one
place, with one definition of "clean prose" -- avoiding the two scripts
silently disagreeing about what counts as formatting noise vs. content.

Why this exists: raw captions from different VLMs use different formatting
conventions that carry no descriptive content but do affect naive text
metrics. Gemini 3.5 Flash often emits markdown headers, bullet lists, and
inline timestamps ("**00:00 - 00:06**: ..."); Qwen3-VL-32B emits plain
prose with no timestamps. Left raw, this means:
    - Description Length is inflated for Gemini by timestamp tokens and
      markdown syntax that carry no descriptive content.
    - Sentence segmentation differs by each model's native formatting
      rather than a single consistent rule.
    - Sequenced-PIU ordinal ranks are easier to anchor for Gemini (explicit
      timestamps) than Qwen (implicit narration order only) unless both
      are first reduced to the same plain-prose substrate.

Normalization is deliberately MECHANICAL ONLY -- regex/parser-based, never
an LLM rewrite. An LLM "cleanup" pass could silently add, drop, or reword
claims, which would corrupt the exact propositional content the rest of
the pipeline is trying to measure. If it can't be done with a deterministic
rule, it doesn't belong in this module.

Pipeline position:
    raw VLM caption -> normalize_caption() -> plain-prose caption
                                            -> extracted_timestamps (metadata)
                     -> [PIU extraction / text analysis happens on the
                        plain-prose caption; extracted_timestamps is
                        carried alongside for ordinal-anchor use, not
                        deleted]
"""

import re
from dataclasses import dataclass, field


@dataclass
class NormalizedCaption:
    text: str                      # plain-prose caption, ready for extraction/analysis
    timestamps: list = field(default_factory=list)  # [{"start": "00:00", "end": "00:06", "char_offset": int}, ...]
    had_markdown: bool = False     # True if any markdown structure was stripped
    had_timestamps: bool = False   # True if any timestamp markers were found


# Matches "00:00 - 00:06", "00:00-00:06", "00:00:00 - 00:01:30", with
# optional surrounding markdown bold/asterisks, optionally followed by a
# colon. Captures start/end groups separately.
#
# KNOWN LIMITATION: only matches hyphen/en-dash/em-dash separated ranges
# ("00:00 - 00:06" or "00:00\u201300:06"), not prose-phrased ranges
# ("from 00:05 to 00:10"). Verified against all 200 real pilot captions
# (gemini_3.5_flash, qwen3_vl_32b): both models consistently use the
# dash style when they emit timestamps at all, so this has not caused a
# missed match in practice -- but if a future model phrases ranges with
# "to", this regex will not catch it and timestamps will pass through as
# inline text rather than being extracted to metadata.
_TIMESTAMP_RE = re.compile(
    r"\*{0,2}\(?\b(\d{1,2}:\d{2}(?::\d{2})?)\b\s*[-\u2013\u2014]\s*"
    r"\b(\d{1,2}:\d{2}(?::\d{2})?)\b\)?\*{0,2}:?\s*"
)

# Markdown header lines: "### Header" or "## Header" etc.
_MD_HEADER_RE = re.compile(r"^#{1,6}\s*", re.MULTILINE)

# Markdown bullet/list markers at start of line: "- ", "* ", "+ ", "1. "
_MD_BULLET_RE = re.compile(r"^\s*([-*+]|\d+\.)\s+", re.MULTILINE)

# Bold/italic markers: **text**, *text*, __text__, _text_
# Strip the markers but keep the enclosed text.
_MD_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_MD_ITALIC_AST_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
_MD_BOLD_UNDERSCORE_RE = re.compile(r"__(.+?)__")
_MD_ITALIC_UNDERSCORE_RE = re.compile(r"(?<!_)_(?!_)(.+?)(?<!_)_(?!_)")

# Collapse 2+ blank lines and trailing/leading whitespace per line.
_MULTI_BLANK_RE = re.compile(r"\n\s*\n+")
_TRAILING_WS_RE = re.compile(r"[ \t]+$", re.MULTILINE)


def normalize_caption(raw: str) -> NormalizedCaption:
    """Strip markdown structure and extract timestamps from a raw VLM
    caption, returning plain prose plus structured timestamp metadata.

    Order of operations matters:
      1. Extract timestamps first (while line structure is still intact,
         so we can record an approximate char_offset into the *original*
         text for later ordinal-anchor use).
      2. Strip markdown headers/bullets (line-level structure).
      3. Strip bold/italic markers (inline structure), keeping inner text.
      4. Collapse whitespace left behind by the above.
    """
    had_timestamps = False
    timestamps = []

    def _capture_timestamp(m: re.Match) -> str:
        nonlocal had_timestamps
        had_timestamps = True
        timestamps.append({
            "start": m.group(1),
            "end": m.group(2),
            "char_offset": m.start(),
        })
        return ""  # remove the timestamp marker from the prose entirely

    text = _TIMESTAMP_RE.sub(_capture_timestamp, raw)

    had_markdown = bool(_MD_HEADER_RE.search(text) or _MD_BULLET_RE.search(text)
                         or _MD_BOLD_RE.search(text) or _MD_BOLD_UNDERSCORE_RE.search(text))

    text = _MD_HEADER_RE.sub("", text)
    text = _MD_BULLET_RE.sub("", text)
    text = _MD_BOLD_RE.sub(r"\1", text)
    text = _MD_BOLD_UNDERSCORE_RE.sub(r"\1", text)
    # Italics are applied after bold so we don't misinterpret ** as nested *.
    text = _MD_ITALIC_AST_RE.sub(r"\1", text)
    text = _MD_ITALIC_UNDERSCORE_RE.sub(r"\1", text)

    text = _TRAILING_WS_RE.sub("", text)
    text = _MULTI_BLANK_RE.sub("\n\n", text)
    text = text.strip()

    return NormalizedCaption(
        text=text,
        timestamps=timestamps,
        had_markdown=had_markdown,
        had_timestamps=had_timestamps,
    )

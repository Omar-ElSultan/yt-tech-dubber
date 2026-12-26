"""Deterministic plain-text sanitizer ensuring zero Markdown characters reach TTS."""

from __future__ import annotations

import re

_CODE_FENCE_RE = re.compile(r"```[A-Za-z0-9_+-]*\s*")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_BLOCKQUOTE_RE = re.compile(r"^\s*>\s?", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*(?:[-*+•▪◦]+)\s+", re.MULTILINE)
_HORIZONTAL_RULE_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$", re.MULTILINE)
_BOLD_UNDERSCORE_RE = re.compile(r"(?<!\w)__(.+?)__(?!\w)")
_ITALIC_UNDERSCORE_RE = re.compile(r"(?<!\w)_([^_\n]+)_(?!\w)")
_HYPHEN_SEPARATOR_RE = re.compile(r"\s+-\s+")
_FORBIDDEN_CHARS_RE = re.compile(r"[*#`~>]")


def sanitize_for_tts(text: str) -> str:
    """Strip Markdown formatting while preserving English technical terms and Arabic punctuation."""
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove fenced code block delimiters and horizontal rules
    cleaned = _CODE_FENCE_RE.sub("", cleaned)
    cleaned = _HORIZONTAL_RULE_RE.sub("", cleaned)

    # Replace Markdown links [label](url) -> label
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)

    # Unwrap inline backticks while preserving the technical identifier inside
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)

    # Strip line-leading headings, blockquotes, and bullet list symbols
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _BLOCKQUOTE_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)

    # Strip underscore emphasis without touching snake_case identifiers
    cleaned = _BOLD_UNDERSCORE_RE.sub(r"\1", cleaned)
    cleaned = _ITALIC_UNDERSCORE_RE.sub(r"\1", cleaned)

    # Replace spaced hyphen separators with natural Arabic comma pause
    cleaned = _HYPHEN_SEPARATOR_RE.sub("، ", cleaned)

    # Remove any leftover forbidden Markdown characters
    cleaned = _FORBIDDEN_CHARS_RE.sub("", cleaned)
    cleaned = cleaned.replace("[", "").replace("]", "")

    # Normalize lines and spacing while preserving clean paragraph breaks
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    paragraphs: list[str] = []
    for line in lines:
        if line:
            paragraphs.append(line)

    return "\n\n".join(paragraphs).strip()

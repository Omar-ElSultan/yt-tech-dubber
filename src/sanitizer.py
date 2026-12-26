"""Deterministic plain-text sanitizer ensuring zero Markdown characters reach TTS."""

from __future__ import annotations

import re

# Strip any reasoning model <think>...</think> blocks before TTS
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

# Line-anchored code fences only (so inline ```MCP``` keeps MCP intact)
_FENCED_BLOCK_LINE_RE = re.compile(r"^\s*```[A-Za-z0-9_+-]*\s*$", re.MULTILINE)
_INLINE_TRIPLE_BACKTICK_RE = re.compile(r"```([^`\n]+)```")
_INLINE_CODE_RE = re.compile(r"`([^`\n]*)`")

# Markdown images & links (handles one level of balanced parentheses in URLs like RAG_(AI))
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\((?:[^()\s]+|\([^)]*\))*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:[^()\s]+|\([^)]*\))*\)")

_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_BLOCKQUOTE_RE = re.compile(r"^\s*>\s?", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*(?:[-*+•▪◦]+)\s+", re.MULTILINE)
_HORIZONTAL_RULE_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$", re.MULTILINE)
_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$", re.MULTILINE)

# Bold/italic underscore markers that NEVER touch Python dunders (__init__) or internal snake_case
# Match __text__ only when inner text contains spaces or non-ASCII (not a single ASCII identifier like __init__)
_BOLD_UNDERSCORE_RE = re.compile(r"(?<!\w)__(?![A-Za-z0-9]+__(?!\w))([^_\n]+(?:_[^_\n]+)*)__(?!\w)")
# Match _text_ when bounded by non-word boundaries, allowing internal single underscores like _fine_tuning_job_
_ITALIC_UNDERSCORE_RE = re.compile(r"(?<!\w)_([^_\s\n](?:[^\n]*?[^_\s\n])?)_(?!\w)")

_HYPHEN_SEPARATOR_RE = re.compile(r"\s+-{1,2}\s+")
_FORBIDDEN_CHARS_RE = re.compile(r"[*#`~>]")
# Strip stray CJK/Japanese/Cyrillic hallucinations from multilingual free LLMs
_FOREIGN_SCRIPT_RE = re.compile(r"[\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff]+")


def _clean_table_row(line: str) -> str:
    stripped = line.strip()
    if "|" not in stripped:
        return line
    cells = [cell.strip() for cell in stripped.strip("|").split("|")]
    cells = [cell for cell in cells if cell]
    return "، ".join(cells)


def sanitize_for_tts(text: str) -> str:
    """Strip Markdown formatting while preserving English technical terms and Arabic punctuation."""
    if not text:
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _THINK_BLOCK_RE.sub("", cleaned)

    # 1. Strip line-anchored fenced code delimiters and horizontal rules / table separators
    cleaned = _FENCED_BLOCK_LINE_RE.sub("", cleaned)
    cleaned = _HORIZONTAL_RULE_RE.sub("", cleaned)
    cleaned = _TABLE_SEPARATOR_RE.sub("", cleaned)

    # 2. Unwrap inline triple/single backticks while preserving inner technical identifiers
    cleaned = _INLINE_TRIPLE_BACKTICK_RE.sub(r"\1", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)

    # 3. Replace Markdown images & links (images first so '!' is consumed cleanly)
    cleaned = _MD_IMAGE_RE.sub(r"\1", cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)

    # 4. Strip line-leading headings, blockquotes, and bullet list prefixes
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _BLOCKQUOTE_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)

    # 5. Strip underscore bold/italic while preserving Python dunders (__init__) and snake_case
    cleaned = _BOLD_UNDERSCORE_RE.sub(r"\1", cleaned)
    cleaned = _ITALIC_UNDERSCORE_RE.sub(r"\1", cleaned)

    # 6. Convert spaced hyphen / double-hyphen separators into natural Arabic comma pauses
    cleaned = _HYPHEN_SEPARATOR_RE.sub("، ", cleaned)

    # 7. Strip any residual forbidden Markdown symbols, brackets, and stray CJK/Cyrillic leaks
    cleaned = _FORBIDDEN_CHARS_RE.sub("", cleaned)
    cleaned = _FOREIGN_SCRIPT_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("[", "").replace("]", "")

    # 8. Convert remaining pipe-delimited Markdown table rows and normalize whitespace
    paragraphs: list[str] = []
    for raw_line in cleaned.split("\n"):
        line = _clean_table_row(raw_line)
        line = re.sub(r"[ \t]+", " ", line).strip()
        if line:
            paragraphs.append(line)

    return "\n\n".join(paragraphs).strip()

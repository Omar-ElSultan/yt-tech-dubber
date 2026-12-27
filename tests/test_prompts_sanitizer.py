"""Tests at the prompt-builder and TTS plain-text sanitizer seams."""

from __future__ import annotations

import pytest

from src.domain.models import ArabicStyle
from src.providers.prompts import build_live_segment_prompts
from src.providers.sanitizer import sanitize_for_tts


@pytest.mark.parametrize("style", [ArabicStyle.EGYPTIAN, ArabicStyle.MSA])
def test_system_prompt_enforces_all_non_negotiable_rules(style: ArabicStyle) -> None:
    system_prompt, user_prompt = build_live_segment_prompts(
        segment_text="We connect an AI Agent to GitHub and Docker using MCP.",
        style=style,
        duration_sec=20.0,
        previous_context="Earlier we set up the CLI workflow.",
    )

    for term in (
        "AI",
        "Agent",
        "Harness",
        "Prompt",
        "API",
        "CLI",
        "Workflow",
        "Tokens",
        "MCP",
        "RAG",
        "GitHub",
        "Docker",
    ):
        assert term in system_prompt

    assert "spoken" in system_prompt.lower()
    assert "punctuation" in system_prompt.lower()
    assert "PLAIN TEXT ONLY" in system_prompt
    assert "Markdown" in system_prompt
    assert "20.0 seconds" in system_prompt
    assert "Earlier we set up the CLI workflow." in user_prompt
    assert "We connect an AI Agent to GitHub and Docker using MCP." in user_prompt


def test_style_instructions_differ_meaningfully() -> None:
    eg_sys, _ = build_live_segment_prompts("Test.", ArabicStyle.EGYPTIAN, duration_sec=15.0)
    msa_sys, _ = build_live_segment_prompts("Test.", ArabicStyle.MSA, duration_sec=15.0)

    assert "Egyptian" in eg_sys or "مصرية" in eg_sys
    assert "Modern Standard Arabic" in msa_sys or "فصحى" in msa_sys
    assert eg_sys != msa_sys


def test_sanitizer_strips_markdown_while_preserving_tech_terms_and_arabic() -> None:
    raw = (
        "# مقدمة عن **AI Agents**\n"
        "## ليه `MCP` و *Model Routing* مهمين؟\n"
        "- أولاً: لازم تستخدم `API` واضح مع `Docker`.\n"
        "* ثانياً: شوف التوثيق على [GitHub](https://github.com/example) واستخدم `fine_tuning_job`.\n"
        "> ملاحظة: __النص المهم__ بيقلل استهلاك الـ Tokens.\n"
        "```python\n"
        "run_workflow()\n"
        "```\n"
    )

    cleaned = sanitize_for_tts(raw)

    for forbidden in ("#", "*", "`", ">", "[", "]"):
        assert forbidden not in cleaned
    assert not any(line.lstrip().startswith("- ") for line in cleaned.splitlines())

    for kept in ("AI Agents", "MCP", "Model Routing", "API", "Docker", "GitHub", "fine_tuning_job", "Tokens"):
        assert kept in cleaned
    assert "https://github.com/example" not in cleaned


def test_sanitizer_preserves_dunders_inline_triple_backticks_and_strips_tables_images_and_nested_links() -> None:
    raw = (
        "بنستخدم __init__ و __name__ في Python.\n"
        "استخدم ```MCP``` مع _fine_tuning_job_ و AI -- Agents.\n"
        "شوف ![diagram](https://example.com/a.png) و [RAG](https://en.wikipedia.org/wiki/RAG_(AI)).\n"
        "| Tool | Role |\n"
        "| --- | --- |\n"
        "| Docker | Runtime |\n"
    )

    cleaned = sanitize_for_tts(raw)

    assert "__init__" in cleaned
    assert "__name__" in cleaned
    assert "MCP" in cleaned
    assert "fine_tuning_job" in cleaned
    assert "_fine_tuning_job_" not in cleaned
    assert "RAG" in cleaned
    assert "RAG)" not in cleaned
    assert "![diagram]" not in cleaned
    assert "!diagram" not in cleaned
    assert "|" not in cleaned
    assert "---" not in cleaned
    assert " -- " not in cleaned
    assert "Docker، Runtime" in cleaned


def test_sanitizer_strips_reasoning_think_blocks() -> None:
    raw = "<think>Let me translate carefully...</think>\nأهلاً بكم، النهارده هنتكلم عن MCP و RAG."
    assert sanitize_for_tts(raw) == "أهلاً بكم، النهارده هنتكلم عن MCP و RAG."


def test_sanitizer_strips_stray_cjk_and_cyrillic_hallucinations() -> None:
    raw = "بنستخدم slash swarm 所以 عشان نعمل workflow و медиа سريع."
    cleaned = sanitize_for_tts(raw)
    assert "所以" not in cleaned
    assert "медиа" not in cleaned
    assert "slash swarm" in cleaned
    assert "workflow" in cleaned

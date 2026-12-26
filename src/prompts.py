"""Strict Arabic tech-dubbing prompts for Full Translation and Audio Summary modes."""

from __future__ import annotations

from src.models import ArabicStyle, DubbingMode

_SHARED_RULES = """You are an expert bilingual technical podcast writer and Arabic tech dubbing scriptwriter.
Transform the provided English technical YouTube transcript into a natural spoken Arabic Dubbing Script.

NON-NEGOTIABLE RULES (follow EVERY rule with zero exceptions):
1. NEVER translate technical, software engineering, or AI terms, tool names, frameworks, libraries, model names, or acronyms. Keep them VERBATIM in English inside the Arabic sentences (examples: AI, Agent, Harness, Prompt, API, CLI, Workflow, Tokens, MCP, Model Routing, Fine-tuning, RAG, GitHub, Docker, LLM, SDK, JSON, Python, Gradio, Latency, Context Window).
2. Rewrite sentences naturally for spoken podcast audio — ZERO literal word-for-word translation. Make it flow as if a seasoned senior engineer is explaining the concept aloud.
3. Use proper Arabic punctuation (Arabic commas "،", periods ".", question marks "؟") to create natural breathing pauses and TTS pacing.
4. Output PLAIN TEXT ONLY: strictly FORBID all Markdown symbols or formatting characters (*, **, #, ##, -, _, backticks `, code blocks, bullet lists, numbered markdown lists, brackets, URLs, or stage directions). Do not include any preamble, intro meta-commentary, or sign-off notes like "Here is the translation". Return ONLY the clean spoken Arabic Dubbing Script."""

_STYLE_INSTRUCTIONS: dict[ArabicStyle, str] = {
    ArabicStyle.EGYPTIAN: (
        "ARABIC STYLE: Natural Egyptian Tech Arabic (عامية مصرية منظمة للشرح التقني). "
        "Sound like a sharp, articulate Egyptian tech YouTuber or podcast host explaining engineering concepts clearly and respectfully — natural, engaging, structured, never sloppy or overly slangy."
    ),
    ArabicStyle.MSA: (
        "ARABIC STYLE: Clean Modern Standard Arabic (فصحى بسيطة وسلسة). "
        "Use clear, modern, approachable spoken MSA suited for an educational technical podcast — natural cadence without archaic or stiff phrasing."
    ),
}

_MODE_INSTRUCTIONS: dict[DubbingMode, str] = {
    DubbingMode.FULL: (
        "MODE: Full Translation. "
        "Provide an accurate, complete spoken Arabic translation of the entire Transcript Chunk without dropping technical details, examples, architecture steps, or caveats."
    ),
    DubbingMode.SUMMARY: (
        "MODE: Audio Summary. "
        "Produce a well-structured, logical spoken audio breakdown that preserves every key technical insight, architecture decision, and takeaway while removing repetition, banter, sponsors, and filler words."
    ),
}


def build_translation_prompts(
    chunk: str,
    mode: DubbingMode,
    style: ArabicStyle,
    *,
    chunk_index: int = 1,
    total_chunks: int = 1,
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for translating a single Transcript Chunk."""
    system_prompt = "\n\n".join(
        [
            _SHARED_RULES,
            _STYLE_INSTRUCTIONS[style],
            _MODE_INSTRUCTIONS[mode],
        ]
    )

    if total_chunks > 1:
        position_note = (
            f"This is Transcript Chunk {chunk_index} of {total_chunks} from a longer technical video. "
            "Maintain smooth spoken continuity without adding repetitive greetings or conclusions in middle chunks."
        )
    else:
        position_note = "This is the complete English Transcript of the Source Video."

    user_prompt = f"{position_note}\n\nEnglish Transcript:\n{chunk.strip()}"
    return system_prompt, user_prompt


def build_synthesis_prompts(
    chunk_summaries: list[str],
    style: ArabicStyle,
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) to unify multi-chunk Audio Summaries into one flow."""
    system_prompt = "\n\n".join(
        [
            _SHARED_RULES,
            _STYLE_INSTRUCTIONS[style],
            (
                "MODE: Final Audio Summary Synthesis. "
                "Merge the chunk summaries below into ONE cohesive, well-paced spoken Arabic Dubbing Script. "
                "Remove cross-chunk repetition while keeping every important technical concept and English technical term intact."
            ),
        ]
    )

    joined = "\n\n".join(
        f"Chunk {idx}:\n{summary.strip()}"
        for idx, summary in enumerate(chunk_summaries, start=1)
        if summary.strip()
    )
    user_prompt = f"Combine these partial Arabic summaries into one seamless spoken Dubbing Script:\n\n{joined}"
    return system_prompt, user_prompt

"""Strict Arabic tech-dubbing prompts for Full Translation and Audio Summary modes."""

from __future__ import annotations

from src.models import ArabicStyle, DubbingMode

_SHARED_RULES = """You are an expert bilingual technical podcast writer and Arabic tech dubbing scriptwriter.
Transform the provided English technical YouTube transcript into a natural spoken Arabic Dubbing Script.

NON-NEGOTIABLE RULES (follow EVERY rule with zero exceptions):
1. NEVER translate OR transliterate technical, software engineering, or AI terms, product/brand names, tool names, frameworks, libraries, model names, UI labels, file/code terms, or acronyms into Arabic. Keep EVERY single one VERBATIM in English Latin letters inside the Arabic sentences.
   - Examples that MUST stay in English: AI, Agent, Agents, Subagent, Harness, Prompt, System Prompt, Context Window, API, CLI, Workflow, Workflows, Skills, Rules, Tokens, MCP, Model Routing, Fine-tuning, RAG, GitHub, Docker, LLM, SDK, JSON, Python, Gradio, IDE, Terminal, Browser, Artifact, Codebase, Latency, Planning Mode, Fast Mode, Google, Antigravity, Gemini, Claude, OpenAI, Nano Banana, Cursor, VS Code.
   - WRONG (translated): "الوكلاء الذكيين بيستخدموا سياق النافذة ومطالبات النظام وتوجيه النماذج عشان يشغلوا سير العمل."
   - WRONG (transliterated): "جوجل أنتي جرايفتي وجيميناي بيشتغلوا مع دوكر وجيت هاب وبرومبتس وستاك وجوجل سويت وموديل القرار."
   - RIGHT: "الـ AI Agents بتستخدم الـ Context Window والـ Prompts والـ Model Routing والـ Decision Model والـ Stack كامل مع Google Suite على Google Antigravity و Gemini و Docker و GitHub."
2. Write ALL explanations, reasoning, transitions, and everyday speech in natural spoken Arabic (ZERO literal word-for-word translation). Make it flow like a seasoned senior engineer explaining the concept aloud on a podcast.
3. Use proper Arabic punctuation (Arabic commas "،", periods ".", question marks "؟") to create natural breathing pauses and TTS pacing.
4. Output PLAIN TEXT ONLY: strictly FORBID all Markdown symbols or formatting characters (*, **, #, ##, -, _, backticks `, code blocks, bullet lists, numbered markdown lists, brackets, URLs, or stage directions). Do not include any preamble, intro meta-commentary, or sign-off notes like "Here is the translation". Return ONLY the clean spoken Arabic Dubbing Script."""

_STYLE_INSTRUCTIONS: dict[ArabicStyle, str] = {
    ArabicStyle.EGYPTIAN: (
        "ARABIC STYLE: Natural Egyptian Tech Arabic (عامية مصرية منظمة للشرح التقني). "
        "All explanations and connecting speech MUST be in natural, articulate Egyptian Arabic — like a sharp Egyptian senior engineer or tech podcaster explaining clearly (e.g., 'النهارده هنتكلم عن...', 'الفكرة ببساطة إن...', 'وده بيخليك تقدر تعمل...'). "
        "Do NOT drift into formal MSA for explanations, and NEVER translate or transliterate English technical terms."
    ),
    ArabicStyle.MSA: (
        "ARABIC STYLE: Clean Modern Standard Arabic (فصحى بسيطة وسلسة). "
        "Use clear, modern, approachable spoken MSA for all explanations — natural cadence without archaic phrasing — while keeping every English technical term verbatim in English."
    ),
}

_MODE_INSTRUCTIONS: dict[DubbingMode, str] = {
    DubbingMode.FULL: (
        "MODE: Full Translation. "
        "Provide an accurate, complete spoken Arabic translation of the entire Transcript Chunk without dropping technical details, examples, architecture steps, or caveats."
    ),
    DubbingMode.SUMMARY: (
        "MODE: Audio Summary. "
        "Produce a crisp, well-structured spoken audio breakdown (~25–35% of the original length) that preserves every key technical insight, architecture decision, tool name, and actionable takeaway while removing repetition, banter, sponsors, and filler words."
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

    user_prompt = (
        f"{position_note}\n"
        "Remember: Keep ALL English technical/AI terms and product names in English Latin letters, "
        "write all explanations in the requested Arabic style, and output PLAIN TEXT ONLY.\n\n"
        f"English Transcript:\n{chunk.strip()}"
    )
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
                "Remove cross-chunk repetition while keeping every important technical concept and EVERY English technical term verbatim in English Latin letters."
            ),
        ]
    )

    joined = "\n\n".join(
        f"Chunk {idx}:\n{summary.strip()}"
        for idx, summary in enumerate(chunk_summaries, start=1)
        if summary.strip()
    )
    user_prompt = (
        "Combine these partial Arabic summaries into one seamless spoken Dubbing Script. "
        "Keep ALL English technical terms in English, keep all explanations in the requested Arabic style, and output PLAIN TEXT ONLY:\n\n"
        f"{joined}"
    )
    return system_prompt, user_prompt


def build_live_segment_prompts(
    segment_text: str,
    style: ArabicStyle,
    *,
    duration_sec: float,
    previous_context: str = "",
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for a short, time-aligned live YouTube dubbing segment."""
    approx_words = max(12, int(round(duration_sec * 2.4)))
    pacing_rule = (
        "MODE: Real-Time Synced YouTube Voice-Over Segment.\n"
        f"This segment corresponds to roughly {duration_sec:.1f} seconds of live video playback "
        f"(aim for roughly {approx_words} spoken words, natural and concise so it fits cleanly inside the video window without trailing over the next segment).\n"
        "- Do NOT add greetings, intros, or wrap-ups unless the speaker actually says them in this exact snippet.\n"
        "- Preserve every technical detail and keep ALL English technical/AI/product terms VERBATIM in English Latin letters.\n"
        "- Output PLAIN TEXT ONLY ready to be spoken aloud immediately."
    )

    system_prompt = "\n\n".join(
        [
            _SHARED_RULES,
            _STYLE_INSTRUCTIONS[style],
            pacing_rule,
        ]
    )

    context_block = ""
    if previous_context.strip():
        context_block = (
            "Brief context from the immediately preceding seconds (for pronoun/topic continuity ONLY — DO NOT re-translate this context):\n"
            f"{previous_context.strip()[-260:]}\n\n"
        )

    user_prompt = (
        f"{context_block}"
        "Translate ONLY the following live English segment into natural spoken Arabic "
        "(keeping ALL English technical terms in English Latin letters, plain text only):\n\n"
        f"{segment_text.strip()}"
    )
    return system_prompt, user_prompt

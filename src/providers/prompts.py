"""Strict Arabic tech-dubbing prompts for time-aligned YouTube dubbing segments."""

from __future__ import annotations

from src.domain.models import ArabicStyle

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

def build_live_segment_prompts(
    segment_text: str,
    style: ArabicStyle,
    *,
    duration_sec: float,
    previous_context: str = "",
    target_chars: int | None = None,
) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for a short, time-aligned live YouTube dubbing segment."""
    approx_words = max(12, int(round(duration_sec * 2.4)))
    length_rule = ""
    short_hint = ""
    if target_chars is not None and target_chars > 0:
        budget = max(20, int(target_chars))
        length_rule = (
            f"\n- STRICT LENGTH BUDGET: Keep the entire spoken Arabic script concise and within "
            f"approximately {budget} characters max (tighten phrasing and remove filler words "
            f"while preserving every key technical fact and keeping English technical terms verbatim)."
        )
        short_hint = f" (concise version: stay within ~{budget} characters)"

    pacing_rule = (
        "MODE: Real-Time Synced YouTube Voice-Over Segment.\n"
        f"This segment corresponds to roughly {duration_sec:.1f} seconds of live video playback "
        f"(aim for roughly {approx_words} spoken words, natural and concise so it fits cleanly inside the video window without trailing over the next segment).\n"
        "- Do NOT add greetings, intros, or wrap-ups unless the speaker actually says them in this exact snippet.\n"
        "- Preserve every technical detail and keep ALL English technical/AI/product terms VERBATIM in English Latin letters.\n"
        "- Output PLAIN TEXT ONLY ready to be spoken aloud immediately."
        f"{length_rule}"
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
        f"Translate ONLY the following live English segment into natural spoken Arabic{short_hint} "
        "(keeping ALL English technical terms in English Latin letters, plain text only):\n\n"
        f"{segment_text.strip()}"
    )
    return system_prompt, user_prompt


def build_audio_transcription_prompts() -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for caption-less audio transcription into JSON cues."""
    system_prompt = (
        "You are a precise audio transcription engine for technical YouTube videos.\n"
        "Listen carefully to the entire audio track and return a JSON array of timestamped cues.\n"
        "Each element MUST be an object with exact keys:\n"
        '  - "start": number (seconds from 0.0 when the utterance begins)\n'
        '  - "duration": number (strictly positive duration in seconds, > 0)\n'
        '  - "text": string (clean English transcript of what is spoken in that span)\n\n'
        "STRICT RULES:\n"
        "1. Timestamps MUST be strictly ordered chronologically (monotonically non-decreasing `start` values).\n"
        "2. Group speech into natural sentence or phrase cues of roughly 4 to 12 seconds each.\n"
        "3. If the speaker speaks English, transcribe accurately verbatim; if the speaker speaks another "
        "language, translate faithfully into clear English.\n"
        "4. Preserve all technical terms, programming languages, product names, frameworks, and acronyms "
        "accurately in English.\n"
        "5. Omit pure background music, silence, or applause. Return ONLY valid JSON matching the schema."
    )
    user_prompt = (
        "Transcribe the attached audio from start to finish into a JSON array of "
        "{start, duration, text} objects with monotonic timestamps in seconds."
    )
    return system_prompt, user_prompt

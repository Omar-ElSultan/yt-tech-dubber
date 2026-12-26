# `yt-tech-dubber` Dependency & API Research (Windows / Python 3.14.11)

Verified against primary sources (PyPI JSON metadata, upstream GitHub source code, official vendor documentation, and live HTTP checks) for **Windows x64** running **Python 3.14.11**.

---

## Executive Summary & Python 3.14.11 Compatibility Matrix

| Package | Latest PyPI Version | `requires_python` | PyPI `3.14` Classifier | Windows `cp314` Wheel Status |
| :--- | :---: | :---: | :---: | :--- |
| [`youtube-transcript-api`](https://pypi.org/pypi/youtube-transcript-api/json) | `1.2.6` | `<3.16,>=3.8` | Yes (`3.14`, `3.15`) | Pure Python (`py3-none-any`); deps (`requests`, `defusedxml`) pure Python |
| [`google-genai`](https://pypi.org/pypi/google-genai/json) | `3.12.0` | `>=3.11` | Yes (`3.14`, `3.15`) | Pure Python; deps (`httpx2` pure, `pydantic-core==2.50.5` `cp314-win_amd64`) ready |
| [`openai`](https://pypi.org/pypi/openai/json) | `3.76.1` | `>=3.10` | Yes (`3.14`) | Pure Python; deps (`httpx2` pure, `jiter==0.21.0` & `pydantic-core` `cp314-win_amd64`) ready |
| [`groq`](https://pypi.org/pypi/groq/json) | `1.7.0` | `>=3.10` | Yes (`3.14`) | Pure Python; deps (`httpx` pure, `pydantic-core` `cp314-win_amd64`) ready |
| [`edge-tts`](https://pypi.org/pypi/edge-tts/json) | `7.4.2` | `>=3.9` | Yes (`3.14`) | Pure Python; `aiohttp==3.14.5` & C deps (`yarl`, `multidict`, `frozenlist`, `propcache`) ship `cp314-win_amd64` |
| [`gradio`](https://pypi.org/pypi/gradio/json) | `6.34.0` | `>=3.10` | No (lists up to `3.13`) | Pure Python; **all compiled deps ship `cp314-win_amd64` or `cp313-abi3-win_amd64`** (see notes below) |

**Key Python 3.14.11 findings:**
- **No C/Rust source builds required on Windows x64**: Every compiled transitive dependency (`pydantic-core==2.50.5`, `numpy==2.5.5`, `pandas==3.1.2`, `pillow==13.0.0`, `meteorjson==3.13.0`, `brotli==1.2.1`, `markupsafe==3.0.4`, `pyyaml==6.0.5`, `jiter==0.21.0`, `aiohttp==3.14.5`) publishes pre-built `cp314-win_amd64` wheels on PyPI.
- **`audioop-lts` pin in Gradio 6.34.0**: `gradio` requires `audioop-lts<=0.2.2; python_version >= "3.13"` (needed by `pydub` after stdlib `audioop` was removed in 3.13). `audioop-lts==0.2.2` ships `audioop_lts-0.2.2-cp313-abi3-win_amd64.whl` (PEP 384 stable ABI), which installs cleanly on Python 3.14.11 without needing a C compiler ([PyPI `audioop-lts` 0.2.2 metadata](https://pypi.org/pypi/audioop-lts/0.2.2/json)).
- **Avoid pinning old `pydantic<2.12`**: Older `pydantic-core` versions lack `cp314` wheels and trigger `maturin`/Rust build failures. Let `pydantic>=2.12.5` resolve naturally (required by `google-genai 3.12.0`).

---

## 1. `youtube-transcript-api` (`1.2.6`)

**Primary sources:**
- PyPI metadata: https://pypi.org/pypi/youtube-transcript-api/json
- Source (`_api.py`, `_transcripts.py`, `_errors.py`, `__init__.py`): https://github.com/jdepoix/youtube-transcript-api/tree/master/youtube_transcript_api
- README: https://github.com/jdepoix/youtube-transcript-api/blob/master/README.md

### Breaking Change: v1.x Instance API vs Legacy v0.x Static API
In v1.x, the legacy static methods (`YouTubeTranscriptApi.get_transcript(...)`, `YouTubeTranscriptApi.list_transcripts(...)`) **no longer exist**. You must instantiate `YouTubeTranscriptApi()` and call `.fetch()` or `.list()`.

> **Thread-safety note** ([`_api.py`](https://github.com/jdepoix/youtube-transcript-api/blob/master/youtube_transcript_api/_api.py)): Each instance creates a `requests.Session`, so it is **not thread-safe**; instantiate one per request/thread in multi-threaded Gradio handlers.

### Signatures & Return Types
```python
from youtube_transcript_api import YouTubeTranscriptApi

ytt_api = YouTubeTranscriptApi(proxy_config=None, http_client=None)

# Direct fetch (shortcut for .list(video_id).find_transcript(languages).fetch(...))
fetched = ytt_api.fetch(
    video_id="dQw4w9WgXcQ",          # 11-char ID ONLY — NOT full URL
    languages=("en",),               # descending priority tuple/list
    preserve_formatting=False,
)
```
- Returns `FetchedTranscript` dataclass (`snippets: list[FetchedTranscriptSnippet]`, `video_id: str`, `language: str`, `language_code: str`, `is_generated: bool`).
- `FetchedTranscript` supports iteration, indexing, and `len()`.
- **Gotcha (objects, not dicts)**: Each item is a `FetchedTranscriptSnippet(text: str, start: float, duration: float)` — access attributes via `snippet.text`, `snippet.start`, `snippet.duration`. Call `fetched.to_raw_data()` only if you explicitly need legacy `list[dict]`.
- Listing & fallback selection via `.list(video_id) -> TranscriptList`:
  - `transcript_list.find_transcript(language_codes)` — prefers manually created transcripts over auto-generated (`kind == "asr"`).
  - `transcript_list.find_manually_created_transcript(language_codes)`
  - `transcript_list.find_generated_transcript(language_codes)`
  - `transcript.translate(language_code).fetch()` — returns a translated `FetchedTranscript` if `transcript.is_translatable`.

### Exception Classes
All exceptions are re-exported at top level (`from youtube_transcript_api import ...`, [`__init__.py`](https://github.com/jdepoix/youtube-transcript-api/blob/master/youtube_transcript_api/__init__.py)) — no need to import from private `_errors`:

- `YouTubeTranscriptApiException` (base)
  - `CouldNotRetrieveTranscript` (base for all fetch failures; exposes `.video_id` and `.cause`)
    - `TranscriptsDisabled` — subtitles disabled by uploader
    - `NoTranscriptFound` — video has captions, none matching requested languages
    - `VideoUnavailable` — deleted, private, or nonexistent
    - `VideoUnplayable` — region-locked, members-only, etc. (`.reason`, `.sub_reasons`)
    - `InvalidVideoId` — URL or malformed string passed instead of video ID
    - `AgeRestricted` — requires login (note: cookie auth is currently disabled in `_api.py`)
    - `RequestBlocked` — YouTube bot/IP block
      - `IpBlocked` — subclass of `RequestBlocked`; raised on HTTP `429`
    - `YouTubeRequestFailed` — underlying `requests.HTTPError` (`.reason`)
    - `YouTubeDataUnparsable` — unexpected YouTube response schema
    - `NotTranslatable` / `TranslationLanguageNotAvailable`
    - `FailedToCreateConsentCookie`
    - `PoTokenRequired` — timedtext URL requires a PO token (`&exp=xpe`)
  - `CookieError` -> `CookiePathInvalid`, `CookieInvalid`

---

## 2. `google-genai` (`3.12.0`)

**Primary sources:**
- PyPI metadata: https://pypi.org/pypi/google-genai/json
- Official docs: https://googleapis.github.io/python-genai/
- Repository README & source (`models.py`, `errors.py`): https://github.com/googleapis/python-genai

Replaces the legacy `google-generativeai` package (which reached EOL on November 30, 2025).

### Signatures & System Instruction Config
```python
from google import genai
from google.genai import types, errors

client = genai.Client(api_key="...")  # or reads GEMINI_API_KEY env var

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="Translate this transcript...",
    config=types.GenerateContentConfig(
        system_instruction="You are an expert Arabic tech dubbing scriptwriter.",
        temperature=0.4,
        max_output_tokens=8192,
    ),
)
text = response.text
```
- All parameters of `client.models.generate_content(*, model, contents, config=None)` are **keyword-only** ([`models.py`](https://github.com/googleapis/python-genai/blob/main/google/genai/models.py)).
- `config` accepts either a `types.GenerateContentConfig` Pydantic model or an equivalent `dict`.
- Note: In v3.x, Google's README recommends `client.interactions.create()` for new agentic code, while confirming `client.models.generate_content()` remains fully supported.

### Major v3.x Breaking Changes to Watch ([README](https://github.com/googleapis/python-genai/blob/main/README.md))
1. **Default Gemini Developer API version changed from `v1beta` to `v1`**:
   - Specific model IDs such as `gemini-2.5-flash` work on `v1`.
   - Floating aliases (`gemini-flash-latest`, `gemini-flash-lite-latest`, `gemini-pro-latest`) exist **only** on `v1beta`. If you ever need `v1beta`, pass `http_options=types.HttpOptions(api_version="v1beta")` to `genai.Client(...)` or set `GOOGLE_GENAI_API_VERSION=v1beta`.
2. **Default HTTP client changed from `httpx` to `httpx2`**:
   - `httpx` is no longer installed by default by `google-genai`. Any low-level transport exceptions (`TimeoutException`, `ConnectError`) come from `httpx2`, not `httpx`.
3. **Automatic continuation**: Enabled by default in `GenerateContentConfig` (`automatic_continuation=True`).

### Error Handling & HTTP 429 Detection ([`errors.py`](https://github.com/googleapis/python-genai/blob/main/google/genai/errors.py))
`google.genai.errors` has **no dedicated `RateLimitError` class**. HTTP errors raise:
- `errors.APIError` (base: `.code: int`, `.status: str | None`, `.message: str | None`, `.details`, `.response`)
  - `errors.ClientError` — raised for `400 <= status_code < 500`
  - `errors.ServerError` — raised for `500 <= status_code < 600`

Detect rate limits / quota exhaustion by checking `e.code == 429` (and optionally `e.status == "RESOURCE_EXHAUSTED"`):
```python
try:
    response = client.models.generate_content(...)
except errors.ClientError as e:
    if e.code == 429 or e.status == "RESOURCE_EXHAUSTED":
        # trigger backoff / fallback provider
        ...
    raise
except errors.APIError as e:
    # handle 5xx ServerError or other status codes
    raise
```

---

## 3. `openai` Python SDK (`3.76.1`) vs `groq` SDK (`1.7.0`)

**Primary sources:**
- `openai` PyPI & source (`_client.py`, `_exceptions.py`): https://pypi.org/pypi/openai/json · https://github.com/openai/openai-python
- `groq` PyPI & source (`_exceptions.py`): https://pypi.org/pypi/groq/json · https://github.com/groq/groq-python
- Groq OpenAI Compatibility docs: https://console.groq.com/docs/openai
- OpenRouter Quickstart & Attribution docs: https://openrouter.ai/docs/quickstart · https://openrouter.ai/docs/app-attribution

### Recommendation: Use `openai` SDK for All OpenAI-Compatible Providers
Using `openai.OpenAI` unifies Groq, OpenRouter, and arbitrary custom endpoints behind one dependency and one exception hierarchy. (Note: `openai 3.x` uses `httpx2`, whereas `groq 1.7.0` uses `httpx`; skipping `groq` avoids duplicating client code unless Groq-only features are required.)

### Exact Base URLs & Headers
| Provider | `base_url` | Headers / Notes |
| :--- | :--- | :--- |
| **Groq** | `https://api.groq.com/openai/v1` | Standard `api_key=GROQ_API_KEY`. Unsupported OpenAI fields (`logprobs`, `logit_bias`, `top_logprobs`, `messages[].name`) return `400 BadRequestError`. |
| **OpenRouter** | `https://openrouter.ai/api/v1` | Optional attribution via `default_headers={"HTTP-Referer": "<url>", "X-Title": "<app-name>"}` (`X-OpenRouter-Title` also accepted). Model IDs require provider prefix (e.g., `google/gemini-2.5-flash`, `meta-llama/llama-3.3-70b-instruct`). |
| **Custom OpenAI-compatible** | User-supplied URL (typically ending in `/v1`) | `OpenAI(api_key=..., base_url=..., default_headers=...)` |

### Client Constructor & Error Handling ([`_client.py`](https://github.com/openai/openai-python/blob/main/src/openai/_client.py), [`_exceptions.py`](https://github.com/openai/openai-python/blob/main/src/openai/_exceptions.py))
```python
from openai import OpenAI, RateLimitError, APIStatusError, APIConnectionError, APITimeoutError

client = OpenAI(
    api_key=api_key,
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/your-org/yt-tech-dubber",
        "X-Title": "yt-tech-dubber",
    },
    max_retries=2,   # default is 2; auto-retries 429 and 5xx with exponential backoff
    timeout=60.0,
)
```
Exception hierarchy (`openai` — identical class names in `groq` under `GroqError`):
- `OpenAIError`
  - `APIError` (`.message`, `.request`, `.body`, `.code`, `.param`, `.type`)
    - `APIConnectionError` -> `APITimeoutError`
    - `APIStatusError` (`.status_code`, `.response`, `.request_id`)
      - `BadRequestError` (`400`)
      - `AuthenticationError` (`401`)
      - `PermissionDeniedError` (`403`)
      - `NotFoundError` (`404`)
      - `ConflictError` (`409`)
      - `UnprocessableEntityError` (`422`)
      - **`RateLimitError` (`429`)** — catch this before `APIStatusError`
      - `InternalServerError` (`5xx`)

---

## 4. `edge-tts` (`7.4.2`)

**Primary sources:**
- PyPI metadata: https://pypi.org/pypi/edge-tts/json
- Source (`communicate.py`, `config.py`, `exceptions.py`, `constants.py`): https://github.com/rany2/edge-tts/tree/master/src/edge_tts
- Microsoft Azure AI Speech Neural Voices reference: https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=tts

### Exact Signature & Validation Rules ([`communicate.py`](https://github.com/rany2/edge-tts/blob/master/src/edge_tts/communicate.py), [`config.py`](https://github.com/rany2/edge-tts/blob/master/src/edge_tts/config.py))
```python
import asyncio
import edge_tts

communicate = edge_tts.Communicate(
    text="مرحباً بكم في هذا الشرح التقني.",
    voice="ar-EG-ShakirNeural",
    rate="+5%",        # KEYWORD-ONLY!
    volume="+0%",      # keyword-only
    pitch="+0Hz",      # keyword-only
    connect_timeout=10,
    receive_timeout=60,
    max_retries=2,     # built-in retry on ConnectionClosedBeforeAudio
    retry_delay=1.0,
)

# Async (preferred inside async coroutines)
await communicate.save("output.mp3")

# Sync helper (runs its own event loop in a worker thread — safe even if caller has a loop)
communicate.save_sync("output.mp3")
```

### Key Gotchas
1. **`rate` is keyword-only** (defined after `*` in `Communicate.__init__`). Passing `Communicate(text, voice, "+5%")` raises `TypeError`.
2. **Strict `rate` regex**: Validated by `re.fullmatch(r"^[+-]\d+%$", rate)`.
   - Valid: `"+5%"`, `"-10%"`, `"+30%"`, `"+0%"`.
   - Invalid (raises `ValueError`): `"5%"`, `"0%"`, `"+5.5%"`, `"+5 %"`.
   - Always format numeric sliders with `f"{val:+d}%"` (which formats `0` as `"+0%"`, `5` as `"+5%"`, `-10` as `"-10%"`).
3. **Output format**: Fixed to `audio-24khz-48kbitrate-mono-mp3` (48 kbps CBR MP3). Long texts are automatically chunked by UTF-8 byte length (4096-byte limit) and concatenated cleanly.
4. **Async vs Sync inside Gradio**:
   - Inside an `async def` Gradio handler: `await communicate.save(output_path)`.
   - Inside a sync `def` generator handler: `communicate.save_sync(output_path)` (which isolates an `asyncio.new_event_loop()` inside a `ThreadPoolExecutor` thread and cancels cleanly on interruption) avoids `"asyncio.run() cannot be called from a running event loop"` pitfalls.

### Verified Arabic Voice IDs
All four short IDs are official Microsoft Neural TTS voices and pass `TTSConfig`'s short-name regex (`^([a-z]{2,}(?:-[A-Z][a-z]{3})?)-([A-Z]{2,})-(.+Neural)$`), auto-expanding to `Microsoft Server Speech Text to Speech Voice (<locale>, <name>)`:

| Voice ID | Locale | Gender |
| :--- | :--- | :--- |
| `ar-EG-ShakirNeural` | Arabic (Egypt) | Male |
| `ar-EG-SalmaNeural` | Arabic (Egypt) | Female |
| `ar-SA-HamedNeural` | Arabic (Saudi Arabia) | Male |
| `ar-SA-ZariyahNeural` | Arabic (Saudi Arabia) | Female |

### Exceptions ([`exceptions.py`](https://github.com/rany2/edge-tts/blob/master/src/edge_tts/exceptions.py))
- `EdgeTTSException` (base)
  - `NoAudioReceived` (also raised if `text` is empty/whitespace-only)
    - `ConnectionClosedBeforeAudio` (transient service/IP throttling; auto-retried up to `max_retries`)
  - `IncompleteAudio` (stream truncated mid-audio)
  - `WebSocketError`, `UnexpectedResponse`, `UnknownResponse`, `SkewAdjustmentError`

---

## 5. `gradio` (`6.34.0`)

**Primary sources:**
- PyPI metadata: https://pypi.org/pypi/gradio/json
- Official Gradio 6 Migration Guide: https://github.com/gradio-app/gradio/blob/main/guides/11_other-tutorials/gradio-6-migration-guide.md
- Source (`blocks.py`, `components/audio.py`, `components/file.py`, `components/textbox.py`, `helpers.py`): https://github.com/gradio-app/gradio/tree/main/gradio

### Breaking Changes in Gradio 6.x (Avoid Deprecated Gradio 5 Kwargs!)
1. **App-level kwargs moved from `gr.Blocks(...)` to `demo.launch(...)`** ([`blocks.py:1408-1417`](https://github.com/gradio-app/gradio/blob/main/gradio/blocks.py)):
   - `theme`, `css`, `css_paths`, `js`, `head`, `head_paths` **must be passed to `demo.launch(...)`**, NOT `gr.Blocks(...)`. Passing them to `gr.Blocks()` emits a `UserWarning`.
   - `gr.Blocks(...)` keeps only: `analytics_enabled`, `mode`, `title`, `fill_height`, `fill_width`, `delete_cache`.
2. **`show_copy_button` removed** from `gr.Textbox` and `gr.Markdown`:
   - Use `gr.Textbox(..., buttons=["copy"])` instead.
3. **`show_download_button` and `show_share_button` removed** from `gr.Audio`:
   - Use `gr.Audio(..., buttons=["download", "share"])` (default shows both).
   - In `gr.WaveformOptions`, `show_controls` was removed -> use `show_recording_waveform`.
4. **`show_api` removed** from both `launch()` and event listeners:
   - On `launch()`: use `footer_links=["gradio", "settings"]` (omit `"api"` to hide API link).
   - On `.click()` / events: `show_api=False` and `api_name=False` are removed -> use `api_visibility="undocumented"` or `"private"`.

### Component Details for `yt-tech-dubber`
- **`gr.Audio`** ([`audio.py`](https://github.com/gradio-app/gradio/blob/main/gradio/components/audio.py)):
  - Default `type="numpy"`. For returning a generated `.mp3` path directly, set `type="filepath"`, `interactive=False`, `format="mp3"`, `buttons=["download"]`.
- **`gr.File`** ([`file.py`](https://github.com/gradio-app/gradio/blob/main/gradio/components/file.py)):
  - `type="filepath"` (default), `file_count="single"` (or `"multiple"` to expose both `.mp3` and `.txt` script downloads), `interactive=False` for download-only outputs.
- **`gr.Textbox`** ([`textbox.py`](https://github.com/gradio-app/gradio/blob/main/gradio/components/textbox.py)):
  - Supports native **`rtl=True`** (ideal for Arabic translated script display), `buttons=["copy"]`, `lines=...`, `max_lines=...`.
  - For API key inputs: `type="password"` (note: enforces `lines=1` and `max_lines=None` or `1`).

### Progress Updates: Generator Streaming (`yield`) vs `gr.Progress()`
- **`gr.Progress()`** ([`helpers.py:782`](https://github.com/gradio-app/gradio/blob/main/gradio/helpers.py)):
  - Inject via default argument `def run_pipeline(..., progress=gr.Progress()):`.
  - Call `progress(0.25, desc="Fetching transcript...")` (float `0.0–1.0` or `(done, total)` tuple) or iterate via `progress.tqdm(...)`.
  - Requires Gradio's queue (`enable_queue=True` is default on `Blocks` in Gradio 6; calling `demo.queue()` is harmless/explicit).
  - Controlled on `.click(..., show_progress="full" | "minimal" | "hidden")`.
- **Generator streaming (`yield`)**:
  - Yields intermediate tuples matching `outputs=[...]` so the user sees live step logs, partial Arabic script, etc., before the final audio/file is ready.
  - **Can be combined with `gr.Progress()`** in the same generator function (`progress(...)` updates the progress bar while `yield (...)` updates output components live). Use `gr.skip()` for output slots that have not changed on an intermediate yield.

```python
import gradio as gr

with gr.Blocks(title="YT Tech Dubber") as demo:
    url_in = gr.Textbox(label="YouTube URL")
    status_out = gr.Textbox(label="Status", interactive=False)
    script_out = gr.Textbox(label="Arabic Script", rtl=True, lines=12, buttons=["copy"])
    audio_out = gr.Audio(label="Dubbed Audio", type="filepath", interactive=False, buttons=["download"])
    file_out = gr.File(label="Download MP3", interactive=False)
    run_btn = gr.Button("Generate", variant="primary")
    run_btn.click(
        fn=pipeline_generator,
        inputs=[url_in],
        outputs=[status_out, script_out, audio_out, file_out],
        show_progress="minimal",
    )

demo.launch(theme=gr.themes.Soft(), footer_links=["gradio", "settings"])
```

---

## 6. YouTube oEmbed Endpoint

**Primary sources:**
- oEmbed 1.0 specification: https://oembed.com/
- Live endpoint verified on `2026-12-26`: `GET https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v=dQw4w9WgXcQ&format=json` -> HTTP `200 OK`

### Request
```text
GET https://www.youtube.com/oembed?url=https%3A%2F%2Fwww.youtube.com%2Fwatch%3Fv%3D{video_id}&format=json
```
- **No API key or OAuth required.**
- Pass `params={"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"}` in `requests.get(...)` / `httpx` so query encoding is handled safely.

### Verified JSON Response Fields
```json
{
  "title": "Rick Astley - Never Gonna Give You Up (Official Video) (4K Remaster)",
  "author_name": "Rick Astley",
  "author_url": "https://www.youtube.com/@RickAstleyYT",
  "type": "video",
  "height": 113,
  "width": 200,
  "version": "1.0",
  "provider_name": "YouTube",
  "provider_url": "https://www.youtube.com/",
  "thumbnail_height": 360,
  "thumbnail_width": 480,
  "thumbnail_url": "https://i.ytimg.com/vi/dQw4w9WgXcQ/hqdefault.jpg",
  "html": "<iframe ...></iframe>"
}
```

### Edge Cases
- Private, deleted, or embed-disabled videos return HTTP `401` or `404` (invalid URL format returns `400`).
- Always use a short timeout (e.g., `timeout=5`) and fall back gracefully (e.g., `video_id`) if oEmbed fails — never block dubbing on title lookup.

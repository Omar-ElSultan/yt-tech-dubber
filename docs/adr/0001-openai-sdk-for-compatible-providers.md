# Use the `openai` SDK for Groq, OpenRouter, and Custom Endpoints

**Status: Superseded** — project is Google AI Studio-only (`google-genai`).

We route Groq (`https://api.groq.com/openai/v1`), OpenRouter (`https://openrouter.ai/api/v1`), and any custom OpenAI-compatible endpoint through one `OpenAICompatibleProvider` backed by the official `openai` SDK, keeping only `google-genai` as a second SDK for Gemini.

## Considered Options

- **Adding the separate `groq` Python SDK**: Rejected because `groq==1.7.0` pins `httpx` while `google-genai==3.12.0` and `openai==3.76.1` use `httpx2`, and Groq's official OpenAI-compatible API supports the exact chat completions surface we need without maintaining a duplicate error-handling stack.

## Consequences

- Avoid passing OpenAI-only parameters (`logprobs`, `logit_bias`, `messages[].name`) so Groq remains 100% compatible.
- Set `max_retries=1` on the client so HTTP 429 rate limits trigger the multi-provider Fallback Chain quickly instead of stalling.

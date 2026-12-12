"""Single llm_call() wrapper for all providers (brief: one config place).

Provider + model are read from the environment (config cell equivalent):
    LLM_PROVIDER   google | groq | openrouter        (default: google)
    LLM_MODEL      model id on that provider         (required except google)
    GOOGLE_API_KEY / GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY

Check each provider's limits screen on Day 1 and set LLM_MODEL to a model
its free tier actually offers -- free-tier names/limits change.

Every attempt (including any manual retry by the caller) increments
CALL_COUNT. There are deliberately NO automatic retries here, so the
call budget in the brief is never spent silently.
"""
import os
from pathlib import Path

import requests


def _load_dotenv() -> None:
    """Load repo-root .env (if present) into the environment, shell wins."""
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"'))


_load_dotenv()

CALL_COUNT = 0

PROVIDER = os.environ.get("LLM_PROVIDER", "google").lower()
# Provider-specific model env wins (e.g. OPENROUTER_MODEL), then shared
# LLM_MODEL, then the brief's pack-time Google default. Switching provider
# in .env is then a one-line change (LLM_PROVIDER=...).
_MODEL_ENV = {"google": "GOOGLE_MODEL", "groq": "GROQ_MODEL", "openrouter": "OPENROUTER_MODEL"}
MODEL = (
    os.environ.get(_MODEL_ENV.get(PROVIDER, "LLM_MODEL"))
    or os.environ.get("LLM_MODEL")
    # NOTE: pack-time default gemini-2.5-flash-lite now returns NOT_FOUND for
    # new users; the API directs to gemini-3.5-flash-lite (verified 2026-12-10).
    or ("gemini-3.5-flash-lite" if PROVIDER == "google" else "")
)
TEMPERATURE = 0.0  # classification: deterministic, parseable output
TIMEOUT_SECONDS = 120  # provider slowdowns/timeouts seen 2026-12-12; a timed-out attempt still counts


def _api_key() -> str:
    env_names = {
        "google": ["GOOGLE_API_KEY", "GEMINI_API_KEY"],
        "groq": ["GROQ_API_KEY"],
        "openrouter": ["OPENROUTER_API_KEY"],
    }
    if PROVIDER not in env_names:
        raise ValueError(f"LLM_PROVIDER must be one of {list(env_names)}, got {PROVIDER!r}")
    for name in env_names[PROVIDER]:
        if os.environ.get(name):
            return os.environ[name]
    raise RuntimeError(
        f"No API key found for provider {PROVIDER!r} "
        f"(looked for {', '.join(env_names[PROVIDER])}). Set it in your shell "
        "environment or a local .env file -- never commit a real key."
    )


def llm_call(prompt: str, max_tokens: int = 1024) -> str:
    # Cap is 1024 (not 32): reasoning models (e.g. Muse Ember on OpenRouter)
    # spend 150+ completion tokens thinking before the answer; a 32-token
    # cap truncates them to empty content. Actual usage is billed/counted
    # per token generated -- the cap is only a ceiling.
    """Send one prompt to the configured provider; return the raw reply text."""
    global CALL_COUNT
    key = _api_key()  # no key -> no call made -> budget not spent
    if not MODEL:
        raise RuntimeError(
            f"No model configured for provider {PROVIDER!r}. Set LLM_MODEL (or "
            f"{_MODEL_ENV.get(PROVIDER, 'LLM_MODEL')}) in .env to a free-tier "
            "model id from that provider's model list."
        )
    CALL_COUNT += 1  # count the attempt before sending, whatever happens

    if PROVIDER == "google":
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{MODEL}:generateContent"
        )
        r = requests.post(
            url,
            params={"key": key},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": TEMPERATURE, "maxOutputTokens": max_tokens},
            },
            timeout=TIMEOUT_SECONDS,
        )
    elif PROVIDER == "groq":
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": TEMPERATURE,
                "max_tokens": max_tokens,
            },
            timeout=TIMEOUT_SECONDS,
        )
    else:  # openrouter (use a model id ending in :free)
        r = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": TEMPERATURE,
                "max_tokens": max_tokens,
            },
            timeout=TIMEOUT_SECONDS,
        )

    if r.status_code != 200:
        raise RuntimeError(f"{PROVIDER} error {r.status_code} (call #{CALL_COUNT}): {r.text[:500]}")

    data = r.json()
    if PROVIDER == "google":
        return data["candidates"][0]["content"]["parts"][0]["text"] or ""
    # Empty content (e.g. reasoning exhausted the cap) -> "" so the caller
    # records it verbatim and the mapping rule counts it UNPARSEABLE,
    # instead of crashing mid-run and losing every completed call.
    return data["choices"][0]["message"].get("content") or ""

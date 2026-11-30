"""LLM post-correction of raw lip-reading output (owner: Person B).

    correct(raw: str, history: list[str]) -> str

Lip reading confuses visually similar words ("pat"/"bat"/"mat"). An LLM, given
the conversation so far, fixes the sentence to what was most likely said.

The API key is read from the LLM_API_KEY env var. With no key set, or on any
provider error, the raw text is returned unchanged so the pipeline never breaks.
Swap providers by implementing the Provider protocol and changing get_provider().
"""

from __future__ import annotations

import os
from typing import Protocol

API_KEY_ENV = "LLM_API_KEY"
MAX_HISTORY = 5

SYSTEM_PROMPT = (
    "You correct the output of a lip-reading model. Its transcripts are lowercase, have no "
    "punctuation, and often swap words that look alike on the lips (p/b/m, f/v, t/d/n). "
    "Given the recent conversation and the raw transcript, reply with only the single "
    "everyday sentence the speaker most likely said, with normal capitalisation and "
    "punctuation. Change as little as possible; if the raw text already makes sense, return it."
)


class Provider(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class AnthropicProvider:
    """Claude via the official Anthropic SDK."""

    model = "claude-opus-5-5"

    def __init__(self, api_key: str):
        import anthropic  # imported lazily so the module imports without the SDK installed

        self._client = anthropic.Anthropic(api_key=api_key)

    def complete(self, system: str, user: str) -> str:
        response = self._client.beta.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("model declined")
        return "".join(b.text for b in response.content if b.type == "text").strip()


def _load_dotenv() -> None:
    """Pick up LLM_API_KEY from the repo's .env if python-dotenv is installed."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))


def get_provider() -> Provider | None:
    _load_dotenv()
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key:
        return None
    return AnthropicProvider(key)


def build_prompt(raw: str, history: list[str]) -> str:
    recent = history[-MAX_HISTORY:]
    context = "\n".join(f"- {h}" for h in recent) if recent else "(none)"
    return f"Recent conversation:\n{context}\n\nRaw transcript: {raw}"


def correct(raw: str, history: list[str]) -> str:
    if not raw.strip():
        return raw
    provider = get_provider()
    if provider is None:
        return raw
    try:
        fixed = provider.complete(SYSTEM_PROMPT, build_prompt(raw, history))
    except Exception as exc:  # never break the pipeline on an LLM failure
        print(f"[correct] LLM call failed, returning raw text: {exc}")
        return raw
    return fixed or raw


if __name__ == "__main__":
    import sys

    text = " ".join(sys.argv[1:]) or "can i half some wader"
    print(correct(text, []))

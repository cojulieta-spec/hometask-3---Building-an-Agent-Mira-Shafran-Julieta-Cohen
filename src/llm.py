"""Nebius Token Factory LLM client.

Nebius Studio exposes an OpenAI-compatible Chat Completions API, so we use
``langchain_openai.ChatOpenAI`` with a custom ``base_url``. The default model
is Llama-3.3-70B-Instruct, chosen because it supports tool calling and
structured outputs reliably and is available on Nebius.
"""

from __future__ import annotations

import os

from langchain_openai import ChatOpenAI

NEBIUS_BASE_URL = "https://api.studio.nebius.com/v1/"
DEFAULT_MODEL = "meta-llama/Llama-3.3-70B-Instruct"


def get_llm(temperature: float = 0.0, model: str | None = None) -> ChatOpenAI:
    """Return a ChatOpenAI bound to Nebius Token Factory."""
    api_key = os.environ.get("NEBIUS_API_KEY")
    if not api_key:
        raise RuntimeError(
            "NEBIUS_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or export NEBIUS_API_KEY in your shell."
        )
    return ChatOpenAI(
        model=model or DEFAULT_MODEL,
        base_url=NEBIUS_BASE_URL,
        api_key=api_key,
        temperature=temperature,
    )

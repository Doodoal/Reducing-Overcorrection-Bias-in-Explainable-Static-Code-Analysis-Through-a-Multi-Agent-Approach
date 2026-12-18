"""factory.py

Small helpers to build model wrappers by name.

This file contains no credentials. Configure API keys via environment variables.
"""

from __future__ import annotations

from typing import List

from model import AnthropicModel, GoogleModel, OpenAIModel, OpenRouterModel


DEFAULT_MODELS: List[str] = [
    "gemini-3.1-flash-lite"
]


def build_model(model_name: str):
    """Return the appropriate wrapper for the given model name."""
    if model_name == "gpt-4o" or model_name.startswith("gpt-"):
        return OpenAIModel(model_name=model_name)
    if model_name.startswith("gemini"):
        return GoogleModel(model_name=model_name)
    if model_name.startswith("claude"):
        return AnthropicModel(model_name=model_name)
    if "/" in model_name:
        return OpenRouterModel(model_name=model_name)
    raise ValueError(f"Unknown model: {model_name}")

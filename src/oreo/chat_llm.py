from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from openai import APIConnectionError, NotFoundError
from openai import OpenAI

from src.oreo.models_catalog import ModelPreset, default_model_id, get_model


def _client_for_model(preset: ModelPreset) -> OpenAI:
    api_key = preset.api_key
    if not api_key:
        raise RuntimeError(f"模型「{preset.name}」缺少 API Key：请设置环境变量 {preset.api_key_env}")
    kwargs = {"api_key": api_key}
    if preset.base_url:
        kwargs["base_url"] = preset.base_url
    return OpenAI(**kwargs)


def chat_completion_stream(messages: list[dict[str, Any]], model_id: str | None = None) -> Iterator[str]:
    preset = get_model(model_id)
    client = _client_for_model(preset)
    stream = client.chat.completions.create(
        model=preset.model,
        messages=messages,
        stream=True,
    )
    for chunk in stream:
        choice = chunk.choices[0]
        delta = choice.delta
        if delta.content:
            yield delta.content


def chat_completion_once(messages: list[dict[str, Any]], model_id: str | None = None):
    preset = get_model(model_id)
    client = _client_for_model(preset)
    return client.chat.completions.create(
        model=preset.model,
        messages=messages,
        stream=False,
    )


def chat_model_name(model_id: str | None = None) -> str:
    return get_model(model_id).model


# Backwards compatible name for older imports (lazy, avoids crash on import
# when default model ID is misconfigured).
def _chat_model():
    return chat_model_name(default_model_id())


__all__ = [
    "APIConnectionError",
    "NotFoundError",
    "chat_completion_once",
    "chat_completion_stream",
    "chat_model_name",
]

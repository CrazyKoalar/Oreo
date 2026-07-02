from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

_CUSTOM_MODELS_FILE = Path(__file__).resolve().parents[2] / "custom_models.json"


@dataclass(frozen=True)
class ModelPreset:
    id: str
    name: str
    provider: str
    model: str
    base_url: str | None
    api_key_env: str
    api_key_default: str | None = None

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    @property
    def api_key(self) -> str | None:
        # OpenAI's Python SDK sends this value as a Bearer token. We support
        # OPENAI_ACCESS_TOKEN as an alias because some deployments name the
        # server-side credential that way. It must still be a valid OpenAI API
        # credential for https://api.openai.com/v1.
        if self.api_key_env == "OPENAI_API_KEY":
            return os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_ACCESS_TOKEN") or self.api_key_default
        return os.getenv(self.api_key_env) or self.api_key_default


def _legacy_ollama_model() -> ModelPreset:
    # Keep the old env names working while making model selection explicit.
    return ModelPreset(
        id="ollama-default",
        name=f"Ollama · {os.getenv('OREO_CHAT_MODEL', os.getenv('CHAT_MODEL', 'llama3.2'))}",
        provider="ollama",
        model=os.getenv("OREO_CHAT_MODEL", os.getenv("CHAT_MODEL", "llama3.2")),
        base_url=os.getenv("OLLAMA_BASE_URL", os.getenv("END_POINT", "http://127.0.0.1:11434/v1")),
        api_key_env="OLLAMA_API_KEY",
        api_key_default=os.getenv("API_KEY", "ollama"),
    )


def _custom_models() -> list[ModelPreset]:
    """Optional JSON extension for OpenAI-compatible providers.

    OREO_MODELS_JSON example:
    [
      {"id":"deepseek-chat","name":"DeepSeek Chat","provider":"deepseek",
       "model":"deepseek-chat","base_url":"https://api.deepseek.com/v1",
       "api_key_env":"DEEPSEEK_API_KEY"}
    ]
    """
    raw = os.getenv("OREO_MODELS_JSON", "").strip()
    if not raw:
        return []
    try:
        items = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []

    out: list[ModelPreset] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        preset = _model_from_dict(item)
        if preset:
            out.append(preset)
    return out


def _model_from_dict(item: dict[str, Any]) -> ModelPreset | None:
    required = ["id", "name", "provider", "model", "api_key_env"]
    if any(not item.get(k) for k in required):
        return None
    return ModelPreset(
        id=str(item["id"]),
        name=str(item["name"]),
        provider=str(item["provider"]),
        model=str(item["model"]),
        base_url=str(item["base_url"]) if item.get("base_url") else None,
        api_key_env=str(item["api_key_env"]),
        api_key_default=str(item["api_key_default"]) if item.get("api_key_default") else None,
    )


def _load_custom_models_from_file() -> list[ModelPreset]:
    if not _CUSTOM_MODELS_FILE.exists():
        return []
    try:
        raw = _CUSTOM_MODELS_FILE.read_text(encoding="utf-8")
        items = json.loads(raw)
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(items, list):
        return []
    out: list[ModelPreset] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        preset = _model_from_dict(item)
        if preset:
            out.append(preset)
    return out


def _save_custom_models_to_file(presets: list[ModelPreset]) -> None:
    items: list[dict[str, Any]] = []
    for p in presets:
        items.append({
            "id": p.id,
            "name": p.name,
            "provider": p.provider,
            "model": p.model,
            "base_url": p.base_url,
            "api_key_env": p.api_key_env,
            "api_key_default": p.api_key_default,
        })
    _CUSTOM_MODELS_FILE.parent.mkdir(parents=True, exist_ok=True)
    _CUSTOM_MODELS_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")


def _make_model_id(name: str) -> str:
    slug = re.sub(r"[^a-z0-9-]", "", name.lower().replace(" ", "-"))
    return f"custom-{slug}" if slug else "custom-model"


def list_custom_models() -> list[ModelPreset]:
    return _load_custom_models_from_file()


def add_custom_model(
    name: str,
    provider: str,
    model: str,
    base_url: str,
    api_key: str = "",
) -> ModelPreset:
    presets = _load_custom_models_from_file()
    model_id = _make_model_id(name)
    # Avoid duplicate id
    existing_ids = {p.id for p in presets}
    base_id = model_id
    n = 1
    while model_id in existing_ids:
        model_id = f"{base_id}-{n}"
        n += 1
    preset = ModelPreset(
        id=model_id,
        name=name,
        provider=provider,
        model=model,
        base_url=base_url,
        api_key_env="CUSTOM_MODEL_KEY",
        api_key_default=api_key or None,
    )
    presets.append(preset)
    _save_custom_models_to_file(presets)
    return preset


def update_custom_model(
    model_id: str,
    name: str,
    provider: str,
    model: str,
    base_url: str,
    api_key: str = "",
) -> ModelPreset | None:
    presets = _load_custom_models_from_file()
    for i, p in enumerate(presets):
        if p.id == model_id:
            updated = ModelPreset(
                id=model_id,
                name=name,
                provider=provider,
                model=model,
                base_url=base_url,
                api_key_env="CUSTOM_MODEL_KEY",
                api_key_default=api_key or p.api_key_default,
            )
            presets[i] = updated
            _save_custom_models_to_file(presets)
            return updated
    return None


def delete_custom_model(model_id: str) -> bool:
    presets = _load_custom_models_from_file()
    new_list = [p for p in presets if p.id != model_id]
    if len(new_list) == len(presets):
        return False
    _save_custom_models_to_file(new_list)
    return True


def model_presets() -> list[ModelPreset]:
    seen: set[str] = set()
    out: list[ModelPreset] = []
    for preset in [
        _legacy_ollama_model(),
        *_custom_models(),
        *_load_custom_models_from_file(),
    ]:
        if preset.id in seen:
            continue
        seen.add(preset.id)
        out.append(preset)
    return out


def default_model_id() -> str:
    requested = os.getenv("OREO_DEFAULT_MODEL_ID", "").strip()
    if requested:
        return requested
    return model_presets()[0].id


def list_models() -> list[dict[str, Any]]:
    default_id = default_model_id()
    return [
        {
            "id": preset.id,
            "name": preset.name,
            "provider": preset.provider,
            "model": preset.model,
            "configured": preset.configured,
            "is_default": preset.id == default_id,
        }
        for preset in model_presets()
    ]


def get_model(model_id: str | None) -> ModelPreset:
    wanted = model_id or default_model_id()
    for preset in model_presets():
        if preset.id == wanted:
            return preset
    raise KeyError(wanted)

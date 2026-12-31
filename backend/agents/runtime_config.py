from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from backend.quant_pro.paths import ensure_dir, get_project_root, get_runtime_dir, migrate_legacy_path

RUNTIME_DIR = ensure_dir(get_runtime_dir(__file__))
AGENTS_RUNTIME_DIR = ensure_dir(RUNTIME_DIR / "agents")
PROJECT_ROOT = get_project_root(__file__)
ACTIVE_AGENT_FILE = migrate_legacy_path(
    AGENTS_RUNTIME_DIR / "active_agent.json",
    [PROJECT_ROOT / "active_agent.json"],
)

DEFAULT_GEMMA4_MODEL = "mlx-community/gemma-4-e4b-it-4bit"
EXPERIMENTAL_GEMMA4_MODEL = "unsloth/gemma-4-E4B-it-UD-MLX-4bit"
# For people who have chosen nothing. A saved choice in active_agent.json always wins.
DEFAULT_AGENT_PRESET = "nepse_q"
DEFAULT_OLLAMA_MODEL = "llama3"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_OPENAI_MODEL = "gpt-6.1-terra"
DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"
# Presets whose model choice is remembered per provider in ai.json.
REMEMBERED_MODEL_PRESETS = {"ollama", "openai", "anthropic"}

AGENT_BACKEND_PRESETS: dict[str, dict[str, Any]] = {
    "nepse_q": {
        "backend": "nepse_q",
        "label": "NEPSE-Q",
        "provider_label": "nepse_q",
        "source_label": "local_nepse_q",
        "model": "",
        "fallback_backend": "",
        "trust_remote_code": False,
        "description": "Answers questions from the records by fixed rules. No AI model, no key, nothing to install.",
    },
    "ollama": {
        "backend": "ollama",
        "label": "Ollama (local)",
        "provider_label": "ollama",
        "source_label": "local_ollama",
        "model": DEFAULT_OLLAMA_MODEL,
        "ollama_host": DEFAULT_OLLAMA_HOST,
        "fallback_backend": "",
        "trust_remote_code": False,
        "description": "Local agent backend served by Ollama.",
    },
    "gemma4_mlx": {
        "backend": "gemma4_mlx",
        "label": "Gemma 4 MLX",
        "provider_label": "gemma4_mlx",
        "source_label": "local_gemma4_mlx",
        "model": DEFAULT_GEMMA4_MODEL,
        "fallback_backend": "",
        "trust_remote_code": False,
        "description": "Optional local Gemma 4 on MLX for Apple Silicon.",
    },
    "gemma4_experimental": {
        "backend": "gemma4_mlx",
        "label": "Gemma 4 MLX Experimental",
        "provider_label": "gemma4_mlx",
        "source_label": "local_gemma4_mlx",
        "model": EXPERIMENTAL_GEMMA4_MODEL,
        "fallback_backend": "",
        "trust_remote_code": False,
        "description": "Local Gemma 4 experimental MLX checkpoint.",
    },
    "openai": {
        "backend": "openai",
        "label": "OpenAI API",
        "provider_label": "openai",
        "source_label": "cloud_openai",
        "model": DEFAULT_OPENAI_MODEL,
        "fallback_backend": "",
        "trust_remote_code": False,
        "description": "OpenAI (or OpenAI-compatible) API on your own key: ./nqt-connect ai setup.",
    },
    "anthropic": {
        "backend": "anthropic",
        "label": "Claude API",
        "provider_label": "anthropic",
        "source_label": "cloud_anthropic",
        "model": DEFAULT_ANTHROPIC_MODEL,
        "fallback_backend": "",
        "trust_remote_code": False,
        "description": "Claude through the Anthropic API on your own key: ./nqt-connect ai setup. Low-cost: claude-haiku-5-5.",
    },
    "claude": {
        "backend": "claude",
        "label": "Claude CLI",
        "provider_label": "claude",
        "source_label": "local_claude",
        "model": "",
        "fallback_backend": "",
        "trust_remote_code": False,
        "description": "Claude CLI backend for built-in analysis and local chat.",
    },
}


def list_agent_backends() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, preset in AGENT_BACKEND_PRESETS.items():
        rows.append(
            {
                "id": key,
                "backend": str(preset.get("backend") or ""),
                "label": str(preset.get("label") or key),
                "provider_label": str(preset.get("provider_label") or ""),
                "source_label": str(preset.get("source_label") or ""),
                "model": str(preset.get("model") or ""),
                "fallback_backend": str(preset.get("fallback_backend") or ""),
                "description": str(preset.get("description") or ""),
            }
        )
    return rows


def _default_active_agent_config() -> dict[str, Any]:
    payload = dict(AGENT_BACKEND_PRESETS[DEFAULT_AGENT_PRESET])
    payload["selected_preset"] = DEFAULT_AGENT_PRESET
    payload["updated_at"] = time.time()
    return payload


def _write_active_agent_config(payload: dict[str, Any]) -> dict[str, Any]:
    ensure_dir(ACTIVE_AGENT_FILE.parent)
    ACTIVE_AGENT_FILE.write_text(json.dumps(payload, indent=2, default=str))
    return payload


def _served_model(backend: str, model: str) -> str:
    """A saved OpenAI model that OpenAI has shut down becomes the default one."""
    if backend != "openai":
        return model
    from backend.agents.llm_openai import served_model

    return served_model(model)


def _normalize_active_agent_config(raw: dict[str, Any] | None) -> dict[str, Any]:
    payload = dict(raw or {})
    selected_preset = str(payload.get("selected_preset") or payload.get("backend") or DEFAULT_AGENT_PRESET).strip().lower()
    base = dict(AGENT_BACKEND_PRESETS.get(selected_preset) or _default_active_agent_config())

    backend = str(payload.get("backend") or base.get("backend") or DEFAULT_AGENT_PRESET).strip().lower()
    normalized = {
        "selected_preset": selected_preset if selected_preset in AGENT_BACKEND_PRESETS else backend,
        "backend": backend,
        "label": str(payload.get("label") or base.get("label") or backend),
        "provider_label": str(payload.get("provider_label") or base.get("provider_label") or backend),
        "source_label": str(payload.get("source_label") or base.get("source_label") or backend),
        "model": _served_model(backend, str(payload.get("model") or base.get("model") or "").strip()),
        "fallback_backend": str(payload.get("fallback_backend") or base.get("fallback_backend") or "").strip().lower(),
        "trust_remote_code": bool(payload.get("trust_remote_code") if payload.get("trust_remote_code") is not None else base.get("trust_remote_code")),
        "description": str(payload.get("description") or base.get("description") or ""),
        "updated_at": float(payload.get("updated_at") or time.time()),
    }
    host = str(payload.get("ollama_host") or "").strip()  # only when set on purpose
    if host:
        normalized["ollama_host"] = host
    return normalized


def load_active_agent_config() -> dict[str, Any]:
    if not ACTIVE_AGENT_FILE.exists():
        return save_active_agent_config(_default_active_agent_config())
    try:
        payload = json.loads(ACTIVE_AGENT_FILE.read_text())
    except Exception:
        return save_active_agent_config(_default_active_agent_config())
    return _normalize_active_agent_config(payload if isinstance(payload, dict) else {})


def save_active_agent_config(config: dict[str, Any] | None) -> dict[str, Any]:
    normalized = _normalize_active_agent_config(config)
    normalized["updated_at"] = time.time()
    return _write_active_agent_config(normalized)


def set_active_agent(
    backend: str,
    *,
    model: str | None = None,
    provider_label: str | None = None,
    source_label: str | None = None,
    fallback_backend: str | None = None,
    trust_remote_code: bool | None = None,
) -> dict[str, Any]:
    clean = str(backend or "").strip().lower().replace("-", "_")
    if not clean:
        raise ValueError("backend is required")

    preset = dict(AGENT_BACKEND_PRESETS.get(clean) or {})
    if not preset and clean not in {preset["backend"] for preset in AGENT_BACKEND_PRESETS.values()}:
        raise ValueError(f"Unknown agent backend or preset: {backend}")
    if clean == "nepse_q":
        model = ""  # it has none
    if model is None and clean in REMEMBERED_MODEL_PRESETS:
        try:
            from backend.agents.ai_settings import remembered_model

            model = remembered_model(clean) or None
        except Exception:
            model = None

    payload = _normalize_active_agent_config(
        {
            "selected_preset": clean if clean in AGENT_BACKEND_PRESETS else "",
            "backend": str(preset.get("backend") or clean),
            "label": str(preset.get("label") or clean),
            "provider_label": provider_label if provider_label is not None else preset.get("provider_label"),
            "source_label": source_label if source_label is not None else preset.get("source_label"),
            "model": model if model is not None else preset.get("model"),
            "fallback_backend": fallback_backend if fallback_backend is not None else preset.get("fallback_backend"),
            "trust_remote_code": trust_remote_code if trust_remote_code is not None else preset.get("trust_remote_code"),
            "description": str(preset.get("description") or ""),
            "ollama_host": _current_ollama_host(),
        }
    )
    return save_active_agent_config(payload)


def _current_ollama_host() -> str:
    try:
        current = json.loads(ACTIVE_AGENT_FILE.read_text()) if ACTIVE_AGENT_FILE.exists() else {}
    except Exception:
        current = {}
    return str((current or {}).get("ollama_host") or "").strip() if isinstance(current, dict) else ""

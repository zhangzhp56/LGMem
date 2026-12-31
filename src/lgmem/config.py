"""Configuration loading and environment resolution for LGMem."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

import yaml


def load_config(path: Path, *, _seen: Optional[set[Path]] = None) -> Dict[str, Any]:
    path = path.resolve()
    seen = set(_seen or ())
    if path in seen:
        chain = " -> ".join(str(item) for item in [*seen, path])
        raise ValueError(f"Cyclic configuration inheritance: {chain}")
    seen.add(path)

    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a mapping in configuration file: {path}")
    payload = dict(payload)
    base_name = payload.pop("extends", None)
    if not base_name:
        return payload

    base_path = Path(str(base_name))
    if not base_path.is_absolute():
        base_path = path.parent / base_path
    merged = load_config(base_path, _seen=seen)
    merged.update(payload)
    return merged


def _from_env(config: Dict[str, Any], target: str, env_field: str, *, required: bool) -> None:
    env_name = str(config.pop(env_field, "") or "").strip()
    if not env_name:
        return
    value = os.getenv(env_name, "").strip()
    if required and not value:
        raise RuntimeError(f"Missing required environment variable: {env_name}")
    if value:
        config[target] = value


def judge_credentials(benchmark: str) -> tuple[str, str]:
    """Keep the key and endpoint together when overriding the shared judge."""
    prefixes = [f"{benchmark}_JUDGE", "JUDGE"]
    if benchmark == "BEAM":
        prefixes.append("OPENAI")  # Original BEAM fallback.
    for prefix in prefixes:
        key = os.getenv(f"{prefix}_API_KEY", "").strip()
        url = os.getenv(f"{prefix}_BASE_URL", "").strip()
        if key or url:
            return key, url
    return "", ""


def resolve_provider(provider: str, base_url: str, model: str) -> str:
    """Keep server-specific chat options off unrelated endpoints."""
    provider = provider.strip().lower()
    if provider in {"openai", "vllm", "compatible"}:
        return provider
    if provider != "auto":
        raise ValueError("LGMEM_PROVIDER must be auto, openai, vllm or compatible")
    host = urlsplit(base_url).hostname
    if host == "api.openai.com":
        return "openai"
    if host in {"localhost", "127.0.0.1", "::1"} and "qwen" in model.lower():
        return "vllm"
    return "compatible"


def resolve_runtime_config(
    config: Dict[str, Any],
    *,
    model: Optional[str] = None,
    dataset_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
    limit: int = 0,
) -> Dict[str, Any]:
    resolved = dict(config)
    # Never take a key from one provider and an endpoint from another.
    env_pair = (resolved.get("llm_api_key_env"), resolved.get("llm_base_url_env"))
    if env_pair == ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
        legacy = ("LGMEM_API_KEY", "LGMEM_BASE_URL")
        if not all(os.getenv(k, "").strip() for k in env_pair) and all(os.getenv(k, "").strip() for k in legacy):
            resolved["llm_api_key_env"], resolved["llm_base_url_env"] = legacy
    _from_env(resolved, "llm_api_key", "llm_api_key_env", required=True)
    _from_env(resolved, "llm_base_url", "llm_base_url_env", required=True)

    model_override = model or os.getenv("MODEL_NAME", "").strip() or os.getenv("LGMEM_MODEL", "").strip()
    if model_override:
        resolved["llm_model"] = model_override
    resolved["llm_provider"] = resolve_provider(
        os.getenv("LGMEM_PROVIDER", "").strip() or resolved.get("llm_provider", "auto"),
        resolved.get("llm_base_url") or resolved.get("answer_base_url") or "http://127.0.0.1:8000/v1",
        resolved.get("llm_model") or resolved.get("answer_model") or "",
    )
    if dataset_path is not None:
        resolved["dataset_path"] = str(dataset_path.resolve())
    if output_path is not None:
        resolved["output_path"] = str(output_path.resolve())
    if limit:
        if limit < 1:
            raise ValueError("--limit must be positive")
        resolved["start_idx"] = 0
        resolved["end_idx"] = limit
    return resolved


def sanitized_config(config: Dict[str, Any]) -> Dict[str, Any]:
    safe = dict(config)
    for name in ("llm_api_key", "answer_api_key", "llm_base_url", "answer_base_url"):
        if name in safe:
            safe[name] = "<redacted>"
    return safe

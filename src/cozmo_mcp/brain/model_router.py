"""
model_router.py — Local-first LLM & VLM router driven by models.json.

Supports Ollama, MLX, and Strata (OpenAI-compatible) endpoints defined in
models.json, with automatic fallback from host.docker.internal to 127.0.0.1
when running directly on the host machine.
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_MODELS_JSON = Path(__file__).resolve().parents[3] / "models.json"
DEFAULT_PROVIDER_ORDER = ("llama_cpp", "strata", "ollama", "mlx", "strata_hand_config")


def load_models_config(path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load providers configuration from models.json (returns {} if missing)."""
    env_path = os.environ.get("COZMO_MODELS_JSON")
    cfg_path = Path(path or env_path or DEFAULT_MODELS_JSON)
    if not cfg_path.is_file() and not path and not env_path:
        cwd_cfg = Path.cwd() / "models.json"
        if cwd_cfg.is_file():
            cfg_path = cwd_cfg
    if not cfg_path.is_file():
        return {}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _candidate_base_urls(base_url: str) -> List[str]:
    """Return candidate URLs, falling back from host.docker.internal to 127.0.0.1."""
    clean = base_url.strip().rstrip("/")
    urls = [clean]
    if "host.docker.internal" in clean:
        urls.append(clean.replace("host.docker.internal", "127.0.0.1"))
    return urls


def _http_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    api_key: Optional[str] = None,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Perform a GET or POST JSON request using stdlib urllib."""
    headers: Dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST" if payload is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _probe_openai_models(base_url: str, api_key: Optional[str] = None, timeout: float = 1.5) -> Optional[List[str]]:
    """Return model IDs served at <base_url>/models, or None if unreachable."""
    for candidate in _candidate_base_urls(base_url):
        try:
            data = _http_json(f"{candidate}/models", api_key=api_key, timeout=timeout)
            items = data.get("data") or []
            ids = [str(m.get("id", "")) for m in items if m.get("id")]
            if ids:
                return ids
        except Exception:
            continue
    return None


def _resolve_reachable_url(base_url: str, api_key: Optional[str] = None, timeout: float = 1.5) -> Optional[str]:
    """Return the first reachable candidate base URL for a provider."""
    for candidate in _candidate_base_urls(base_url):
        try:
            _http_json(f"{candidate}/models", api_key=api_key, timeout=timeout)
            return candidate
        except Exception:
            continue
    return None


def _vision_score(model_entry: Dict[str, Any]) -> int:
    inputs = model_entry.get("input") or []
    mid = str(model_entry.get("id", "")).lower()
    if "image" in inputs:
        return 3
    if "-vl" in mid or "vision" in mid:
        return 2
    if "omni" in mid:
        return 1
    return 0


def _is_vision_model(model_entry: Dict[str, Any]) -> bool:
    return _vision_score(model_entry) > 0


def _is_embed_model(model_entry: Dict[str, Any]) -> bool:
    mid = str(model_entry.get("id", "")).lower()
    return "embed" in mid


def list_configured_providers(config: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """Return the providers map from models.json."""
    cfg = config if config is not None else load_models_config()
    providers = cfg.get("providers")
    return providers if isinstance(providers, dict) else {}


def select_backend(
    role: str = "brain",
    preferred_provider: Optional[str] = None,
    preferred_model: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    probe: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Select a local model backend for the given role ('brain' or 'vision').

    Returns a dict: {provider, model, base_url, api_key, compat, vision} or None.
    """
    providers = list_configured_providers(config)
    if not providers:
        return None

    order: List[str] = []
    if preferred_provider and preferred_provider in providers:
        order.append(preferred_provider)
    else:
        for p in DEFAULT_PROVIDER_ORDER:
            if p in providers and p not in order:
                order.append(p)
        for p in providers:
            if p not in order:
                order.append(p)

    for pname in order:
        pinfo = providers.get(pname) or {}
        base_url = str(pinfo.get("baseUrl", "")).strip()
        api_key = str(pinfo.get("apiKey", "")).strip() or None
        compat = pinfo.get("compat") if isinstance(pinfo.get("compat"), dict) else {}
        models = pinfo.get("models") or []
        if not base_url or not models:
            continue

        # Filter models by role
        candidates: List[Dict[str, Any]] = []
        for m in models:
            if not isinstance(m, dict) or not m.get("id"):
                continue
            if _is_embed_model(m):
                continue
            if role == "vision" and not _is_vision_model(m):
                continue
            candidates.append(m)

        if role == "vision":
            candidates.sort(key=_vision_score, reverse=True)

        if preferred_model:
            matched = [m for m in candidates if m.get("id") == preferred_model]
            if matched:
                candidates = matched
            elif preferred_provider == pname:
                candidates = [{"id": preferred_model}]

        if not candidates:
            continue

        chosen_url = base_url.rstrip("/")
        chosen_model = str(candidates[0]["id"])
        is_vision = _is_vision_model(candidates[0])

        if probe:
            live_url = None
            live_ids: Optional[List[str]] = None
            for cand_url in _candidate_base_urls(base_url):
                ids = _probe_openai_models(cand_url, api_key=api_key, timeout=1.5)
                if ids is not None:
                    live_url = cand_url
                    live_ids = ids
                    break
            if live_url is None:
                continue
            chosen_url = live_url
            if live_ids:
                for c in candidates:
                    if c["id"] in live_ids:
                        chosen_model = str(c["id"])
                        is_vision = _is_vision_model(c)
                        break

        return {
            "provider": pname,
            "model": chosen_model,
            "base_url": chosen_url,
            "api_key": api_key,
            "compat": compat,
            "vision": is_vision,
        }

    return None


def chat_completion(
    messages: List[Dict[str, Any]],
    backend: Dict[str, Any],
    temperature: float = 0.6,
    max_tokens: int = 400,
    timeout: float = 30.0,
) -> str:
    """Call an OpenAI-compatible /chat/completions endpoint and return message text."""
    payload: Dict[str, Any] = {
        "model": backend["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    compat = backend.get("compat") or {}
    if compat.get("supportsReasoningEffort", True):
        payload["reasoning_effort"] = compat.get("reasoningEffort", "none")
    url = f"{backend['base_url'].rstrip('/')}/chat/completions"
    data = _http_json(url, payload=payload, api_key=backend.get("api_key"), timeout=timeout)
    choices = data.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content") or ""
    # Strip <think>...</think> reasoning blocks if a reasoning model emits them
    if "</think>" in content:
        content = content.split("</think>", 1)[-1]
    return content.strip()


def describe_image_sequence(
    images: List[Any],
    prompt: str,
    backend: Dict[str, Any],
    max_tokens: int = 120,
    timeout: float = 30.0,
) -> Optional[str]:
    """Encode sequential PIL Images as JPEG base64 frames and query a vision backend."""
    if not images:
        return None
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    for image in images:
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    messages = [{"role": "user", "content": content}]
    try:
        text = chat_completion(messages, backend=backend, temperature=0.3, max_tokens=max_tokens, timeout=timeout)
        return text or None
    except Exception:
        return None


def describe_image(
    image: Any,
    prompt: str,
    backend: Dict[str, Any],
    max_tokens: int = 120,
    timeout: float = 25.0,
) -> Optional[str]:
    """Encode a PIL Image as JPEG base64 and query a vision-capable local backend."""
    return describe_image_sequence([image], prompt, backend=backend, max_tokens=max_tokens, timeout=timeout)

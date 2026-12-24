"""Centralized runtime configuration, dynamic CCAD model discovery, and live workshop controls."""

import json
import os
import threading
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit, urlunsplit

import requests

from modules.secrets import get_secret

DEFAULT_LLM_API_URL = "https://litellm.ccad.unc.edu.ar/v1/chat/completions"
DEFAULT_CHATBOT_MODEL = "vllm/gemma4-26b"
DEFAULT_CLINICAL_MODEL = "vllm/gemma4-26b"
DEFAULT_COMPARISON_MODELS = [
    "vllm/gemma4-26b",
    "vllm/qwen4-35b",
    "vllm/inkling2-mini",
]
DEFAULT_TYPICAL_PHRASES_MODELS = [
    "vllm/gemma4-26b",
    "vllm/qwen4-35b",
    "vllm/inkling2-mini",
]

NON_CHAT_PREFIXES = ("tei/",)
NON_CHAT_SUBSTRINGS = ("embed", "rerank", "whisper", "tts", "moderation", "all-proxy-models", "all-team-models")

ALL_TAB_IDS = [
    "clinical_chatbot_tab",
    "typical_phrases_tab",
    "chatbot_tab",
    "ambiguous_references_tab",
    "cvqa_tab",
    "validator_tab",
    "typical_phrases_validator_tab",
    "logs_data_tab",
]

WORKSHOP_CONFIG_PATH = os.getenv(
    "EDIA_WORKSHOP_CONFIG_PATH", "./logs/workshop_config.json"
)
MODEL_DISCOVERY_TTL_SECONDS = int(os.getenv("EDIA_MODEL_DISCOVERY_TTL_SECONDS", "300"))

_CONFIG_LOCK = threading.Lock()
_WORKSHOP_CFG_CACHE: Dict[str, Any] = {"mtime_ns": -1, "data": None}
_DISCOVERY_LOCK = threading.Lock()
_DISCOVERED_CACHE: Dict[str, Any] = {
    "fetched_at": 0.0,
    "models": [],
    "error": None,
}


def get_llm_api_url() -> str:
    return os.getenv("EDIA_LLM_API_URL", DEFAULT_LLM_API_URL).strip()


def get_llm_models_url() -> str:
    explicit = os.getenv("EDIA_LLM_MODELS_URL", "").strip()
    if explicit:
        return explicit
    parts = urlsplit(get_llm_api_url())
    path = parts.path or ""
    if "/chat/completions" in path:
        models_path = path.replace("/chat/completions", "/models")
    else:
        models_path = "/api/models"
    return urlunsplit((parts.scheme, parts.netloc, models_path, "", ""))


def _is_chat_model(model_id: str) -> bool:
    low = model_id.strip().lower()
    if not low:
        return False
    if any(low.startswith(p) for p in NON_CHAT_PREFIXES):
        return False
    if any(sub in low for sub in NON_CHAT_SUBSTRINGS):
        return False
    excluded = [
        x.strip().lower()
        for x in os.getenv("EDIA_MODEL_EXCLUDE", "").split(",")
        if x.strip()
    ]
    if low in excluded:
        return False
    return True


def discover_available_chat_models(
    force_refresh: bool = False, timeout: int = 10
) -> List[str]:
    """Query CCAD /api/models (TTL-cached) and return currently served chat model IDs."""
    now = time.monotonic()
    with _DISCOVERY_LOCK:
        if (
            not force_refresh
            and _DISCOVERED_CACHE["fetched_at"] > 0
            and (now - _DISCOVERED_CACHE["fetched_at"]) < MODEL_DISCOVERY_TTL_SECONDS
        ):
            return list(_DISCOVERED_CACHE["models"])

    url = get_llm_models_url()
    token = get_secret("OLLAMA_API_KEY", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    discovered: Optional[List[str]] = None
    err_msg: Optional[str] = None
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
        raw_items = payload.get("data") if isinstance(payload, dict) else payload
        if isinstance(raw_items, list):
            seen: List[str] = []
            for item in raw_items:
                mid = item.get("id") if isinstance(item, dict) else str(item)
                if mid and _is_chat_model(mid) and mid not in seen:
                    seen.append(mid)
            discovered = seen
        else:
            err_msg = "Unexpected /api/models response format"
    except Exception as exc:
        err_msg = str(exc)[:200]

    with _DISCOVERY_LOCK:
        _DISCOVERED_CACHE["fetched_at"] = time.monotonic()
        _DISCOVERED_CACHE["error"] = err_msg
        if discovered is not None and len(discovered) > 0:
            _DISCOVERED_CACHE["models"] = discovered
        return list(_DISCOVERED_CACHE["models"])


def _parse_model_list(env_var: str, default: List[str]) -> List[str]:
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return list(default)
    items = [m.strip() for m in raw.split(",") if m.strip()]
    return items or list(default)


def get_chatbot_model() -> str:
    return os.getenv("EDIA_CHATBOT_MODEL", DEFAULT_CHATBOT_MODEL).strip()


def get_clinical_model() -> str:
    return os.getenv("EDIA_CLINICAL_MODEL", DEFAULT_CLINICAL_MODEL).strip()


def get_comparison_models() -> List[str]:
    return _parse_model_list("EDIA_COMPARISON_MODELS", DEFAULT_COMPARISON_MODELS)


def get_typical_phrases_models() -> List[str]:
    return _parse_model_list(
        "EDIA_TYPICAL_PHRASES_MODELS", DEFAULT_TYPICAL_PHRASES_MODELS
    )


def _resolve_single(preferred: str, live_models: List[str]) -> str:
    if not live_models:
        return preferred
    if preferred in live_models:
        return preferred
    return live_models[0]


def _resolve_ordered(preferred_list: List[str], live_models: List[str]) -> List[str]:
    if not live_models:
        return list(preferred_list)
    live_set = set(live_models)
    ordered = [m for m in preferred_list if m in live_set]
    for m in live_models:
        if m not in ordered:
            ordered.append(m)
    return ordered


def resolve_chatbot_model(force_refresh: bool = False) -> str:
    live = discover_available_chat_models(force_refresh=force_refresh)
    return _resolve_single(get_chatbot_model(), live)


def resolve_clinical_model(force_refresh: bool = False) -> str:
    live = discover_available_chat_models(force_refresh=force_refresh)
    return _resolve_single(get_clinical_model(), live)


def resolve_comparison_models(force_refresh: bool = False) -> List[str]:
    live = discover_available_chat_models(force_refresh=force_refresh)
    return _resolve_ordered(get_comparison_models(), live)


def resolve_typical_phrases_models(force_refresh: bool = False) -> List[str]:
    live = discover_available_chat_models(force_refresh=force_refresh)
    return _resolve_ordered(get_typical_phrases_models(), live)


def get_all_configured_models(force_refresh: bool = False) -> List[str]:
    live = discover_available_chat_models(force_refresh=force_refresh)
    seen: List[str] = []
    for m in (
        [_resolve_single(get_chatbot_model(), live), _resolve_single(get_clinical_model(), live)]
        + _resolve_ordered(get_comparison_models(), live)
        + _resolve_ordered(get_typical_phrases_models(), live)
    ):
        if m and m not in seen:
            seen.append(m)
    return seen


def get_model_discovery_info(force_refresh: bool = False) -> Dict[str, Any]:
    live = discover_available_chat_models(force_refresh=force_refresh)
    with _DISCOVERY_LOCK:
        err = _DISCOVERED_CACHE["error"]
    return {
        "models_url": get_llm_models_url(),
        "ttl_seconds": MODEL_DISCOVERY_TTL_SECONDS,
        "live_chat_models": live,
        "discovery_error": err,
        "resolved": {
            "chatbot": _resolve_single(get_chatbot_model(), live),
            "clinical": _resolve_single(get_clinical_model(), live),
            "comparison": _resolve_ordered(get_comparison_models(), live),
            "typical_phrases": _resolve_ordered(get_typical_phrases_models(), live),
        },
    }


def _default_workshop_config() -> Dict[str, Any]:
    raw_tabs = os.getenv("EDIA_ENABLED_TABS", "").strip()
    if raw_tabs:
        enabled = [t.strip() for t in raw_tabs.split(",") if t.strip() in ALL_TAB_IDS]
    else:
        enabled = list(ALL_TAB_IDS)
    return {
        "enabled_tabs": enabled or list(ALL_TAB_IDS),
        "banner_md": os.getenv("EDIA_BANNER_MD", "").strip(),
    }


def get_workshop_config() -> Dict[str, Any]:
    """Read live workshop toggles (mtime-cached in memory so 200+ concurrent loads avoid disk I/O)."""
    defaults = _default_workshop_config()
    with _CONFIG_LOCK:
        if not os.path.exists(WORKSHOP_CONFIG_PATH):
            _WORKSHOP_CFG_CACHE["mtime_ns"] = -1
            _WORKSHOP_CFG_CACHE["data"] = None
            return defaults
        try:
            mtime_ns = os.stat(WORKSHOP_CONFIG_PATH).st_mtime_ns
            if _WORKSHOP_CFG_CACHE["mtime_ns"] == mtime_ns and _WORKSHOP_CFG_CACHE["data"] is not None:
                return dict(_WORKSHOP_CFG_CACHE["data"])
            with open(WORKSHOP_CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return defaults
            enabled = data.get("enabled_tabs")
            if isinstance(enabled, list):
                valid = [t for t in enabled if t in ALL_TAB_IDS]
                defaults["enabled_tabs"] = valid
            if isinstance(data.get("banner_md"), str):
                defaults["banner_md"] = data["banner_md"].strip()
            _WORKSHOP_CFG_CACHE["mtime_ns"] = mtime_ns
            _WORKSHOP_CFG_CACHE["data"] = dict(defaults)
            return defaults
        except Exception:
            return defaults


def save_workshop_config(enabled_tabs: List[str], banner_md: str) -> Dict[str, Any]:
    """Persist live workshop controls atomically (no pod restart required)."""
    payload = {
        "enabled_tabs": [t for t in enabled_tabs if t in ALL_TAB_IDS],
        "banner_md": (banner_md or "").strip(),
    }
    with _CONFIG_LOCK:
        parent = os.path.dirname(WORKSHOP_CONFIG_PATH) or "."
        os.makedirs(parent, exist_ok=True)
        tmp = f"{WORKSHOP_CONFIG_PATH}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, WORKSHOP_CONFIG_PATH)
    return payload


def check_all_models(timeout: int = 20, force_refresh: bool = True) -> List[Dict[str, Any]]:
    """Ping every resolved CCAD LLM model and return status + latency."""
    api_url = get_llm_api_url()
    token = get_secret("OLLAMA_API_KEY", "")
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    results: List[Dict[str, Any]] = []
    for model in get_all_configured_models(force_refresh=force_refresh):
        t0 = time.monotonic()
        try:
            resp = requests.post(
                api_url,
                headers=headers,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "Reply with OK"}],
                    "max_tokens": 128,
                    "temperature": 0,
                },
                timeout=timeout,
            )
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            if resp.status_code == 200:
                body = resp.json()
                msg = body.get("choices", [{}])[0].get("message", {}) or {}
                reply = (msg.get("content") or msg.get("reasoning_content") or "").strip()
                results.append(
                    {
                        "model": model,
                        "ok": True,
                        "status_code": 200,
                        "latency_ms": elapsed_ms,
                        "reply": reply[:60],
                        "error": None,
                    }
                )
            else:
                results.append(
                    {
                        "model": model,
                        "ok": False,
                        "status_code": resp.status_code,
                        "latency_ms": elapsed_ms,
                        "reply": "",
                        "error": resp.text[:200],
                    }
                )
        except Exception as exc:
            elapsed_ms = int((time.monotonic() - t0) * 1000)
            results.append(
                {
                    "model": model,
                    "ok": False,
                    "status_code": None,
                    "latency_ms": elapsed_ms,
                    "reply": "",
                    "error": str(exc)[:200],
                }
            )
    return results

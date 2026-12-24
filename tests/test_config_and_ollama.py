"""Tests for dynamic CCAD/LiteLLM model discovery, workshop controls, and retry resilience."""

from unittest.mock import MagicMock, patch
import pytest
import requests

import modules.config as cfg
from modules.module_ollama import ModelWrapper, post_chat_completion


def test_dynamic_model_discovery_filters_non_chat_and_resolves_priority(monkeypatch):
    monkeypatch.setenv("EDIA_CHATBOT_MODEL", "vllm/gemma4-26b")
    monkeypatch.setenv("EDIA_CLINICAL_MODEL", "vllm/gemma4-26b")
    monkeypatch.setenv("EDIA_COMPARISON_MODELS", "vllm/gemma4-26b,vllm/missing-model")
    monkeypatch.delenv("EDIA_MODEL_EXCLUDE", raising=False)

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "data": [
            {"id": "vllm/qwen4-35b"},
            {"id": "tei/bge-m3"},
            {"id": "tei/bge-rerank"},
            {"id": "all-proxy-models"},
            {"id": "all-team-models"},
            {"id": "text-embedding-3-small"},
            {"id": "vllm/gemma4-26b"},
            {"id": "vllm/inkling2-mini"},
        ]
    }

    with patch("modules.config.requests.get", return_value=mock_resp):
        live = cfg.discover_available_chat_models(force_refresh=True)
        assert live == ["vllm/qwen4-35b", "vllm/gemma4-26b", "vllm/inkling2-mini"]
        assert cfg.resolve_chatbot_model() == "vllm/gemma4-26b"
        assert cfg.resolve_comparison_models() == [
            "vllm/gemma4-26b",
            "vllm/qwen4-35b",
            "vllm/inkling2-mini",
        ]


def test_dynamic_model_discovery_auto_fallback_when_preferred_removed(monkeypatch):
    monkeypatch.setenv("EDIA_CHATBOT_MODEL", "vllm/retired-model")
    monkeypatch.setenv("EDIA_CLINICAL_MODEL", "vllm/retired-model")

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {"data": [{"id": "vllm/brand-new-model"}]}

    with patch("modules.config.requests.get", return_value=mock_resp):
        live = cfg.discover_available_chat_models(force_refresh=True)
        assert live == ["vllm/brand-new-model"]
        assert cfg.resolve_chatbot_model() == "vllm/brand-new-model"
        assert cfg.resolve_clinical_model() == "vllm/brand-new-model"


def test_workshop_config_save_and_mtime_cache(tmp_path, monkeypatch):
    cfg_path = tmp_path / "workshop_config.json"
    monkeypatch.setattr(cfg, "WORKSHOP_CONFIG_PATH", str(cfg_path))
    monkeypatch.setitem(cfg._WORKSHOP_CFG_CACHE, "mtime_ns", -1)
    monkeypatch.setitem(cfg._WORKSHOP_CFG_CACHE, "data", None)

    initial = cfg.get_workshop_config()
    assert len(initial["enabled_tabs"]) == len(cfg.ALL_TAB_IDS)

    saved = cfg.save_workshop_config(["clinical_chatbot_tab", "invalid_tab"], "**Workshop**")
    assert saved == {"enabled_tabs": ["clinical_chatbot_tab"], "banner_md": "**Workshop**"}

    loaded = cfg.get_workshop_config()
    assert loaded == saved


def test_model_wrapper_retries_on_503_and_handles_reasoning_content():
    fail_503 = MagicMock()
    fail_503.status_code = 503

    ok_200 = MagicMock()
    ok_200.status_code = 200
    ok_200.raise_for_status.return_value = None
    ok_200.json.return_value = {
        "choices": [{"message": {"content": None, "reasoning_content": "Thought answer"}}]
    }

    with patch("modules.module_ollama.requests.post", side_effect=[fail_503, ok_200]) as m_post, \
         patch("modules.module_ollama.time.sleep", return_value=None):
        wrapper = ModelWrapper(token="sk-test", model="vllm/qwen4-35b")
        out = wrapper.chat_with_model("sys", "hello")
        assert out["content"] == "Thought answer"
        assert m_post.call_count == 2


def test_post_chat_completion_retries_timeout_then_succeeds():
    ok_200 = MagicMock()
    ok_200.status_code = 200
    ok_200.raise_for_status.return_value = None
    ok_200.json.return_value = {"choices": [{"message": {"content": "OK"}}]}

    with patch(
        "modules.module_ollama.requests.post",
        side_effect=[requests.exceptions.Timeout("timed out"), ok_200],
    ) as m_post, patch("modules.module_ollama.time.sleep", return_value=None):
        res = post_chat_completion("https://example/v1/chat/completions", {}, {}, max_retries=2)
        assert res["choices"][0]["message"]["content"] == "OK"
        assert m_post.call_count == 2


def test_post_chat_completion_does_not_retry_401():
    unauth = MagicMock()
    unauth.status_code = 401
    unauth.raise_for_status.side_effect = requests.exceptions.HTTPError("401 Unauthorized")

    with patch("modules.module_ollama.requests.post", return_value=unauth) as m_post, \
         patch("modules.module_ollama.time.sleep", return_value=None):
        with pytest.raises(requests.exceptions.HTTPError):
            post_chat_completion("https://example/v1/chat/completions", {}, {}, max_retries=2)
        assert m_post.call_count == 1

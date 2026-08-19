from __future__ import annotations

from core.config import Environment, get_settings


def test_default_settings_load():
    get_settings.cache_clear()
    settings = get_settings()
    assert settings.arip_env is Environment.DEVELOPMENT
    assert settings.retrieval_top_k > 0
    assert settings.rerank_top_k <= settings.retrieval_top_k


def test_settings_env_override(tmp_settings):
    assert tmp_settings.arip_env is Environment.TEST

"""Tests for Tavily search client, URL normalization, ranking, and research fallback."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import bwa_backend
from bwa_backend import ConfigurationError, ProviderError, _normalize_url, _rank_and_cap_raw_results, _tavily_search, research_node


def test_tavily_search_uses_tavily_client_and_truncates(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly_test_key")

    class FakeTavilyClient:
        def __init__(self, api_key):
            self.api_key = api_key

        def search(self, **kwargs):
            assert kwargs["max_results"] == 4
            return {
                "results": [
                    {
                        "title": "A" * 200,
                        "url": "https://example.com/post",
                        "content": "B" * 600,
                        "published_date": "2026-11-20",
                        "score": 0.92,
                    },
                    {"title": "Empty URL", "url": ""},
                ]
            }

    monkeypatch.setattr("tavily.TavilyClient", FakeTavilyClient)
    out = _tavily_search("langgraph", max_results=4)
    assert len(out) == 1
    assert len(out[0]["title"]) <= bwa_backend.MAX_RAW_TITLE_CHARS
    assert len(out[0]["snippet"]) <= bwa_backend.MAX_RAW_SNIPPET_CHARS
    assert out[0]["score"] == 0.92


def test_tavily_search_wraps_client_errors_in_provider_error(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly_test_key")

    class FailingClient:
        def __init__(self, api_key):
            pass

        def search(self, **kwargs):
            raise RuntimeError("401 Unauthorized")

    monkeypatch.setattr("tavily.TavilyClient", FailingClient)
    with pytest.raises(ProviderError) as exc_info:
        _tavily_search("langgraph")
    assert exc_info.value.provider == "tavily"


def test_normalize_url_strips_tracking_params_and_trailing_slash():
    u1 = _normalize_url("HTTPS://Example.com/blog/post/?utm_source=x&id=42&fbclid=abc#sec")
    u2 = _normalize_url("https://example.com/blog/post?id=42")
    assert u1 == u2 == "https://example.com/blog/post?id=42"


def test_rank_and_cap_raw_results_prefers_higher_score_and_recency():
    items = [
        {"url": "https://a.com/1?utm_source=x", "score": 0.4, "published_at": "2026-11-01"},
        {"url": "https://a.com/1", "score": 0.8, "published_at": "2026-11-01"},
        {"url": "https://b.com/2", "score": 0.9, "published_at": "2026-11-10"},
        {"url": "https://c.com/3", "score": 0.2, "published_at": "2026-11-20"},
    ]
    ranked = _rank_and_cap_raw_results(items, max_items=2)
    assert [r["url"] for r in ranked] == ["https://b.com/2", "https://a.com/1"]


def test_research_node_degrades_gracefully_in_hybrid_without_tavily_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    res = research_node({"queries": ["langgraph"], "mode": "hybrid", "as_of": "2026-11-30", "recency_days": 45})
    assert res == {"evidence": []}

    with pytest.raises(ConfigurationError):
        research_node({"queries": ["langgraph"], "mode": "open_book", "as_of": "2026-11-30", "recency_days": 7})

"""Tests for custom error hierarchy and provider/config error mapping."""
from __future__ import annotations

import bwa_backend
from bwa_backend import (
    BlogWriterError,
    ConfigurationError,
    ProviderError,
    ValidationError,
)


def test_exception_hierarchy():
    assert issubclass(ConfigurationError, BlogWriterError)
    assert issubclass(ValidationError, BlogWriterError)
    assert issubclass(ProviderError, BlogWriterError)
    assert issubclass(BlogWriterError, RuntimeError)


def test_provider_error_prefixes_provider_name():
    err = ProviderError("cloudflare", "HTTP 502")
    assert err.provider == "cloudflare"
    assert "[cloudflare]" in str(err)


def test_missing_tavily_key_raises_configuration_error(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    try:
        bwa_backend._tavily_search("langgraph")
        assert False, "Expected ConfigurationError"
    except ConfigurationError as exc:
        assert "TAVILY_API_KEY" in str(exc)


def test_missing_cloudflare_key_raises_configuration_error(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    try:
        bwa_backend._cloudflare_generate_image_bytes("diagram")
        assert False, "Expected ConfigurationError"
    except ConfigurationError as exc:
        assert "CLOUDFLARE_ACCOUNT_ID" in str(exc)

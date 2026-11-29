"""Tests for configuration inspection and lazy Groq initialization."""
from __future__ import annotations

import importlib
import sys

import bwa_backend
from bwa_backend import ConfigurationError, validate_config


def test_validate_config_does_not_leak_secrets(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_value")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly_secret_value")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc_secret")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok_secret")

    status = validate_config()
    assert status["groq_configured"] is True
    assert status["tavily_configured"] is True
    assert status["cloudflare_configured"] is True
    assert "secret" not in str(status)


def test_get_llm_raises_configuration_error_when_missing_key(monkeypatch):
    orig_llm = bwa_backend.llm
    try:
        bwa_backend.llm = None
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        try:
            bwa_backend.get_llm()
            assert False, "Expected ConfigurationError"
        except ConfigurationError as exc:
            assert "GROQ_API_KEY" in str(exc)
    finally:
        bwa_backend.llm = orig_llm


def test_backend_imports_cleanly_without_groq_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **kw: False)
    saved = sys.modules.pop("bwa_backend", None)
    try:
        mod = importlib.import_module("bwa_backend")
        assert mod.app is not None
        assert mod.llm is None
    finally:
        if saved is not None:
            sys.modules["bwa_backend"] = saved


def test_configurable_output_and_images_dirs(monkeypatch, tmp_path):
    out_dir = tmp_path / "blogs"
    img_dir = tmp_path / "assets"
    monkeypatch.setenv("BWA_OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("BWA_IMAGES_DIR", str(img_dir))

    assert bwa_backend.get_output_dir() == out_dir
    assert out_dir.exists()
    assert bwa_backend.get_images_dir() == img_dir

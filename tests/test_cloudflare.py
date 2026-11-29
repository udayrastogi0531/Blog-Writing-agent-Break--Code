"""Tests for Cloudflare FLUX image generation, extension alignment, and retries."""
from __future__ import annotations

import base64
from types import SimpleNamespace

import pytest

import bwa_backend
from bwa_backend import (
    Plan,
    ProviderError,
    Task,
    ValidationError,
    _cloudflare_generate_image_bytes,
    _detect_image_extension,
    _get_flux_steps,
    _sanitize_image_prompt,
    generate_and_place_images,
)


def test_detect_image_extension_magic_bytes():
    assert _detect_image_extension(b"\x89PNG\r\n\x1a\n123") == "png"
    assert _detect_image_extension(b"\xff\xd8\xff\xe0123") == "jpg"
    assert _detect_image_extension(b"RIFF1234WEBP") == "webp"
    assert _detect_image_extension(b"<html>bad</html>") is None


def test_generate_and_place_images_aligns_jpeg_extension(monkeypatch, tmp_path):
    out_dir = tmp_path / "out"
    img_dir = tmp_path / "imgs"
    monkeypatch.setenv("BWA_OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("BWA_IMAGES_DIR", str(img_dir))

    jpeg_bytes = b"\xff\xd8\xff\xe0" + b"0" * 100
    monkeypatch.setattr("bwa_backend._cloudflare_generate_image_bytes", lambda p: jpeg_bytes)

    plan = Plan(
        blog_title="Ext Align",
        audience="Devs",
        tone="Clear",
        tasks=[Task(id=1, title="S1", goal="g", bullets=["1", "2", "3"], target_words=150)],
    )
    state = {
        "topic": "Ext Align",
        "mode": "closed_book",
        "as_of": "2026-11-30",
        "plan": plan,
        "evidence": [],
        "merged_md": "# Ext Align\n\n## S1\n\n[[IMAGE_1]]\n",
        "md_with_placeholders": "# Ext Align\n\n## S1\n\n[[IMAGE_1]]\n",
        "image_specs": [
            {
                "placeholder": "[[IMAGE_1]]",
                "filename": "arch_flow.png",
                "alt": "Arch",
                "caption": "Architecture",
                "prompt": "Diagram",
            }
        ],
    }
    res = generate_and_place_images(state)
    assert (img_dir / "arch_flow.jpg").exists()
    assert "images/arch_flow.jpg" in res["final"]


def test_cloudflare_retries_on_503_then_succeeds(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok")
    monkeypatch.setattr("bwa_backend.time.sleep", lambda *_: None)

    png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 50).decode()
    calls = {"n": 0}

    def fake_post(url, json, headers, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(ok=False, status_code=503, text="Service Unavailable")
        return SimpleNamespace(
            ok=True,
            status_code=200,
            json=lambda: {"success": True, "result": {"image": png_b64}},
        )

    monkeypatch.setattr("bwa_backend.requests.post", fake_post)
    out = _cloudflare_generate_image_bytes("diagram")
    assert calls["n"] == 2
    assert out.startswith(b"\x89PNG")


def test_cloudflare_does_not_retry_401_and_hides_token(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "super_secret_token_999")
    calls = {"n": 0}

    def fake_post(url, json, headers, timeout):
        calls["n"] += 1
        return SimpleNamespace(ok=False, status_code=401, text="Unauthorized")

    monkeypatch.setattr("bwa_backend.requests.post", fake_post)
    with pytest.raises(ProviderError) as exc_info:
        _cloudflare_generate_image_bytes("diagram")
    assert calls["n"] == 1
    assert "super_secret_token_999" not in str(exc_info.value)


def test_flux_steps_clamping_and_prompt_sanitization(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_FLUX_STEPS", "25")
    assert _get_flux_steps() == 8
    monkeypatch.setenv("CLOUDFLARE_FLUX_STEPS", "bad")
    assert _get_flux_steps() == 4

    assert _sanitize_image_prompt("line1\n\x00\tline2") == "line1 line2"
    with pytest.raises(ValidationError):
        _sanitize_image_prompt("   \n  ")

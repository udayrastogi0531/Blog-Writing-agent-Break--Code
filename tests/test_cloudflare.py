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
    _cloudflare_generate_image_bytes,
    _detect_image_extension,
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

"""Tests for worker markdown post-processing and reducer helpers."""
from __future__ import annotations

from bwa_backend import _clean_section_markdown


def test_clean_section_markdown_strips_outer_fence_and_normalizes_h1():
    raw = "```markdown\n# Overview\n\nBody paragraph.\n```"
    cleaned = _clean_section_markdown(raw, "Overview")
    assert cleaned.startswith("## Overview")
    assert "```" not in cleaned
    assert "Body paragraph." in cleaned


def test_clean_section_markdown_prepends_missing_heading():
    cleaned = _clean_section_markdown("Just body text here.", "Architecture")
    assert cleaned == "## Architecture\n\nJust body text here."

"""Tests for worker markdown post-processing and reducer helpers."""
from __future__ import annotations

import pytest

from bwa_backend import Plan, Task, ValidationError, _clean_section_markdown, merge_content


def test_clean_section_markdown_strips_outer_fence_and_normalizes_h1():
    raw = "```markdown\n# Overview\n\nBody paragraph.\n```"
    cleaned = _clean_section_markdown(raw, "Overview")
    assert cleaned.startswith("## Overview")
    assert "```" not in cleaned
    assert "Body paragraph." in cleaned


def test_clean_section_markdown_prepends_missing_heading():
    cleaned = _clean_section_markdown("Just body text here.", "Architecture")
    assert cleaned == "## Architecture\n\nJust body text here."


def test_merge_content_orders_sections_and_rejects_empty():
    plan = Plan(
        blog_title="Test Blog",
        audience="Devs",
        tone="Clear",
        tasks=[
            Task(id=1, title="A", goal="g", bullets=["1", "2", "3"], target_words=150),
            Task(id=2, title="B", goal="g", bullets=["1", "2", "3"], target_words=150),
        ],
    )
    out = merge_content({"plan": plan, "sections": [(2, "## B\n\nTwo"), (1, "## A\n\nOne")]})
    assert out["merged_md"].index("## A") < out["merged_md"].index("## B")

    with pytest.raises(ValidationError):
        merge_content({"plan": plan, "sections": []})

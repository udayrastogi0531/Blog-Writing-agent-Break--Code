"""Tests for worker markdown post-processing and reducer helpers."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from bwa_backend import (
    EvidenceItem,
    GlobalImagePlan,
    ImageSpec,
    Plan,
    ProviderError,
    Task,
    ValidationError,
    _clean_section_markdown,
    _insert_placeholders_into_markdown,
    decide_images,
    generate_and_place_images,
    load_blog_metadata,
    merge_content,
    worker_node,
)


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


def test_generate_and_place_images_writes_metadata_sidecar(monkeypatch, tmp_path):
    monkeypatch.setenv("BWA_OUTPUT_DIR", str(tmp_path))
    plan = Plan(
        blog_title="Sidecar Test",
        audience="Devs",
        tone="Clear",
        tasks=[Task(id=1, title="Intro", goal="g", bullets=["1", "2", "3"], target_words=150)],
    )
    state = {
        "topic": "Sidecar Test",
        "mode": "closed_book",
        "as_of": "2026-11-30",
        "plan": plan,
        "evidence": [EvidenceItem(title="Ref", url="https://example.com")],
        "merged_md": "# Sidecar Test\n\n## Intro\n\nBody.",
        "md_with_placeholders": "# Sidecar Test\n\n## Intro\n\nBody.",
        "image_specs": [],
    }
    res = generate_and_place_images(state)
    md_path = tmp_path / "sidecar_test.md"
    assert md_path.exists()
    assert res["final"].startswith("# Sidecar Test")

    loaded = load_blog_metadata(md_path)
    assert loaded is not None
    assert loaded["plan"]["blog_title"] == "Sidecar Test"
    assert loaded["evidence"][0]["url"] == "https://example.com"


def test_worker_node_rejects_empty_groq_response(monkeypatch):
    monkeypatch.setattr("bwa_backend.get_llm", lambda: SimpleNamespace())
    monkeypatch.setattr(
        "bwa_backend._invoke_groq",
        lambda *a, **kw: SimpleNamespace(content="   ", response_metadata={}),
    )
    payload = {
        "task": Task(id=1, title="Intro", goal="g", bullets=["1", "2", "3"], target_words=150).model_dump(),
        "blog_meta": {"blog_title": "T", "audience": "A", "tone": "C", "blog_kind": "explainer", "constraints": []},
        "mode": "closed_book",
        "as_of": "2026-11-30",
        "evidence": [],
    }
    with pytest.raises(ProviderError):
        worker_node(payload)


def test_insert_placeholders_avoids_fallback_heading_collisions():
    merged = "# Title\n\n## Alpha\n\nText A.\n\n## Beta\n\nText B.\n"
    img1 = ImageSpec(placeholder="[[IMAGE_1]]", filename="a.png", alt="a", caption="a", prompt="a")
    img2 = ImageSpec(placeholder="[[IMAGE_2]]", filename="b.png", alt="b", caption="b", prompt="b")
    plan = GlobalImagePlan(
        md_with_placeholders="## MissingOne\n[[IMAGE_1]]\n## MissingTwo\n[[IMAGE_2]]",
        images=[img1, img2],
    )
    out = _insert_placeholders_into_markdown(merged, plan)
    assert out.index("[[IMAGE_1]]") < out.index("## Beta")
    assert out.index("## Beta") < out.index("[[IMAGE_2]]")


def test_decide_images_skips_llm_when_disabled(monkeypatch):
    monkeypatch.setattr("bwa_backend._invoke_structured", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not call LLM")))
    res = decide_images({"merged_md": "# Hi\n\nBody", "generate_images": False})
    assert res == {"md_with_placeholders": "# Hi\n\nBody", "image_specs": []}

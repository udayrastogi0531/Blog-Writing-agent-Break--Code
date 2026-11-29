"""Tests for Streamlit frontend helpers and single-execution streaming."""
from __future__ import annotations

import io
import json
import zipfile

import pytest

import bwa_frontend
from bwa_frontend import (
    build_loaded_blog_state,
    bundle_zip,
    compute_markdown_stats,
    extract_blog_image_paths,
    extract_progress_summary,
    extract_title_from_md,
    format_node_label,
    format_token_stats_rows,
    run_graph_once,
)


def test_run_graph_once_does_not_call_invoke_on_success():
    calls = {"stream": 0, "invoke": 0}

    class FakeGraph:
        def stream(self, inputs, stream_mode="updates"):
            calls["stream"] += 1
            yield {"router": {"mode": "closed_book", "needs_research": False}}
            yield {"worker": {"sections": [(1, "## A")]}}
            yield {"worker": {"sections": [(2, "## B")]}}
            yield {"reducer": {"final": "# Blog\n\n## A\n\n## B", "sections": [(1, "## A"), (2, "## B")]}}

        def invoke(self, inputs):
            calls["invoke"] += 1
            return {}

    events = list(run_graph_once(FakeGraph(), {"topic": "T", "sections": []}))
    assert calls["stream"] == 1
    assert calls["invoke"] == 0
    kinds = [k for k, _, _ in events]
    assert kinds == ["update", "update", "update", "update", "final"]
    final_state = events[-1][2]
    assert len(final_state["sections"]) == 2
    assert final_state["final"].startswith("# Blog")


def test_run_graph_once_propagates_runtime_error_without_double_invoke():
    calls = {"invoke": 0}

    class BrokenGraph:
        def stream(self, inputs, stream_mode="updates"):
            yield {"router": {"mode": "hybrid"}}
            raise ValueError("Groq 413")

        def invoke(self, inputs):
            calls["invoke"] += 1
            return {}

    with pytest.raises(RuntimeError, match="Groq 413"):
        list(run_graph_once(BrokenGraph(), {"topic": "T"}))
    assert calls["invoke"] == 0


def test_extract_title_and_progress_summary():
    assert extract_title_from_md("# My Great Title\n\nBody", "fallback") == "My Great Title"
    assert extract_title_from_md("No H1 here", "fallback") == "fallback"

    summary = extract_progress_summary({"mode": "hybrid", "queries": ["a", "b"], "sections": [(1, "x")]})
    assert summary["mode"] == "hybrid"
    assert summary["sections_done"] == 1


def test_bundle_zip_includes_only_referenced_images(tmp_path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    used_img = img_dir / "used.png"
    unused_img = img_dir / "unrelated_old.png"
    used_img.write_bytes(b"\x89PNG\r\n\x1a\n")
    unused_img.write_bytes(b"\x89PNG\r\n\x1a\n")

    md = "# Title\n\n![diagram](images/used.png)\n*cap*\n"
    found = extract_blog_image_paths(md, img_dir)
    assert [p.name for p in found] == ["used.png"]

    raw_zip = bundle_zip(md, "title.md", img_dir)
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        names = set(zf.namelist())
    assert names == {"title.md", "images/used.png"}


def test_build_loaded_blog_state_restores_sidecar_and_handles_legacy(tmp_path):
    legacy = tmp_path / "old.md"
    legacy.write_text("# Old Blog\n\nBody.", encoding="utf-8")
    old_state = build_loaded_blog_state(legacy)
    assert old_state["plan"] is None
    assert old_state["evidence"] == []
    assert old_state["final"].startswith("# Old Blog")

    rich = tmp_path / "new.md"
    rich.write_text("# New Blog\n\nBody.", encoding="utf-8")
    rich.with_suffix(".meta.json").write_text(
        json.dumps({"plan": {"blog_title": "New Blog"}, "evidence": [{"title": "E", "url": "https://e.com"}], "image_specs": []}),
        encoding="utf-8",
    )
    new_state = build_loaded_blog_state(rich)
    assert new_state["plan"]["blog_title"] == "New Blog"
    assert len(new_state["evidence"]) == 1


def test_format_node_label():
    assert "hybrid" in format_node_label("router", {"mode": "hybrid"})
    assert "3/5" in format_node_label("worker", {"sections_done": 3, "tasks": 5})


def test_compute_markdown_stats():
    md = "# T\n\n## One\n\n" + ("word " * 250) + "\n\n## Two\n\nMore words."
    stats = compute_markdown_stats(md)
    assert stats["sections"] == 2
    assert stats["words"] >= 252
    assert stats["reading_minutes"] == 2


def test_list_past_blogs_excludes_readme(monkeypatch, tmp_path):
    (tmp_path / "README.md").write_text("# Readme", encoding="utf-8")
    (tmp_path / "first_post.md").write_text("# First Post", encoding="utf-8")
    monkeypatch.setenv("BWA_OUTPUT_DIR", str(tmp_path))

    found = bwa_frontend.list_past_blogs()
    assert [p.name for p in found] == ["first_post.md"]


def test_format_token_stats_rows():
    rows = format_token_stats_rows(
        {"router": {"input_chars": 500, "est_input_tokens": 167, "actual_total_tokens": 220}}
    )
    assert len(rows) == 1
    assert rows[0]["node"] == "router"
    assert rows[0]["actual_total_tokens"] == 220

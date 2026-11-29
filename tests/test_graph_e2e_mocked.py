"""End-to-end LangGraph workflow tests with mocked Groq, Tavily, and Cloudflare."""
from __future__ import annotations

from types import SimpleNamespace

import bwa_backend
import bwa_frontend
from bwa_backend import (
    EvidenceItem,
    EvidencePack,
    GlobalImagePlan,
    ImageSpec,
    Plan,
    RouterDecision,
    Task,
)


def _base_inputs(topic: str, generate_images: bool = True) -> dict:
    return {
        "topic": topic,
        "mode": "",
        "needs_research": False,
        "queries": [],
        "evidence": [],
        "plan": None,
        "as_of": "2026-11-30",
        "recency_days": 7,
        "sections": [],
        "merged_md": "",
        "md_with_placeholders": "",
        "image_specs": [],
        "generate_images": generate_images,
        "final": "",
    }


def test_e2e_closed_book_via_run_graph_once(monkeypatch, tmp_path):
    monkeypatch.setenv("BWA_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("BWA_IMAGES_DIR", str(tmp_path / "imgs"))
    monkeypatch.setenv("GROQ_API_KEY", "gsk_dummy")
    monkeypatch.setattr("bwa_backend.get_llm", lambda: SimpleNamespace())

    def fake_structured(schema, messages, node_name, expected_output_tokens=600):
        if schema is RouterDecision:
            return RouterDecision(needs_research=False, mode="closed_book", reason="Evergreen")
        if schema is Plan:
            return Plan(
                blog_title="Closed Book Guide",
                audience="Engineers",
                tone="Clear",
                tasks=[
                    Task(id=1, title="Foundations", goal="g1", bullets=["a", "b", "c"], target_words=150),
                    Task(id=2, title="Examples", goal="g2", bullets=["d", "e", "f"], target_words=150),
                ],
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    def fake_groq(runnable, messages, node_name, expected_output_tokens=600):
        return SimpleNamespace(
            content=f"## Section from {node_name}\n\nParagraph text.",
            usage_metadata={"input_tokens": 20, "output_tokens": 15, "total_tokens": 35},
            response_metadata={"finish_reason": "stop"},
        )

    monkeypatch.setattr("bwa_backend._invoke_structured", fake_structured)
    monkeypatch.setattr("bwa_backend._invoke_groq", fake_groq)

    events = list(bwa_frontend.run_graph_once(bwa_backend.app, _base_inputs("Binary Search", generate_images=False)))
    assert events[-1][0] == "final"
    final_state = events[-1][2]
    assert "# Closed Book Guide" in final_state["final"]
    assert "worker_1" in final_state["final"]
    assert "worker_2" in final_state["final"]
    assert (tmp_path / "out" / "closed_book_guide.md").exists()
    assert (tmp_path / "out" / "closed_book_guide.meta.json").exists()


def test_e2e_hybrid_with_research_and_cloudflare_images(monkeypatch, tmp_path):
    out_dir = tmp_path / "out"
    img_dir = tmp_path / "imgs"
    monkeypatch.setenv("BWA_OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("BWA_IMAGES_DIR", str(img_dir))
    monkeypatch.setenv("GROQ_API_KEY", "gsk_dummy")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly_dummy")
    monkeypatch.setattr("bwa_backend.get_llm", lambda: SimpleNamespace())

    monkeypatch.setattr(
        "bwa_backend._tavily_search",
        lambda q, max_results=4: [
            {
                "title": "LangGraph Docs",
                "url": "https://langchain-ai.github.io/langgraph/",
                "snippet": "Stateful multi-actor workflows.",
                "published_at": "2026-11-15",
                "score": 0.95,
            }
        ],
    )

    def fake_structured(schema, messages, node_name, expected_output_tokens=600):
        if schema is RouterDecision:
            return RouterDecision(
                needs_research=True,
                mode="hybrid",
                reason="Needs current docs",
                queries=["LangGraph workflows"],
            )
        if schema is EvidencePack:
            return EvidencePack(
                evidence=[
                    EvidenceItem(
                        title="LangGraph Docs",
                        url="https://langchain-ai.github.io/langgraph/",
                        published_at="2026-11-15",
                        snippet="Stateful multi-actor workflows.",
                    )
                ]
            )
        if schema is Plan:
            return Plan(
                blog_title="Hybrid LangGraph Post",
                audience="Developers",
                tone="Technical",
                tasks=[
                    Task(
                        id=1,
                        title="StateGraph Overview",
                        goal="Explain StateGraph.",
                        bullets=["Nodes", "Edges", "Reducers"],
                        target_words=180,
                        requires_research=True,
                        requires_citations=True,
                    )
                ],
            )
        if schema is GlobalImagePlan:
            return GlobalImagePlan(
                md_with_placeholders="## StateGraph Overview\n[[IMAGE_1]]",
                images=[
                    ImageSpec(
                        placeholder="[[IMAGE_1]]",
                        filename="stategraph.png",
                        alt="StateGraph diagram",
                        caption="LangGraph StateGraph flow",
                        prompt="Technical diagram of StateGraph nodes and edges",
                    )
                ],
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    monkeypatch.setattr("bwa_backend._invoke_structured", fake_structured)
    monkeypatch.setattr(
        "bwa_backend._invoke_groq",
        lambda *a, **kw: SimpleNamespace(
            content="## StateGraph Overview\n\nContent grounded in [Docs](https://langchain-ai.github.io/langgraph/).",
            usage_metadata=None,
            response_metadata={"finish_reason": "stop"},
        ),
    )
    monkeypatch.setattr(
        "bwa_backend._cloudflare_generate_image_bytes",
        lambda prompt: b"\x89PNG\r\n\x1a\n" + b"0" * 64,
    )

    result = bwa_backend.app.invoke(_base_inputs("LangGraph workflows", generate_images=True))
    assert "![StateGraph diagram](images/stategraph.png)" in result["final"]
    assert (img_dir / "stategraph.png").exists()
    assert (out_dir / "hybrid_langgraph_post.md").exists()

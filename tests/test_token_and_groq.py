"""Tests for token tracking, TPM pacing, input-size enforcement, and Groq config."""
from __future__ import annotations

from types import SimpleNamespace

from langchain_core.messages import HumanMessage, SystemMessage

import bwa_backend
from bwa_backend import (
    _enforce_input_limit,
    _invoke_groq,
    get_token_stats,
    reset_token_stats,
)


def test_reset_and_get_token_stats_returns_copy():
    reset_token_stats()
    assert get_token_stats() == {}

    fake = SimpleNamespace(invoke=lambda msgs: SimpleNamespace(content="ok", usage_metadata=None, response_metadata={}))
    _invoke_groq(fake, [SystemMessage(content="sys"), HumanMessage(content="hello")], node_name="test_node")
    stats = get_token_stats()
    assert "test_node" in stats
    assert stats["test_node"]["input_chars"] == 8
    stats["test_node"]["input_chars"] = 999
    assert get_token_stats()["test_node"]["input_chars"] == 8
    reset_token_stats()
    assert get_token_stats() == {}


def test_enforce_input_limit_trims_human_message():
    msgs = [
        SystemMessage(content="SYS"),
        HumanMessage(content="A" * 5000),
    ]
    trimmed = _enforce_input_limit(msgs, node_name="n", max_chars=400)
    assert sum(len(str(m.content)) for m in trimmed) <= 400
    assert str(trimmed[0].content) == "SYS"


def test_invoke_groq_records_actual_usage_metadata():
    reset_token_stats()
    fake_resp = SimpleNamespace(
        content="hi",
        usage_metadata={"input_tokens": 42, "output_tokens": 11, "total_tokens": 53},
        response_metadata={},
    )
    fake = SimpleNamespace(invoke=lambda msgs: fake_resp)
    _invoke_groq(fake, [SystemMessage(content="s"), HumanMessage(content="u")], node_name="usage_node")
    stats = get_token_stats()["usage_node"]
    assert stats["actual_input_tokens"] == 42
    assert stats["actual_output_tokens"] == 11
    assert stats["actual_total_tokens"] == 53


def test_build_llm_reads_temperature_and_retries_from_env(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_dummy_test_key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_TEMPERATURE", "0.35")
    monkeypatch.setenv("GROQ_MAX_RETRIES", "4")
    built = bwa_backend._build_llm()
    assert built.model_name == "openai/gpt-oss-20b"
    assert abs(built.temperature - 0.35) < 1e-6
    assert built.max_retries == 4

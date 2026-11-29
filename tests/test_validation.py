"""Tests for entry input validation (topic and ISO as_of date)."""
from __future__ import annotations

from datetime import date

import pytest

from bwa_backend import ValidationError, validate_run_inputs


def test_validate_run_inputs_normalizes_whitespace_and_defaults_date():
    topic, as_of = validate_run_inputs("  LangGraph   Agents \n Guide ", "")
    assert topic == "LangGraph Agents Guide"
    assert as_of == date.today().isoformat()


def test_validate_run_inputs_rejects_blank_and_long_topics():
    with pytest.raises(ValidationError):
        validate_run_inputs("   ", "2026-11-29")

    with pytest.raises(ValidationError):
        validate_run_inputs("x" * 501, "2026-11-29")


def test_validate_run_inputs_rejects_bad_date():
    with pytest.raises(ValidationError):
        validate_run_inputs("Transformers", "29-11-2026")

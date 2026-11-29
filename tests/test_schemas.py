"""Tests for Pydantic schema validation on Task, Plan, and related models."""
from __future__ import annotations

import pytest
from pydantic import ValidationError as PydanticValidationError

from bwa_backend import Plan, Task


def _make_task(tid: int, target_words: int = 250) -> Task:
    return Task(
        id=tid,
        title=f"Section {tid}",
        goal="Explain core concept clearly.",
        bullets=["Point one", "Point two", "Point three"],
        target_words=target_words,
    )


def test_task_target_words_clamps_within_bounds_and_rejects_non_positive():
    assert _make_task(1, target_words=50).target_words == 100
    assert _make_task(1, target_words=1500).target_words == 800
    with pytest.raises(PydanticValidationError):
        _make_task(1, target_words=0)


def test_plan_normalizes_duplicate_or_non_positive_task_ids():
    plan = Plan(
        blog_title="Sample",
        audience="Developers",
        tone="Technical",
        tasks=[_make_task(1), _make_task(1), _make_task(0)],
    )
    assert [t.id for t in plan.tasks] == [1, 2, 3]


def test_plan_rejects_empty_tasks():
    with pytest.raises(PydanticValidationError):
        Plan(blog_title="Sample", audience="Devs", tone="Clear", tasks=[])

"""Tests for metric construction."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics.correctness import build_correctness_metric


def test_build_correctness_metric_defaults():
    metric = build_correctness_metric()
    assert metric.name == "correctness"
    assert metric.allowed_values == ["pass", "fail"]
    assert "{response}" in metric.prompt
    assert "{grading_notes}" in metric.prompt


def test_build_correctness_metric_custom_values():
    metric = build_correctness_metric(
        name="quality",
        allowed_values=["excellent", "good", "poor"],
    )
    assert metric.name == "quality"
    assert "excellent" in metric.allowed_values
    assert len(metric.allowed_values) == 3


def test_build_correctness_metric_custom_prompt():
    custom_prompt = "Rate this: {response} based on {grading_notes}"
    metric = build_correctness_metric(prompt=custom_prompt)
    assert metric.prompt == custom_prompt

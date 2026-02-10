"""Correctness metric for RAG evaluation.

Uses Ragas DiscreteMetric with an LLM-as-judge prompt to determine
whether a RAG response adequately addresses the grading notes.
"""

from typing import List, Optional

from ragas.metrics import DiscreteMetric

DEFAULT_CORRECTNESS_PROMPT = (
    "You are an evaluation judge. Check if the response contains the key points "
    "mentioned in the grading notes. Return 'pass' if the response covers the "
    "main points, or 'fail' if it misses important information.\n\n"
    "Response: {response}\n\n"
    "Grading Notes: {grading_notes}"
)


def build_correctness_metric(
    name: str = "correctness",
    prompt: Optional[str] = None,
    allowed_values: Optional[List[str]] = None,
) -> DiscreteMetric:
    """Create a correctness evaluation metric.

    Args:
        name: Metric name.
        prompt: LLM prompt template. Must include ``{response}`` and
            ``{grading_notes}`` placeholders.
        allowed_values: Valid output categories. Defaults to ``["pass", "fail"]``.

    Returns:
        Configured ``DiscreteMetric`` instance.
    """
    return DiscreteMetric(
        name=name,
        prompt=prompt or DEFAULT_CORRECTNESS_PROMPT,
        allowed_values=allowed_values or ["pass", "fail"],
    )

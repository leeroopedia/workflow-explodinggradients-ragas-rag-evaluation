"""Prepare evaluation datasets using the Ragas Dataset class.

Handles creating, loading, and populating datasets for RAG evaluation.
Each dataset row contains a ``question`` and ``grading_notes`` that the
metric uses to score the RAG system's responses.
"""

import logging
from typing import Any, Dict, List, Optional

from ragas import Dataset

logger = logging.getLogger(__name__)

# Default evaluation samples covering key Ragas 0.3 capabilities.
DEFAULT_SAMPLES: List[Dict[str, str]] = [
    {
        "question": "What is ragas 0.3?",
        "grading_notes": (
            "- experimentation as the central pillar "
            "- provides abstractions for datasets, experiments, and metrics "
            "- supports evals for RAG, LLM workflows, and agents"
        ),
    },
    {
        "question": "How are experiment results stored in ragas 0.3?",
        "grading_notes": (
            "- configured using different backends like local CSV, JSONL, Google Drive "
            "- stored under experiments/ folder in the backend storage"
        ),
    },
    {
        "question": "What metrics are supported in ragas 0.3?",
        "grading_notes": (
            "- provides abstractions for discrete, numerical, and ranking metrics"
        ),
    },
]


def build_evaluation_dataset(
    name: str = "rag_eval_dataset",
    backend: str = "local/csv",
    root_dir: str = "data",
    samples: Optional[List[Dict[str, Any]]] = None,
) -> Dataset:
    """Create and persist an evaluation dataset.

    Args:
        name: Dataset name (used as filename stem).
        backend: Ragas storage backend identifier (e.g. ``"local/csv"``).
        root_dir: Root directory for local backends.
        samples: List of evaluation sample dicts. Each dict must contain
            ``question`` and ``grading_notes`` keys. Falls back to
            ``DEFAULT_SAMPLES`` when not provided.

    Returns:
        A saved ``Dataset`` instance ready for experiment iteration.
    """
    samples = samples or DEFAULT_SAMPLES

    dataset = Dataset(name=name, backend=backend, root_dir=root_dir)

    for sample in samples:
        dataset.append({
            "question": sample["question"],
            "grading_notes": sample["grading_notes"],
        })

    dataset.save()
    logger.info("Dataset '%s' saved with %d samples", name, len(samples))
    return dataset

"""Run evaluation experiments using the Ragas @experiment decorator.

Ties together the RAG system, evaluation dataset, and metrics to
produce scored experiment results that are automatically persisted.
"""

import logging
from typing import Any, Dict, Optional

from ragas import Dataset, experiment
from ragas.llms import llm_factory
from ragas.metrics import DiscreteMetric

from src.rag.system import ExampleRAG

logger = logging.getLogger(__name__)


def create_experiment_runner(
    rag_client: ExampleRAG,
    metric: DiscreteMetric,
    llm: Any,
):
    """Build an experiment function bound to a specific RAG client and metric.

    The returned function is decorated with ``@experiment()`` and can be
    executed via ``runner.arun(dataset)``.

    Args:
        rag_client: Configured RAG system to evaluate.
        metric: Evaluation metric (e.g. a correctness DiscreteMetric).
        llm: Ragas LLM instance for the metric's scoring call.

    Returns:
        An experiment-decorated async function with an ``.arun()`` method.
    """

    @experiment()
    async def run_rag_eval(row: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluate a single dataset row through the RAG pipeline.

        Args:
            row: Dataset row with ``question`` and ``grading_notes`` keys.

        Returns:
            Dict containing the original row fields plus ``response``,
            ``score``, and ``log_file``.
        """
        response = rag_client.query(row["question"])

        score = metric.score(
            llm=llm,
            response=response.get("answer", ""),
            grading_notes=row["grading_notes"],
        )

        return {
            **row,
            "response": response.get("answer", ""),
            "score": score.value,
            "log_file": response.get("logs", ""),
        }

    return run_rag_eval


async def run_rag_evaluation(
    rag_client: ExampleRAG,
    dataset: Dataset,
    metric: DiscreteMetric,
    llm: Any,
    experiment_name: Optional[str] = None,
):
    """Execute a full RAG evaluation experiment.

    This is a convenience function that creates the experiment runner and
    immediately executes it against the dataset.

    Args:
        rag_client: Configured RAG system.
        dataset: Evaluation dataset to iterate over.
        metric: Scoring metric.
        llm: Ragas LLM for the metric.
        experiment_name: Optional name for the experiment run.

    Returns:
        An ``Experiment`` instance containing all scored results.
    """
    runner = create_experiment_runner(rag_client, metric, llm)
    results = await runner.arun(dataset, name=experiment_name)
    results.save()
    logger.info("Experiment '%s' completed with %d results", results.name, len(results))
    return results

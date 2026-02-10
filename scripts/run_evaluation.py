#!/usr/bin/env python3
"""
Run a full RAG evaluation experiment.

This is the main entry point for the workflow. It:
  1. Builds (or loads) the RAG system
  2. Prepares an evaluation dataset
  3. Defines a correctness metric
  4. Runs the experiment
  5. Prints summary results

Usage:
    python scripts/run_evaluation.py
    python scripts/run_evaluation.py --model gpt-4o-mini --dataset-name my_eval
    python scripts/run_evaluation.py --help

Environment variables:
    OPENAI_API_KEY  Required. Your OpenAI API key.
"""

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

# Ensure project root is on the path so `src` is importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import OpenAI

from ragas.llms import llm_factory

from src.evaluation.dataset import build_evaluation_dataset
from src.evaluation.experiment import run_rag_evaluation
from src.metrics.correctness import build_correctness_metric
from src.rag.system import default_rag_client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        default="gpt-4o",
        help="OpenAI model for both RAG generation and metric scoring (default: gpt-4o)",
    )
    parser.add_argument(
        "--dataset-name",
        default="rag_eval_dataset",
        help="Name for the evaluation dataset (default: rag_eval_dataset)",
    )
    parser.add_argument(
        "--experiment-name",
        default=None,
        help="Name for the experiment run (auto-generated if omitted)",
    )
    parser.add_argument(
        "--backend",
        default="local/csv",
        help="Ragas storage backend (default: local/csv)",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Root directory for datasets and results (default: data)",
    )
    parser.add_argument(
        "--log-dir",
        default="logs",
        help="Directory for RAG trace logs (default: logs)",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()

    # --- Validate environment ---
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        logger.error(
            "OPENAI_API_KEY environment variable is not set.\n"
            "Set it with: export OPENAI_API_KEY='sk-...'"
        )
        sys.exit(1)

    openai_client = OpenAI(api_key=api_key)

    # Step 1: Build the RAG system
    logger.info("Step 1/5: Building RAG system (model=%s)", args.model)
    rag_client = default_rag_client(
        llm_client=openai_client,
        model=args.model,
        logdir=args.log_dir,
    )

    # Step 2: Prepare the evaluation dataset
    logger.info("Step 2/5: Preparing evaluation dataset '%s'", args.dataset_name)
    dataset = build_evaluation_dataset(
        name=args.dataset_name,
        backend=args.backend,
        root_dir=args.data_dir,
    )
    logger.info("Dataset ready with %d samples", len(dataset))

    # Step 3: Define the evaluation metric
    logger.info("Step 3/5: Defining correctness metric")
    metric = build_correctness_metric()
    llm = llm_factory(args.model, client=openai_client)

    # Step 4: Run the experiment
    logger.info("Step 4/5: Running evaluation experiment")
    results = await run_rag_evaluation(
        rag_client=rag_client,
        dataset=dataset,
        metric=metric,
        llm=llm,
        experiment_name=args.experiment_name,
    )

    # Step 5: Analyze results
    logger.info("Step 5/5: Analyzing results")
    print("\n" + "=" * 60)
    print(f"Experiment: {results.name}")
    print("=" * 60)

    pass_count = 0
    total = 0
    for row in results:
        total += 1
        score = row.get("score", "unknown")
        question = row.get("question", "N/A")
        print(f"  [{score}] {question}")
        if score == "pass":
            pass_count += 1

    if total > 0:
        print(f"\nPass rate: {pass_count}/{total} ({100 * pass_count / total:.0f}%)")
    print("=" * 60)
    logger.info("Experiment completed successfully!")


if __name__ == "__main__":
    asyncio.run(main())

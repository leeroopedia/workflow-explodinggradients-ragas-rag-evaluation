#!/usr/bin/env python3
"""
Analyze results from a previous evaluation experiment.

Loads experiment results from the storage backend and prints a
summary table plus optional pandas DataFrame export.

Usage:
    python scripts/analyze_results.py --experiment-name <name>
    python scripts/analyze_results.py --experiment-name <name> --export results.csv
    python scripts/analyze_results.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragas.experiment import Experiment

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
        "--experiment-name",
        required=True,
        help="Name of the experiment to load",
    )
    parser.add_argument(
        "--backend",
        default="local/csv",
        help="Storage backend (default: local/csv)",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Root directory for local backends (default: data)",
    )
    parser.add_argument(
        "--export",
        default=None,
        help="Export results to a CSV file at the given path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("Loading experiment '%s'...", args.experiment_name)

    try:
        results = Experiment.load(
            name=args.experiment_name,
            backend=args.backend,
            root_dir=args.data_dir,
        )
    except Exception as e:
        logger.error("Failed to load experiment: %s", e)
        sys.exit(1)

    # Print summary
    print(f"\nExperiment: {results.name}")
    print("-" * 50)

    pass_count = 0
    fail_count = 0
    total = 0

    for row in results:
        total += 1
        score = row.get("score", "unknown")
        question = row.get("question", "N/A")[:60]
        response_preview = row.get("response", "N/A")[:80]
        print(f"  [{score:>4}] Q: {question}")
        print(f"         A: {response_preview}...")
        if score == "pass":
            pass_count += 1
        elif score == "fail":
            fail_count += 1

    print("-" * 50)
    if total > 0:
        print(f"Total: {total}  |  Pass: {pass_count}  |  Fail: {fail_count}")
        print(f"Pass rate: {100 * pass_count / total:.1f}%")

    # Optional: export to pandas
    if args.export:
        try:
            df = results.to_pandas()
            df.to_csv(args.export, index=False)
            logger.info("Results exported to %s", args.export)
        except Exception as e:
            logger.error("Failed to export: %s", e)
            sys.exit(1)


if __name__ == "__main__":
    main()

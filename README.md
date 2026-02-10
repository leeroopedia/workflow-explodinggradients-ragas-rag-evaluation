# RAG Evaluation with Ragas

> Evaluate your Retrieval-Augmented Generation system using custom LLM-judged metrics and the Ragas experiment framework.

## Overview

### What is this?

A complete workflow for systematically evaluating RAG (Retrieval-Augmented Generation) applications. It uses the [Ragas](https://github.com/explodinggradients/ragas) toolkit to score RAG outputs against grading criteria using LLM-as-judge metrics, then persists results for comparison across experiments.

### Why use this?

Building a RAG system is only half the work -- you also need to know whether it actually answers questions correctly. Manual spot-checking doesn't scale. This workflow gives you repeatable, objective quality scores so you can measure improvements as you change your retrieval strategy, prompts, or models.

### When to use this?

Use this workflow when you have a RAG system that answers questions from a document corpus and you want to:

- Measure answer quality with consistent, automated scoring
- Compare different RAG configurations (models, retrieval methods, prompts)
- Track quality over time as your system evolves

**Example use cases:**
- Evaluating a customer support Q&A bot against a set of known-good answers
- Benchmarking different LLM models on your domain-specific knowledge base
- Validating that a retrieval change doesn't regress answer quality

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (for both RAG generation and metric evaluation)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-explodinggradients-ragas-rag-evaluation.git
cd workflow-explodinggradients-ragas-rag-evaluation
pip install -r requirements.txt
```

### Basic Usage

```bash
export OPENAI_API_KEY="sk-..."

# Run the full evaluation workflow
python scripts/run_evaluation.py

# Use a different model
python scripts/run_evaluation.py --model gpt-4o-mini

# Analyze previous results
python scripts/analyze_results.py --experiment-name <name>
```

---

## Project Structure

```
workflow-explodinggradients-ragas-rag-evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml             # Default parameters for the workflow
├── src/
│   ├── __init__.py
│   ├── rag/                     # Step 1: RAG system components
│   │   ├── __init__.py
│   │   ├── retriever.py         # Document retriever (keyword-based)
│   │   ├── documents.py         # Default document corpus
│   │   └── system.py            # RAG pipeline (retrieve + generate)
│   ├── evaluation/              # Steps 2 & 4: Dataset + experiment
│   │   ├── __init__.py
│   │   ├── dataset.py           # Evaluation dataset preparation
│   │   └── experiment.py        # Experiment runner with @experiment
│   └── metrics/                 # Step 3: Evaluation metrics
│       ├── __init__.py
│       └── correctness.py       # LLM-judged correctness metric
├── scripts/                     # Entry points
│   ├── run_evaluation.py        # Main workflow (all 5 steps)
│   └── analyze_results.py       # Step 5: Load and inspect results
├── tests/
│   ├── __init__.py
│   ├── test_retriever.py
│   └── test_metrics.py
└── data/                        # Created at runtime (gitignored)
```

**Why this structure?** The workflow has five distinct steps: build RAG, prepare data, define metrics, run experiment, analyze results. The `src/` directory groups these by responsibility -- `rag/` for the system under test, `evaluation/` for the experiment harness, and `metrics/` for scoring logic. This separation makes it straightforward to swap components (e.g., replace the keyword retriever with a vector-based one) without touching evaluation code.

---

## Configuration

The `config/default.yaml` file documents the available parameters. All settings can also be overridden via CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | OpenAI model for generation and scoring | `gpt-4o` |
| `--dataset-name` | Name for the evaluation dataset | `rag_eval_dataset` |
| `--experiment-name` | Name for the experiment run | auto-generated |
| `--backend` | Ragas storage backend | `local/csv` |
| `--data-dir` | Root directory for data files | `data` |
| `--log-dir` | Directory for RAG trace logs | `logs` |

---

## Detailed Usage

### Step-by-Step Guide

**Step 1 -- Build the RAG system:** The included `ExampleRAG` class uses a simple keyword retriever and OpenAI for generation. Replace it with your own RAG system by implementing a `query(question) -> dict` interface. See `src/rag/system.py`.

**Step 2 -- Prepare the dataset:** Evaluation samples are dicts with `question` and `grading_notes` keys. The default dataset covers Ragas 0.3 features. Add your own samples in `src/evaluation/dataset.py` or load from CSV.

**Step 3 -- Define metrics:** The default metric is a pass/fail correctness check using `DiscreteMetric`. Create additional metrics (e.g., faithfulness, relevance) by adding new metric builders in `src/metrics/`.

**Step 4 -- Run the experiment:** The `@experiment` decorator iterates over the dataset asynchronously, calling the RAG system and scoring each response. Results are automatically persisted.

**Step 5 -- Analyze results:** Use `scripts/analyze_results.py` to load and inspect results, or export to CSV/pandas for deeper analysis.

### Advanced Options

```bash
# Run with a custom experiment name for comparison
python scripts/run_evaluation.py --experiment-name baseline_v1
python scripts/run_evaluation.py --experiment-name improved_v2 --model gpt-4o-mini

# Export results to CSV for external analysis
python scripts/analyze_results.py --experiment-name baseline_v1 --export baseline.csv
```

### Customizing the RAG System

To evaluate your own RAG system, modify `src/rag/system.py` or create a new module:

```python
from src.rag.system import ExampleRAG
from src.rag.retriever import BaseRetriever

class MyVectorRetriever(BaseRetriever):
    def get_top_k(self, query, k=3):
        # Your vector search logic here
        ...

rag = ExampleRAG(llm_client=openai_client, retriever=MyVectorRetriever())
rag.add_documents(my_documents)
```

### Adding Custom Metrics

```python
from ragas.metrics import DiscreteMetric

faithfulness_metric = DiscreteMetric(
    name="faithfulness",
    prompt="Does the response stay faithful to the retrieved context? {response} {context}\nReturn 'faithful' or 'unfaithful'.",
    allowed_values=["faithful", "unfaithful"],
)
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## Workflow Diagram

```
┌─────────────────────────┐
│ 1. Build RAG System     │  Configure retriever + LLM
└────────────┬────────────┘
             │
┌────────────▼────────────┐
│ 2. Prepare Dataset      │  Questions + grading notes
└────────────┬────────────┘
             │
┌────────────▼────────────┐
│ 3. Define Metrics       │  DiscreteMetric (pass/fail)
└────────────┬────────────┘
             │
┌────────────▼────────────┐
│ 4. Run Experiment       │  @experiment → async scoring
└────────────┬────────────┘
             │
┌────────────▼────────────┐
│ 5. Analyze & Iterate    │  DataFrame export, comparison
└─────────────────────────┘
```

---

## References

- [Ragas Documentation](https://docs.ragas.io)
- [Ragas GitHub Repository](https://github.com/explodinggradients/ragas)
- [RAG Evaluation Tutorial](https://docs.ragas.io/en/latest/getstarted/rag_eval)

---

## License

MIT

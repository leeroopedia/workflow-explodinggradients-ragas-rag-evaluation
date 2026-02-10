"""Default document corpus for the example RAG system.

Replace these with your own domain-specific documents for real evaluations.
"""

DEFAULT_DOCUMENTS = [
    "Ragas 0.3 introduces experimentation as the central pillar of LLM evaluation.",
    "The Ragas framework provides abstractions for datasets, experiments, and metrics.",
    "Ragas supports evaluations for RAG systems, LLM workflows, and AI agents.",
    "Experiment results in Ragas 0.3 are stored using configurable backends like local CSV, JSONL, or Google Drive.",
    "Results are saved under an experiments/ folder in the configured backend storage.",
    "Ragas 0.3 provides abstractions for discrete, numerical, and ranking metrics.",
    "DiscreteMetric evaluates outputs into categorical buckets such as pass or fail.",
    "NumericMetric scores outputs on a continuous range, for example 0.0 to 1.0.",
    "The @experiment decorator wraps evaluation functions for automatic dataset iteration and result persistence.",
    "Ragas integrates with LangChain, LlamaIndex, and other popular LLM frameworks.",
]

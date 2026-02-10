"""RAG system that combines retrieval and generation.

Provides a simple but complete RAG pipeline: retrieve relevant documents,
build a context prompt, and call an LLM to generate an answer.
"""

import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from openai import OpenAI

from src.rag.documents import DEFAULT_DOCUMENTS
from src.rag.retriever import BaseRetriever, SimpleKeywordRetriever

logger = logging.getLogger(__name__)


@dataclass
class TraceEvent:
    """Single event in the RAG application trace."""

    event_type: str
    component: str
    data: Dict[str, Any]


class ExampleRAG:
    """Simple RAG system with retrieval, generation, and trace logging.

    Args:
        llm_client: An OpenAI client instance.
        retriever: Document retriever (defaults to SimpleKeywordRetriever).
        system_prompt: System prompt template with ``{query}`` and ``{context}`` placeholders.
        model: OpenAI model name for generation.
        logdir: Directory for trace log files.
    """

    def __init__(
        self,
        llm_client: OpenAI,
        retriever: Optional[BaseRetriever] = None,
        system_prompt: Optional[str] = None,
        model: str = "gpt-4o",
        logdir: str = "logs",
    ) -> None:
        self.llm_client = llm_client
        self.retriever = retriever or SimpleKeywordRetriever()
        self.model = model
        self.system_prompt = system_prompt or (
            "Answer the following question based on the provided documents.\n\n"
            "Question: {query}\n\n"
            "Documents:\n{context}\n\n"
            "Answer:"
        )
        self.documents: List[str] = []
        self.is_fitted = False
        self.traces: List[TraceEvent] = []
        self.logdir = logdir

        os.makedirs(self.logdir, exist_ok=True)

    def add_documents(self, documents: List[str]) -> None:
        """Add documents to the knowledge base and refit the retriever.

        Args:
            documents: List of document strings to add.
        """
        self.documents.extend(documents)
        self.retriever.fit(self.documents)
        self.is_fitted = True
        logger.info("Added %d documents (total: %d)", len(documents), len(self.documents))

    def retrieve(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Retrieve the top-k most relevant documents for a query.

        Args:
            query: Search query.
            top_k: Number of documents to retrieve.

        Returns:
            List of dicts with ``content``, ``score``, and ``doc_id`` keys.

        Raises:
            ValueError: If no documents have been added.
        """
        if not self.is_fitted:
            raise ValueError("No documents added. Call add_documents() first.")

        results = self.retriever.get_top_k(query, k=top_k)
        retrieved = []
        for idx, score in results:
            if score > 0:
                retrieved.append({
                    "content": self.documents[idx],
                    "score": score,
                    "doc_id": idx,
                })
        return retrieved

    def generate(self, query: str, top_k: int = 3) -> str:
        """Generate an answer by retrieving context and calling the LLM.

        Args:
            query: User question.
            top_k: Number of context documents to retrieve.

        Returns:
            Generated answer string.
        """
        retrieved = self.retrieve(query, top_k)

        if not retrieved:
            return "I couldn't find any relevant documents to answer your question."

        context_parts = [
            f"Document {i + 1}:\n{doc['content']}" for i, doc in enumerate(retrieved)
        ]
        context = "\n\n".join(context_parts)
        prompt = self.system_prompt.format(query=query, context=context)

        self.traces.append(TraceEvent(
            event_type="llm_call",
            component="openai_api",
            data={"model": self.model, "prompt_length": len(prompt)},
        ))

        try:
            response = self.llm_client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt},
                ],
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error("LLM generation failed: %s", e)
            return f"Error generating response: {e}"

    def query(self, question: str, top_k: int = 3) -> Dict[str, Any]:
        """Full RAG pipeline: retrieve, generate, and log traces.

        Args:
            question: User question.
            top_k: Number of context documents.

        Returns:
            Dict with ``answer``, ``run_id``, and ``logs`` (path to trace file).
        """
        run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{hash(question) % 10000:04d}"
        self.traces = []

        self.traces.append(TraceEvent(
            event_type="query_start",
            component="rag_system",
            data={"run_id": run_id, "question": question},
        ))

        try:
            answer = self.generate(question, top_k)
            self.traces.append(TraceEvent(
                event_type="query_complete",
                component="rag_system",
                data={"run_id": run_id, "success": True},
            ))
        except Exception as e:
            answer = f"Error processing query: {e}"
            self.traces.append(TraceEvent(
                event_type="error",
                component="rag_system",
                data={"run_id": run_id, "error": str(e)},
            ))

        log_path = self._export_traces(run_id, question)
        return {"answer": answer, "run_id": run_id, "logs": log_path}

    def _export_traces(self, run_id: str, query: str) -> str:
        """Write trace events to a JSON log file.

        Args:
            run_id: Unique run identifier.
            query: The original query string.

        Returns:
            Path to the written log file.
        """
        timestamp = datetime.now().isoformat()
        filename = f"rag_run_{run_id}.json"
        filepath = os.path.join(self.logdir, filename)

        log_data = {
            "run_id": run_id,
            "timestamp": timestamp,
            "query": query,
            "traces": [asdict(t) for t in self.traces],
        }

        with open(filepath, "w") as f:
            json.dump(log_data, f, indent=2)

        logger.debug("Traces exported to %s", filepath)
        return filepath


def default_rag_client(
    llm_client: OpenAI,
    model: str = "gpt-4o",
    logdir: str = "logs",
) -> ExampleRAG:
    """Create a ready-to-use RAG client with default documents.

    Args:
        llm_client: OpenAI client instance.
        model: Model name for generation.
        logdir: Directory for trace logs.

    Returns:
        Configured ExampleRAG instance.
    """
    client = ExampleRAG(
        llm_client=llm_client,
        retriever=SimpleKeywordRetriever(),
        model=model,
        logdir=logdir,
    )
    client.add_documents(DEFAULT_DOCUMENTS)
    return client

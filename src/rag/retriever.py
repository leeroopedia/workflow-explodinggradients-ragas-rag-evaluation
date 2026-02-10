"""Document retrievers for the RAG system.

Provides a base interface and a simple keyword-matching implementation.
Swap in your own retriever (BM25, vector search, hybrid) by subclassing
BaseRetriever.
"""

from typing import List, Tuple


class BaseRetriever:
    """Abstract base class for document retrievers.

    Subclasses must implement ``get_top_k``.
    """

    def __init__(self) -> None:
        self.documents: List[str] = []

    def fit(self, documents: List[str]) -> None:
        """Store documents for retrieval.

        Args:
            documents: List of document strings to index.
        """
        self.documents = documents

    def get_top_k(self, query: str, k: int = 3) -> List[Tuple[int, float]]:
        """Return the top-k most relevant (doc_index, score) pairs.

        Args:
            query: Search query string.
            k: Number of results to return.

        Returns:
            List of (document_index, relevance_score) tuples, highest score first.
        """
        raise NotImplementedError("Subclasses must implement get_top_k")


class SimpleKeywordRetriever(BaseRetriever):
    """Retriever that ranks documents by keyword overlap with the query.

    This is intentionally simple and useful for demonstration or as a
    baseline. For production use, consider BM25 or vector-based retrievers.
    """

    def _count_keyword_matches(self, query: str, document: str) -> int:
        """Count how many query words appear in the document."""
        query_words = set(query.lower().split())
        document_words = set(document.lower().split())
        return len(query_words & document_words)

    def get_top_k(self, query: str, k: int = 3) -> List[Tuple[int, float]]:
        """Get top-k documents ranked by keyword match count.

        Args:
            query: Search query string.
            k: Number of results to return.

        Returns:
            List of (document_index, match_count) tuples, highest first.
        """
        scores = []
        for i, doc in enumerate(self.documents):
            match_count = self._count_keyword_matches(query, doc)
            scores.append((i, float(match_count)))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]

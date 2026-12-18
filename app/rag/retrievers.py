"""Two ways to find the documents relevant to a question.

- ListRetriever: example 1. Scores every document in a plain Python list by how many
  question words it shares. No dependencies; matches words, not meaning.
- VectorRetriever: example 2. Embeds the documents into an in-memory Chroma collection
  and returns the nearest ones by meaning. Chroma's default local embedding model
  (all-MiniLM-L6-v2) is downloaded once on first use, about 80 MB.
"""

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from app.rag.knowledge_base import DOCUMENTS, Document

DEFAULT_TOP_K = 2

# Vector results less similar than this are treated as unrelated (tuned on the three
# documents and a few sample questions; revisit when the knowledge base grows).
MIN_SIMILARITY = 0.2

# Words that carry no meaning for matching. "beon" and "tech" are here too: every
# document mentions the company, so they would make every document look relevant.
_STOPWORDS = {
    "a", "about", "an", "and", "are", "at", "be", "by", "can", "do", "does", "for", "from",
    "has", "have", "how", "i", "in", "is", "it", "its", "it's", "me", "more", "of", "on", "or",
    "the", "their", "they", "this", "to", "what", "when", "where", "which", "who", "why",
    "with", "you", "your", "beon", "tech", "beon.tech", "company",
}


@dataclass(frozen=True)
class RetrievedDocument:
    id: str
    text: str
    score: float  # higher is more relevant, in the retriever's own units


class Retriever(Protocol):
    name: str

    def retrieve(self, question: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedDocument]: ...


def _words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    # Crude stemming so "services" matches "service" and "careers" matches "career".
    return {w.rstrip("s") if len(w) > 3 else w for w in words if w not in _STOPWORDS}


class ListRetriever:
    """Example 1: keyword overlap over a simple in-memory list."""

    name = "list"

    def __init__(self, documents: list[Document]) -> None:
        self._documents = [(doc, _words(doc.text)) for doc in documents]

    def retrieve(self, question: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedDocument]:
        question_words = _words(question)
        if not question_words:
            # Only the company name and filler words ("What is BEON.tech?"): a general
            # overview question, so return the first documents, which describe the company.
            return [RetrievedDocument(doc.id, doc.text, 0.0) for doc, _ in self._documents[:top_k]]
        scored = [
            RetrievedDocument(doc.id, doc.text, len(question_words & doc_words) / len(question_words))
            for doc, doc_words in self._documents
        ]
        # Documents sharing no word with the question are not relevant at all.
        relevant = [d for d in scored if d.score > 0]
        return sorted(relevant, key=lambda d: d.score, reverse=True)[:top_k]


class VectorRetriever:
    """Example 2: semantic search in an in-memory Chroma vector database."""

    name = "vector"

    def __init__(self, documents: list[Document]) -> None:
        import chromadb  # imported here so example 1 runs without chromadb installed

        client = chromadb.EphemeralClient()
        self._collection = client.get_or_create_collection(
            name="beon_knowledge_base",
            configuration={"hnsw": {"space": "cosine"}},
        )
        self._collection.upsert(ids=[d.id for d in documents], documents=[d.text for d in documents])

    def retrieve(self, question: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedDocument]:
        result = self._collection.query(
            query_texts=[question],
            n_results=top_k,
            include=["documents", "distances"],
        )
        ids, texts, distances = result["ids"][0], result["documents"][0], result["distances"][0]
        # Cosine distance 0..2; report similarity (1 = identical meaning) so higher is better.
        found = [RetrievedDocument(i, t, round(1 - d, 4)) for i, t, d in zip(ids, texts, distances)]
        # The nearest documents are returned even for unrelated questions; drop those.
        return [d for d in found if d.score >= MIN_SIMILARITY]


@lru_cache
def get_list_retriever() -> ListRetriever:
    return ListRetriever(DOCUMENTS)


@lru_cache
def get_vector_retriever() -> VectorRetriever:
    """Built once per process: embedding the documents is the slow part."""
    return VectorRetriever(DOCUMENTS)

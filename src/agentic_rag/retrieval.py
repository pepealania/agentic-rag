from __future__ import annotations

import numpy as np
import faiss
from rank_bm25 import BM25Okapi

from agentic_rag.embeddings import EmbeddingModel
from agentic_rag.hybrid_retrieval import (
    build_bm25_index,
    rank_retrieval_indices,
)
from agentic_rag.schemas import Chunk, RetrievedChunk


class VectorStore:
    """FAISS-backed vector store for chunk retrieval."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        search_mode: str = "dense",
        filter_by_employee: bool = False,
    ) -> None:
        self.embedding_model = embedding_model
        if search_mode not in {"dense", "bm25", "hybrid"}:
            raise ValueError(
                "search_mode must be one of: dense, bm25, hybrid."
            )
        self.search_mode = search_mode
        self.filter_by_employee = filter_by_employee
        self.index: faiss.Index | None = None
        self.chunks: list[Chunk] = []
        self.bm25_index: BM25Okapi | None = None

    def build(self, chunks: list[Chunk]) -> None:
        """Build a FAISS index from document chunks."""

        self.chunks = list(chunks)
        self.bm25_index = build_bm25_index(
            [chunk.text for chunk in self.chunks]
        )

        if not chunks:
            self.index = None
            return

        texts = [chunk.text for chunk in chunks]

        embeddings = self.embedding_model.embed_documents(texts)

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

    def search(
        self,
        query: str,
        top_k: int = 5,
        employee_filter_ids: tuple[str, ...] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve chunks using configured dense, BM25, or hybrid ranking."""

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if self.index is None or not self.chunks:
            return []

        query_embedding = self.embedding_model.embed_query(query)

        query_vector = np.asarray(
            query_embedding,
            dtype=np.float32,
        ).reshape(1, -1)

        scores, indices = self.index.search(
            query_vector,
            len(self.chunks),
        )

        dense_scores = np.full(
            len(self.chunks),
            -np.inf,
            dtype=np.float32,
        )
        valid_indices = indices[0] >= 0
        dense_scores[indices[0][valid_indices]] = scores[0][valid_indices]
        ranked_indices = rank_retrieval_indices(
            query,
            dense_scores,
            self.bm25_index,
            [chunk.employee_id for chunk in self.chunks],
            top_k,
            search_mode=self.search_mode,
            filter_by_employee=self.filter_by_employee,
            employee_filter_ids=employee_filter_ids,
        )

        results: list[RetrievedChunk] = []

        for index in ranked_indices:
            chunk = self.chunks[index]

            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    source=chunk.source,
                    text=chunk.text,
                    chunk_index=chunk.chunk_index,
                    score=float(dense_scores[index]),
                    employee_id=chunk.employee_id,
                )
            )

        return results

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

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
        self.index_id: str | None = None

    def build(self, chunks: list[Chunk]) -> None:
        """Build a FAISS index from document chunks."""

        self.chunks = list(chunks)
        self.index_id = None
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

    @staticmethod
    def _chunks_fingerprint(chunks: list[Chunk]) -> str:
        serialized = json.dumps(
            [chunk.model_dump(mode="json") for chunk in chunks],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def save(self, directory: Path, metadata: dict[str, Any]) -> str:
        """Persist the exact FAISS index and its ordered chunk records."""

        if self.index is None or not self.chunks:
            raise RuntimeError("Build a non-empty vector store before saving.")

        directory.mkdir(parents=True, exist_ok=True)
        index_path = directory / "index.faiss"
        chunks_path = directory / "chunks.json"
        manifest_path = directory / "manifest.json"

        chunks_path.write_text(
            json.dumps(
                [chunk.model_dump(mode="json") for chunk in self.chunks],
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        faiss.write_index(self.index, str(index_path))
        manifest = {
            "metadata": metadata,
            "chunks_sha256": self._chunks_fingerprint(self.chunks),
            "index_sha256": hashlib.sha256(
                index_path.read_bytes()
            ).hexdigest(),
        }
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.index_id = self._bundle_fingerprint(index_path, manifest)
        return self.index_id

    def load(
        self,
        directory: Path,
        expected_chunks: list[Chunk],
        expected_metadata: dict[str, Any],
    ) -> str:
        """Load a persisted index only when its chunks and config match."""

        index_path = directory / "index.faiss"
        chunks_path = directory / "chunks.json"
        manifest_path = directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("metadata") != expected_metadata:
            raise ValueError(
                f"Retrieval bundle configuration does not match: {directory}"
            )

        chunks_data = json.loads(chunks_path.read_text(encoding="utf-8"))
        loaded_chunks = [
            Chunk.model_validate(chunk_data) for chunk_data in chunks_data
        ]
        expected_fingerprint = self._chunks_fingerprint(expected_chunks)
        if (
            manifest.get("chunks_sha256") != expected_fingerprint
            or self._chunks_fingerprint(loaded_chunks) != expected_fingerprint
        ):
            raise ValueError(
                f"Retrieval bundle chunks do not match the corpus: {directory}"
            )

        index_fingerprint = hashlib.sha256(index_path.read_bytes()).hexdigest()
        if manifest.get("index_sha256") != index_fingerprint:
            raise ValueError(
                f"Retrieval bundle index checksum does not match: {directory}"
            )

        index = faiss.read_index(str(index_path))
        if index.ntotal != len(loaded_chunks):
            raise ValueError(
                f"Retrieval bundle index size does not match its chunks: {directory}"
            )

        self.index = index
        self.chunks = loaded_chunks
        self.bm25_index = build_bm25_index(
            [chunk.text for chunk in self.chunks]
        )
        self.index_id = self._bundle_fingerprint(index_path, manifest)
        return self.index_id

    @staticmethod
    def _bundle_fingerprint(index_path: Path, manifest: dict[str, Any]) -> str:
        digest = hashlib.sha256(index_path.read_bytes())
        digest.update(
            json.dumps(
                manifest,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        return digest.hexdigest()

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

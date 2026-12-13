from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agentic_rag.chunking import chunk_document_by_words
from agentic_rag.schemas import Chunk, Document

if TYPE_CHECKING:
    from agentic_rag.retrieval import VectorStore


def load_domain_documents(corpus_dir: Path) -> list[dict[str, Any]]:
    """Load and normalize the domain corpus from JSONL files."""

    if not corpus_dir.is_dir():
        raise FileNotFoundError(
            f"Domain corpus directory does not exist: {corpus_dir}"
        )

    jsonl_paths = sorted(corpus_dir.rglob("*.jsonl"))
    if not jsonl_paths:
        raise FileNotFoundError(
            f"No .jsonl files found under: {corpus_dir}"
        )

    documents: list[dict[str, Any]] = []
    for jsonl_path in jsonl_paths:
        with jsonl_path.open("r", encoding="utf-8") as corpus_file:
            for line_number, line in enumerate(corpus_file, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {jsonl_path}:{line_number}"
                    ) from exc

                if not isinstance(record, dict):
                    raise ValueError(
                        f"Expected a JSON object in {jsonl_path}:{line_number}"
                    )

                document_id = record.get("document_id")
                if not document_id:
                    raise ValueError(
                        f"Missing document_id in {jsonl_path}:{line_number}"
                    )

                text = record.get("content") or record.get("text")
                if text is None:
                    raise ValueError(
                        f"Missing content or text in {jsonl_path}:{line_number}"
                    )

                metadata = record.get("source_metadata", {})
                source = (
                    record.get("source")
                    or (
                        metadata.get("source")
                        if isinstance(metadata, dict)
                        else None
                    )
                    or str(jsonl_path)
                )
                documents.append(
                    {
                        **record,
                        "document_id": str(document_id),
                        "content": str(text),
                        "source": str(source),
                    }
                )

    if not documents:
        raise ValueError(f"No corpus documents were loaded from: {corpus_dir}")

    return documents


def chunk_domain_documents(
    documents: list[dict[str, Any]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Chunk normalized domain documents using the shared word chunker."""

    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(
            chunk_document_by_words(
                Document(
                    document_id=str(document["document_id"]),
                    source=str(document["source"]),
                    text=str(document["content"]),
                    employee_id=(
                        str(document["employee_id"])
                        if document.get("employee_id") is not None
                        else None
                    ),
                ),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )

    return chunks


def load_or_build_domain_vector_store(
    documents: list[dict[str, Any]],
    config: dict[str, Any],
    bundle_dir: Path,
) -> VectorStore:
    from agentic_rag.embeddings import EmbeddingModel
    from agentic_rag.retrieval import VectorStore

    retrieval_config = config.get("retrieval", {})
    embedding_config = config.get("embeddings", {})
    embedding_name = embedding_config.get(
        "name",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    chunk_size = int(retrieval_config.get("chunk_size", 500))
    chunk_overlap = int(retrieval_config.get("chunk_overlap", 50))
    search_mode = retrieval_config.get("search_mode", "dense")
    filter_by_employee = bool(
        retrieval_config.get("filter_by_employee", False)
    )
    chunks = chunk_domain_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    metadata = {
        "embedding_model": embedding_name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "top_k": int(retrieval_config.get("top_k", 5)),
        "search_mode": search_mode,
        "filter_by_employee": filter_by_employee,
    }
    vector_store = VectorStore(
        EmbeddingModel(embedding_name),
        search_mode=search_mode,
        filter_by_employee=filter_by_employee,
    )
    manifest_path = bundle_dir / "manifest.json"
    if manifest_path.exists():
        vector_store.load(bundle_dir, chunks, metadata)
    else:
        vector_store.build(chunks)
        vector_store.save(bundle_dir, metadata)
    return vector_store

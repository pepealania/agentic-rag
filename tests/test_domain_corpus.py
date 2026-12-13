import json

import numpy as np
import pytest

from agentic_rag.domain_corpus import (
    chunk_domain_documents,
    load_domain_documents,
)


class FakeEmbeddingModel:
    def embed_documents(self, texts):
        return np.asarray(
            [
                [1.0, 0.0] if "target" in text else [0.0, 1.0]
                for text in texts
            ],
            dtype=np.float32,
        )

    def embed_query(self, query):
        return np.asarray([1.0, 0.0], dtype=np.float32)


def test_domain_loader_normalizes_content_and_text_records(tmp_path):
    corpus_path = tmp_path / "corpus.jsonl"
    records = [
        {
            "document_id": "doc-content",
            "content": "first content",
            "employee_id": "EMP-AUD-001",
        },
        {
            "document_id": "doc-text",
            "text": "second text",
            "source_metadata": {"source": "source.txt"},
        },
    ]
    corpus_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    documents = load_domain_documents(tmp_path)
    chunks = chunk_domain_documents(documents, chunk_size=10, chunk_overlap=2)

    assert [document["content"] for document in documents] == [
        "first content",
        "second text",
    ]
    assert [document["source"] for document in documents] == [
        str(corpus_path),
        "source.txt",
    ]
    assert [chunk.document_id for chunk in chunks] == [
        "doc-content",
        "doc-text",
    ]
    assert chunks[0].employee_id == "EMP-AUD-001"


@pytest.mark.parametrize("search_mode", ["dense", "bm25", "hybrid"])
def test_baseline_and_shared_vector_store_return_same_chunks(
    tmp_path,
    search_mode,
):
    from agentic_rag.retrieval import VectorStore
    from src.rag_baseline import RAGBaseline

    corpus_path = tmp_path / "corpus.jsonl"
    corpus_path.write_text(
        json.dumps(
            {
                "document_id": "doc-1",
                "content": "target evidence for a controlled comparison",
                "employee_id": "EMP-AUD-001",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    documents = load_domain_documents(tmp_path)
    embedding_model = FakeEmbeddingModel()

    baseline = RAGBaseline.__new__(RAGBaseline)
    baseline.documents = documents
    baseline.chunks = []
    baseline.chunk_documents = []
    baseline.chunk_size = 4
    baseline.chunk_overlap = 1
    baseline.top_k = 2
    baseline.index = None
    baseline.bm25_index = None
    baseline.vector_store = VectorStore(
        embedding_model,
        search_mode=search_mode,
        filter_by_employee=True,
    )
    baseline.build_chunks()
    baseline.build_index()

    shared_store = VectorStore(
        embedding_model,
        search_mode=search_mode,
        filter_by_employee=True,
    )
    shared_store.build(
        chunk_domain_documents(
            documents,
            chunk_size=4,
            chunk_overlap=1,
        )
    )

    baseline_results = baseline.retrieve(
        "target evidence EMP-AUD-001",
        employee_filter_ids=("EMP-AUD-001",),
    )
    shared_results = shared_store.search(
        "target evidence EMP-AUD-001",
        top_k=2,
        employee_filter_ids=("EMP-AUD-001",),
    )

    assert [result["chunk_id"] for result in baseline_results] == [
        result.chunk_id for result in shared_results
    ]
    assert [result["content"] for result in baseline_results] == [
        result.text for result in shared_results
    ]

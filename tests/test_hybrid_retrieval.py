import numpy as np

from agentic_rag.hybrid_retrieval import (
    build_bm25_index,
    extract_employee_ids,
    rank_retrieval_indices,
)
from agentic_rag.evidence import EvidenceAgent
from agentic_rag.retrieval import VectorStore
from agentic_rag.schemas import Chunk, Question
from experiments.domain_qa_helpers import calculate_expected_evidence_metrics


class FakeEmbeddingModel:
    def embed_documents(self, texts):
        return np.asarray(
            [
                [0.0, 1.0] if "target" in text else [1.0, 0.0]
                for text in texts
            ],
            dtype=np.float32,
        )

    def embed_query(self, query):
        return np.asarray([1.0, 0.0], dtype=np.float32)


def test_employee_filter_keeps_results_with_matching_employee_only():
    texts = [
        "Se verificó la evidencia documental del periodo.",
        "La evaluación tiene evidencia y una calificación.",
    ]
    bm25_index = build_bm25_index(texts)

    results = rank_retrieval_indices(
        "¿Qué evidencia corresponde a EMP-AUD-001?",
        dense_scores=[0.1, 0.99],
        bm25_index=bm25_index,
        employee_ids=["EMP-AUD-001", "EMP-AUD-002"],
        top_k=2,
        search_mode="hybrid",
        filter_by_employee=True,
    )

    assert results == [0]
    assert extract_employee_ids("emp-aud-001 y EMP-AUD-002") == (
        "EMP-AUD-001",
        "EMP-AUD-002",
    )


def test_bm25_mode_ranks_exact_keyword_matches():
    texts = [
        "Resumen anual de desempeño y objetivos.",
        "La evaluación registra discrepancia en la calificación 4.5.",
        "Seguimiento de objetivos pendientes.",
    ]
    bm25_index = build_bm25_index(texts)

    results = rank_retrieval_indices(
        "discrepancia calificación 4.5",
        dense_scores=[0.99, 0.2, 0.5],
        bm25_index=bm25_index,
        employee_ids=[None, None, None],
        top_k=1,
        search_mode="bm25",
        filter_by_employee=False,
    )

    assert results == [1]


def test_hybrid_ranking_can_promote_a_keyword_match_over_dense_order():
    texts = [
        "Resumen anual de desempeño y objetivos.",
        "Seguimiento de objetivos pendientes.",
        "La evaluación registra discrepancia en la calificación 4.5.",
    ]
    bm25_index = build_bm25_index(texts)

    results = rank_retrieval_indices(
        "discrepancia calificación 4.5",
        dense_scores=[0.99, 0.8, 0.2],
        bm25_index=bm25_index,
        employee_ids=[None, None, None],
        top_k=1,
        search_mode="hybrid",
        filter_by_employee=False,
    )

    assert results == [2]


def test_vector_store_applies_employee_filter_before_top_k():
    store = VectorStore(
        FakeEmbeddingModel(),
        search_mode="hybrid",
        filter_by_employee=True,
    )
    store.build(
        [
            Chunk(
                chunk_id="target_chunk",
                document_id="target",
                source="corpus.jsonl",
                text="target evidence for this employee",
                chunk_index=0,
                employee_id="EMP-AUD-001",
            ),
            Chunk(
                chunk_id="other_chunk",
                document_id="other",
                source="corpus.jsonl",
                text="unrelated evidence for another employee",
                chunk_index=0,
                employee_id="EMP-AUD-002",
            ),
        ]
    )

    agent = EvidenceAgent(store, top_k=1)
    result = agent.run(
        {
            "question": Question(
                question_id="q1",
                question="¿Qué evidencia existe?",
            ),
            "employee_id": "EMP-AUD-001",
        }
    )

    assert [
        chunk.document_id for chunk in result["retrieved_chunks"]
    ] == ["target"]
    assert result["retrieved_chunks"][0].employee_id == "EMP-AUD-001"


def test_vector_store_bundle_reuses_index_and_ordered_chunks(tmp_path):
    chunks = [
        Chunk(
            chunk_id="target_chunk",
            document_id="target",
            source="corpus.jsonl",
            text="target evidence for this employee",
            chunk_index=0,
            employee_id="EMP-AUD-001",
        ),
        Chunk(
            chunk_id="other_chunk",
            document_id="other",
            source="corpus.jsonl",
            text="unrelated evidence for another employee",
            chunk_index=0,
            employee_id="EMP-AUD-002",
        ),
    ]
    metadata = {
        "embedding_model": "test-model",
        "chunk_size": 500,
        "chunk_overlap": 50,
        "top_k": 1,
        "search_mode": "hybrid",
        "filter_by_employee": True,
    }
    original = VectorStore(
        FakeEmbeddingModel(),
        search_mode="hybrid",
        filter_by_employee=True,
    )
    original.build(chunks)
    original_index_id = original.save(tmp_path, metadata)

    loaded = VectorStore(
        FakeEmbeddingModel(),
        search_mode="hybrid",
        filter_by_employee=True,
    )
    loaded_index_id = loaded.load(tmp_path, chunks, metadata)

    assert loaded_index_id == original_index_id
    assert loaded.chunks == chunks
    assert [
        chunk.chunk_id
        for chunk in loaded.search(
            "target evidence EMP-AUD-001",
            top_k=1,
            employee_filter_ids=("EMP-AUD-001",),
        )
    ] == ["target_chunk"]


def test_expected_evidence_metrics_use_unique_document_ids():
    metrics = calculate_expected_evidence_metrics(
        ["doc-1", "doc-2", "doc-3"],
        [
            {"document_id": "doc-1", "chunk_id": "doc-1_chunk_0"},
            {"document_id": "doc-1", "chunk_id": "doc-1_chunk_1"},
            {"document_id": "doc-4", "chunk_id": "doc-4_chunk_0"},
        ],
    )

    assert metrics["expected_evidence_precision"] == 0.5
    assert metrics["expected_evidence_recall"] == 1 / 3
    assert metrics["expected_evidence_f1"] == 0.4

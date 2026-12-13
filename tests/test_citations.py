from agentic_rag.citations import calculate_citation_validity


def test_citation_validity_requires_matching_document_and_chunk_ids():
    citations = [
        {"document_id": "doc-1", "chunk_id": "chunk-1"},
        {"document_id": "doc-1", "chunk_id": "not-retrieved"},
    ]
    retrieved = [
        {"document_id": "doc-1", "chunk_id": "chunk-1"},
    ]

    assert calculate_citation_validity(citations, retrieved) == 0.5


def test_citation_validity_accepts_model_like_records():
    class Record:
        def __init__(self, document_id, chunk_id):
            self.document_id = document_id
            self.chunk_id = chunk_id

    assert calculate_citation_validity(
        [Record("doc-1", "chunk-1")],
        [Record("doc-1", "chunk-1")],
    ) == 1.0

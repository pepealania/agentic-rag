from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def _field(item: Any, name: str) -> Any:
    if isinstance(item, dict):
        return item.get(name)
    return getattr(item, name, None)


def calculate_citation_validity(
    citations: Sequence[Any],
    retrieved_items: Sequence[Any],
) -> float:
    if not citations:
        return 0.0

    retrieved_pairs = {
        (str(document_id).strip(), str(chunk_id).strip())
        for item in retrieved_items
        if (document_id := _field(item, "document_id")) is not None
        and (chunk_id := _field(item, "chunk_id")) is not None
    }
    valid_count = sum(
        1
        for citation in citations
        if (
            str(_field(citation, "document_id") or "").strip(),
            str(_field(citation, "chunk_id") or "").strip(),
        )
        in retrieved_pairs
    )
    return valid_count / len(citations)

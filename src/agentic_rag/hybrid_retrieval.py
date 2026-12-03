from __future__ import annotations

import re
from collections.abc import Sequence

from rank_bm25 import BM25Okapi


_EMPLOYEE_CODE_PATTERN = re.compile(r"\bEMP-AUD-\d{3}\b", re.IGNORECASE)
_TOKEN_PATTERN = re.compile(r"EMP-AUD-\d{3}|[\w]+", re.IGNORECASE)
_RRF_K = 60


def tokenize(text: str) -> list[str]:
    return [token.casefold() for token in _TOKEN_PATTERN.findall(text)]


def extract_employee_ids(
    text: str,
    employee_id: str | None = None,
) -> tuple[str, ...]:
    matches = _EMPLOYEE_CODE_PATTERN.findall(text)
    if employee_id:
        matches.append(employee_id)
    return tuple(
        dict.fromkeys(
            code.upper()
            for code in matches
        )
    )


def build_bm25_index(texts: Sequence[str]) -> BM25Okapi | None:
    tokenized_texts = [tokenize(text) for text in texts]
    if not any(tokenized_texts):
        return None
    return BM25Okapi(tokenized_texts)


def rank_retrieval_indices(
    query: str,
    dense_scores: Sequence[float],
    bm25_index: BM25Okapi | None,
    employee_ids: Sequence[str | None],
    top_k: int,
    *,
    search_mode: str = "hybrid",
    filter_by_employee: bool = True,
    employee_filter_ids: Sequence[str] | None = None,
) -> list[int]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if search_mode not in {"dense", "bm25", "hybrid"}:
        raise ValueError(
            "search_mode must be one of: dense, bm25, hybrid."
        )
    if len(dense_scores) != len(employee_ids):
        raise ValueError(
            "dense_scores and employee_ids must have matching lengths."
        )
    if search_mode in {"bm25", "hybrid"} and bm25_index is None:
        raise RuntimeError("BM25 index has not been built.")

    candidates = list(range(len(employee_ids)))
    if filter_by_employee:
        target_ids = {
            employee_id.upper()
            for employee_id in (employee_filter_ids or extract_employee_ids(query))
        }
        if target_ids:
            candidates = [
                index
                for index in candidates
                if employee_ids[index] is not None
                and employee_ids[index].upper() in target_ids
            ]

    if not candidates:
        return []

    dense_ranking = sorted(
        candidates,
        key=lambda index: float(dense_scores[index]),
        reverse=True,
    )
    if search_mode == "dense":
        return dense_ranking[:top_k]

    query_tokens = tokenize(query)
    if not query_tokens:
        if search_mode == "bm25":
            return []
        return dense_ranking[:top_k]

    bm25_scores = bm25_index.get_scores(query_tokens)
    sparse_candidates = [
        index
        for index in candidates
        if any(token in bm25_index.doc_freqs[index] for token in query_tokens)
    ]
    sparse_ranking = sorted(
        sparse_candidates,
        key=lambda index: float(bm25_scores[index]),
        reverse=True,
    )

    if search_mode == "bm25":
        return sparse_ranking[:top_k]
    if not sparse_ranking:
        return dense_ranking[:top_k]

    dense_ranks = {
        index: rank
        for rank, index in enumerate(dense_ranking, start=1)
    }
    sparse_ranks = {
        index: rank
        for rank, index in enumerate(sparse_ranking, start=1)
    }
    fused_scores = {
        index: 1.0 / (_RRF_K + dense_ranks[index])
        + (
            1.0 / (_RRF_K + sparse_ranks[index])
            if index in sparse_ranks
            else 0.0
        )
        for index in candidates
    }

    return sorted(
        candidates,
        key=lambda index: (
            fused_scores[index],
            float(dense_scores[index]),
        ),
        reverse=True,
    )[:top_k]

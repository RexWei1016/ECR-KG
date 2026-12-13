"""Candidate pool construction (Paper §3.3; Algorithm 2, lines 4-8)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Sequence

import numpy as np

from ..index.chroma_store import SearchHit

SearchFn = Callable[[np.ndarray, int], List[SearchHit]]


@dataclass
class PoolEntry:
    passage_id: str
    text: str
    metadata: Dict[str, Any]
    min_distance: float
    first_query: int
    distances: Dict[int, float] = field(default_factory=dict)


def build_pool(query_vectors: Sequence[np.ndarray], search: SearchFn, depth: int) -> List[PoolEntry]:
    """Retrieve ``depth`` passages per (sub-)query, merge and deduplicate.

    Algorithm 2, lines 4-8. Every query is searched to the same depth (``k``
    in the paper); results are merged in query order, each query's hits in
    rank order; duplicates (same ``passage_id``) keep their first position
    and record their smallest distance. The pool is not truncated, so its
    size is at most ``len(query_vectors) * depth``.
    """
    pool: Dict[str, PoolEntry] = {}
    for qi, vec in enumerate(query_vectors):
        for pid, dist, text, meta in search(vec, depth):
            entry = pool.get(pid)
            if entry is None:
                pool[pid] = PoolEntry(pid, text, meta, dist, qi, {qi: dist})
            else:
                entry.min_distance = min(entry.min_distance, dist)
                entry.distances[qi] = min(dist, entry.distances.get(qi, dist))
    return list(pool.values())


def rank_by_dense(pool: Sequence[PoolEntry], k: int) -> List[PoolEntry]:
    """Variants without re-ranking: nearest ``min_distance`` first, ties keep pool order.

    Ordering for the non-re-ranked variants is not specified by the paper;
    dense similarity (smallest distance over the sub-queries) is used.
    """
    order = sorted(range(len(pool)), key=lambda i: pool[i].min_distance)
    return [pool[i] for i in order[:k]]

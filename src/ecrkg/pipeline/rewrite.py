"""Entity-centric query rewriting (Paper §3.3; Algorithm 2, line 2)."""

from __future__ import annotations

from typing import List, Sequence

from ..prompts import SUBQUERY_TEMPLATE


def make_subquery(entity: str) -> str:
    """``Template(v)`` -- Paper §3.3 template; single quotes are an implementation choice."""
    return SUBQUERY_TEMPLATE.replace("{entity}", entity)


def make_subqueries(entities: Sequence[str], original_query: str) -> List[str]:
    """``Q <- {q} U {Template(v) : v in V_q}`` -- Algorithm 2, line 2.

    Returns n template sub-queries (in entity order) followed by the original
    query, i.e. n + 1 texts; with n = 0 only the original query remains.
    The ordering (templates first, original query last) is not specified by
    the paper (implementation choice).
    """
    return [make_subquery(e) for e in entities] + [original_query]

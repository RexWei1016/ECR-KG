"""Approximate graph edit distance and GED re-ranking (Paper §3.4; Eq. 1-2;
Fig. 2; Algorithm 2, lines 9-13).

GED (Eq. 1) is approximated with bipartite matching (Riesen and Bunke [23]),
solved as a linear assignment, in the form drawn in the paper's Fig. 2:

1. Edit-cost matrix C of size (n+m) x (n+m) over the nodes of G_q (n) and
   G_p (m), with node costs only (Fig. 2): ``C[i, j] = c_sub(u_i, v_j) =
   1 - sim(u_i, v_j)``; ``C[i, m+i] = 1`` (deletion, epsilon column) and
   ``C[n+j, j] = 1`` (insertion, epsilon row); other entries of these two
   blocks are infinite; the bottom-right block is 0.
2. ``scipy.optimize.linear_sum_assignment`` gives the node mapping phi. It is a
   Jonker-Volgenant solver for the same linear assignment problem solved by
   the Hungarian algorithm (same optimal cost; among equal-cost assignments
   the one returned depends on the solver).
3. "Edge costs follow the node assignment" (Fig. 2): d(p) is the cost of the
   complete edit path implied by phi -- node substitutions/deletions/
   insertions plus, for every ordered node pair, the minimum-cost assignment
   between the parallel edges of G_q and those of G_p under phi; edges whose
   end node is deleted or inserted are deleted or inserted. d(p) is an upper
   bound of the exact GED.

Note: the formulation of Riesen and Bunke [23] adds an estimate of the local
edge-assignment cost to each cell of C. Fig. 2 draws C with node costs only
and states that edge costs follow the node assignment; this code follows
Fig. 2 (see README, "Points the paper leaves open").

Costs: node substitution ``1 - cos(Dragon(name_u), Dragon(name_v))`` (Paper
§3.4); node insertion/deletion 1 (Fig. 2); edge insertion/deletion 1 and edge
substitution ``1 - cos(Dragon(predicate))`` (0 for identical predicates)
are not specified by the paper (implementation choice). Identical
strings cost exactly 0. Costs are not clipped. There is no timeout and no
fallback: the approximation always returns a finite value. If G_q is empty
(no query entities), ``d(p) = |V_p| + |E_p|``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Callable, Dict, List, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

TermVectors = Callable[[Sequence[str]], np.ndarray]

_BIG = 1e12  # stands in for an infinite (forbidden) cell


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def score_from_distance(d: float, alpha: float = 0.2) -> float:
    """Reporting score, Paper §3.4 Eq. (2); Algorithm 2, line 11.

    ``S = 1 - (2 / (1 + exp(-alpha * d)) - 1)``, clamped to [0, 1] (implementation
    choice). Reporting only; never used for ranking.
    """
    s = 1.0 - (2.0 / (1.0 + math.exp(-alpha * d)) - 1.0)
    return max(0.0, min(1.0, s))


def _pair_index(g: nx.MultiDiGraph) -> Dict[Tuple[str, str], List[str]]:
    """Predicates of the parallel edges of every ordered node pair."""
    pair: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for u, v, data in g.edges(data=True):
        pair[(u, v)].append(data.get("predicate") or "")
    return pair


class ApproxGED:
    """Bipartite (Riesen-Bunke) approximate GED with Dragon-cosine costs.

    Paper §3.4; Algorithm 2, line 10.
    """

    def __init__(
        self,
        term_vectors: TermVectors,
        node_indel: float = 1.0,
        edge_indel: float = 1.0,
        alpha: float = 0.2,
    ):
        self.term_vectors = term_vectors
        self.node_indel = float(node_indel)
        self.edge_indel = float(edge_indel)
        self.alpha = float(alpha)
        self._vec: Dict[str, np.ndarray] = {}

    # -- costs ---------------------------------------------------------------
    def _ensure(self, terms: Sequence[str]) -> None:
        missing = [t for t in dict.fromkeys(terms) if t not in self._vec]
        if missing:
            vecs = self.term_vectors(missing)
            for t, v in zip(missing, vecs):
                self._vec[t] = np.asarray(v, dtype=np.float64)

    def sub_cost(self, a: str, b: str) -> float:
        """``c_sub = 1 - sim(a, b)`` with sim the Dragon cosine (Paper §3.4)."""
        if a == b:
            return 0.0
        self._ensure([a, b])
        return 1.0 - _cos(self._vec[a], self._vec[b])

    def node_sub_cost(self, u: str, v: str) -> float:
        """Node substitution, Paper §3.4: ``c_sub(u, v) = 1 - sim(u, v)``."""
        return self.sub_cost(u, v)

    def edge_sub_cost(self, p: str, q: str) -> float:
        """Edge substitution ``1 - cos(Dragon(p), Dragon(q))`` (implementation choice)."""
        return self.sub_cost(p, q)

    def edge_assignment_cost(self, a: Sequence[str], b: Sequence[str]) -> float:
        """Minimum cost to edit edge multiset ``a`` (predicates) into ``b``."""
        na, nb = len(a), len(b)
        if na == 0 or nb == 0:
            return self.edge_indel * (na + nb)
        size = na + nb
        c = np.zeros((size, size))
        c[:na, nb:] = _BIG
        c[na:, :nb] = _BIG
        for i, p in enumerate(a):
            for j, q in enumerate(b):
                c[i, j] = self.edge_sub_cost(p, q)
            c[i, nb + i] = self.edge_indel
        for j in range(nb):
            c[na + j, j] = self.edge_indel
        rows, cols = linear_sum_assignment(c)
        return float(c[rows, cols].sum())

    # -- distance ------------------------------------------------------------
    def assignment(self, gq: nx.MultiDiGraph, gp: nx.MultiDiGraph) -> Dict[str, str | None]:
        """Node mapping phi (``None`` = deletion) from the (n+m)x(n+m) node-cost matrix (Fig. 2)."""
        uq = list(gq.nodes())
        vp = list(gp.nodes())
        n, m = len(uq), len(vp)
        self._ensure(uq + vp)
        c = np.zeros((n + m, n + m))
        c[:n, m:] = _BIG
        c[n:, :m] = _BIG
        for i, u in enumerate(uq):
            for j, v in enumerate(vp):
                c[i, j] = self.node_sub_cost(u, v)
            c[i, m + i] = self.node_indel
        for j in range(m):
            c[n + j, j] = self.node_indel
        rows, cols = linear_sum_assignment(c)
        phi: Dict[str, str | None] = {}
        for r, col in zip(rows, cols):
            if r < n:
                phi[uq[r]] = vp[col] if col < m else None
        return phi

    def distance(self, gq: nx.MultiDiGraph, gp: nx.MultiDiGraph) -> float:
        """``d(p) ~= GED(G_q, G_p)`` -- Paper §3.4 Eq. (1); Algorithm 2, line 10.

        Cost of the edit path implied by the bipartite node assignment.
        """
        nq, np_ = gq.number_of_nodes(), gp.number_of_nodes()
        if nq == 0 and np_ == 0:
            return 0.0
        if nq == 0:
            return self.node_indel * np_ + self.edge_indel * gp.number_of_edges()
        if np_ == 0:
            return self.node_indel * nq + self.edge_indel * gq.number_of_edges()

        phi = self.assignment(gq, gp)
        preds = [p or "" for _, _, p in gq.edges(data="predicate")] + [p or "" for _, _, p in gp.edges(data="predicate")]
        self._ensure(preds)
        cost = 0.0
        mapped = set()
        for u, v in phi.items():
            if v is None:
                cost += self.node_indel
            else:
                cost += self.node_sub_cost(u, v)
                mapped.add(v)
        cost += self.node_indel * sum(1 for v in gp.nodes() if v not in mapped)

        eq, ep = _pair_index(gq), _pair_index(gp)
        handled = set()
        for (a, b), preds in eq.items():
            pa, pb = phi.get(a), phi.get(b)
            if pa is None or pb is None:
                cost += self.edge_indel * len(preds)
                continue
            handled.add((pa, pb))
            cost += self.edge_assignment_cost(preds, ep.get((pa, pb), []))
        for pair, preds in ep.items():
            if pair not in handled:
                cost += self.edge_indel * len(preds)
        return float(cost)

    def score(self, d: float) -> float:
        """Eq. (2) with this instance's alpha (reporting only)."""
        return score_from_distance(d, self.alpha)


def rank_by_distance(pool_ids: Sequence[str], distances: Dict[str, float], k: int) -> List[str]:
    """Algorithm 2, line 13: the k passages with the smallest d(p).

    Stable sort on d alone (dense scores are not used); ties keep the pool
    order (implementation choice).
    """
    order = sorted(range(len(pool_ids)), key=lambda i: distances[pool_ids[i]])
    return [pool_ids[i] for i in order[:k]]

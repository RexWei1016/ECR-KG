"""Query graph G_q = (V_q, E_q) (Paper §3.3; Algorithm 2, line 3).

Nodes: exactly V_q (isolated nodes kept; ``entity_class`` is None because the
query side does not classify entities). Edges, per the paper, come from
explicit predicates in the sub-queries plus co-occurrence of entities within
the same sub-query. How these are obtained is not specified by the paper; the
neutral rules used here are:

* predicate edges: ``triple_fn(text)`` is applied to every graph text; a
  triple is kept only if its stripped subject and object are both exactly V_q
  strings; direction subject -> object, ``predicate`` from the triple,
  ``evidence`` None;
* co-occurrence edges: V_q entities occurring in the same text
  (case-insensitive substring) are linked pairwise, directed by order of first
  occurrence in that text, ``predicate = "co-occurs with"``; each unordered
  pair gets at most one co-occurrence edge in the whole graph. These are added
  even when a predicate edge already links the pair.

No normalisation is applied (Paper §3.3).
"""

from __future__ import annotations

from itertools import combinations
from typing import Callable, Dict, List, Sequence

import networkx as nx

COOCCURRENCE_PREDICATE = "co-occurs with"

TripleFn = Callable[[str], List[Dict[str, str]]]


def build_query_graph(graph_texts: Sequence[str], entities: Sequence[str], triple_fn: TripleFn | None) -> nx.MultiDiGraph:
    """``G_q <- BuildQueryGraph(Q, V_q)`` -- Algorithm 2, line 3."""
    g = nx.MultiDiGraph()
    vq = list(dict.fromkeys(entities))
    vq_set = set(vq)
    for name in vq:
        g.add_node(name, label=name, entity_class=None)

    if triple_fn is not None:
        for text in graph_texts:
            for t in triple_fn(text):
                s = (t.get("subject") or "").strip()
                o = (t.get("object") or "").strip()
                p = t.get("predicate")
                if s in vq_set and o in vq_set and isinstance(p, str):
                    g.add_edge(s, o, predicate=p, evidence=None)

    linked = set()
    for text in graph_texts:
        low = text.lower()
        present = []
        for name in vq:
            pos = low.find(name.lower())
            if pos >= 0:
                present.append((pos, vq.index(name), name))
        present.sort()
        for (_, _, a), (_, _, b) in combinations(present, 2):
            key = frozenset((a, b))
            if a == b or key in linked:
                continue
            linked.add(key)
            g.add_edge(a, b, predicate=COOCCURRENCE_PREDICATE, evidence=None)
    return g

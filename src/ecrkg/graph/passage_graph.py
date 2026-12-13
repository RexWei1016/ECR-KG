"""Passage graphs G_p (Paper §3.2; Algorithm 1, lines 7-9).

G_p is a NetworkX directed multigraph. Node id = surface string of the
entity (no normalisation, Paper §3.2); node attributes ``label`` and
``entity_class``; edge attributes ``predicate`` and ``evidence``. All stage-1
entities are nodes, including isolated ones (Algorithm 1, line 8).

Serialisation is plain JSON (no pickle)::

    {"entities": [{"name", "class"}], "triples": [{"subject", "predicate", "object", "evidence"}]}

and is stored in the vector-store metadata field ``kg`` (Paper §3.2).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Optional

import networkx as nx


def build_passage_graph(entities: List[Mapping[str, Any]], triples: List[Mapping[str, Any]]) -> nx.MultiDiGraph:
    """``G_p <- DirectedMultiGraph(V_p, E_p)`` -- Algorithm 1, lines 7-8."""
    g = nx.MultiDiGraph()
    for ent in entities:
        name = ent["name"]
        if name not in g:
            g.add_node(name, label=name, entity_class=ent.get("class"))
    for t in triples:
        s, o = t["subject"], t["object"]
        for n in (s, o):
            if n not in g:
                g.add_node(n, label=n, entity_class=None)
        g.add_edge(s, o, predicate=t["predicate"], evidence=t.get("evidence"))
    return g


def serialize_kg(entities: List[Mapping[str, Any]], triples: List[Mapping[str, Any]]) -> str:
    """``Serialize(G_p)`` -- Algorithm 1, line 9 (JSON string)."""
    payload = {
        "entities": [{"name": e["name"], "class": e.get("class")} for e in entities],
        "triples": [
            {
                "subject": t["subject"],
                "predicate": t["predicate"],
                "object": t["object"],
                "evidence": t.get("evidence"),
            }
            for t in triples
        ],
    }
    return json.dumps(payload, ensure_ascii=False)


def serialize_graph(g: nx.MultiDiGraph) -> str:
    entities = [{"name": n, "class": d.get("entity_class")} for n, d in g.nodes(data=True)]
    triples = [
        {"subject": u, "predicate": d.get("predicate"), "object": v, "evidence": d.get("evidence")}
        for u, v, d in g.edges(data=True)
    ]
    return serialize_kg(entities, triples)


def deserialize_graph(kg: Optional[str | Dict[str, Any]]) -> nx.MultiDiGraph:
    """Read a stored ``kg`` field back into G_p (online, Algorithm 2 line 10)."""
    if kg is None or kg == "":
        return nx.MultiDiGraph()
    data = json.loads(kg) if isinstance(kg, str) else kg
    return build_passage_graph(data.get("entities", []), data.get("triples", []))


def graphs_equal(a: nx.MultiDiGraph, b: nx.MultiDiGraph) -> bool:
    if dict(a.nodes(data=True)) != dict(b.nodes(data=True)):
        return False
    ea = sorted((u, v, d.get("predicate") or "", d.get("evidence") or "") for u, v, d in a.edges(data=True))
    eb = sorted((u, v, d.get("predicate") or "", d.get("evidence") or "") for u, v, d in b.edges(data=True))
    return ea == eb

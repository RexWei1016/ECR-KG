import json

import networkx as nx

from ecrkg.graph.passage_graph import (
    build_passage_graph,
    deserialize_graph,
    graphs_equal,
    serialize_graph,
    serialize_kg,
)
from ecrkg.graph.query_graph import COOCCURRENCE_PREDICATE, build_query_graph

ENTS = [{"name": "Allopurinol", "class": "Drug or Treatment"}, {"name": "gout", "class": "Disease"},
        {"name": "kidney", "class": "Anatomical Structure"}]
TRIPLES = [
    {"subject": "Allopurinol", "predicate": "treats", "object": "gout", "evidence": "Allopurinol treats gout"},
    {"subject": "Allopurinol", "predicate": "is used for", "object": "gout", "evidence": "used for gout"},
]


def test_passage_graph_multidigraph_parallel_isolated():
    g = build_passage_graph(ENTS, TRIPLES)
    assert isinstance(g, nx.MultiDiGraph)
    assert g.number_of_edges("Allopurinol", "gout") == 2
    assert "kidney" in g and g.degree("kidney") == 0
    assert g.nodes["gout"]["entity_class"] == "Disease"
    preds = sorted(d["predicate"] for _, _, d in g.edges(data=True))
    assert preds == ["is used for", "treats"]
    assert all(d["evidence"] for _, _, d in g.edges(data=True))


def test_serialize_roundtrip_json_only():
    s = serialize_kg(ENTS, TRIPLES)
    data = json.loads(s)  # plain JSON, no pickle
    assert set(data) == {"entities", "triples"}
    g1 = build_passage_graph(ENTS, TRIPLES)
    g2 = deserialize_graph(s)
    assert graphs_equal(g1, g2)
    assert graphs_equal(g1, deserialize_graph(serialize_graph(g1)))
    assert deserialize_graph("").number_of_nodes() == 0
    assert "pickle" not in s


def _triples(table):
    return lambda text: table.get(text, [])


def test_query_graph_nodes_exactly_vq_and_predicate_filter():
    vq = ["gout", "Allopurinol", "uric acid"]
    texts = ["Which drug lowers uric acid in gout?", "Explain 'gout' in terms of application in biomedical domain."]
    tf = _triples({texts[0]: [
        {"subject": " Allopurinol ", "predicate": "treats", "object": "gout"},  # kept (stripped match)
        {"subject": "drug", "predicate": "lowers", "object": "uric acid"},      # subject not in V_q
        {"subject": "allopurinol", "predicate": "x", "object": "gout"},         # case differs: not exact
    ]})
    g = build_query_graph(texts, vq, tf)
    assert set(g.nodes) == set(vq)
    pred_edges = [(u, v, d["predicate"]) for u, v, d in g.edges(data=True) if d["predicate"] != COOCCURRENCE_PREDICATE]
    assert pred_edges == [("Allopurinol", "gout", "treats")]
    assert all(g.nodes[n]["entity_class"] is None for n in g)


def test_cooccurrence_direction_label_once_per_pair():
    vq = ["gout", "uric acid", "kidney"]
    texts = ["Uric acid deposits in GOUT", "gout and uric acid", "kidney only"]
    g = build_query_graph(texts, vq, None)
    co = [(u, v) for u, v, d in g.edges(data=True) if d["predicate"] == COOCCURRENCE_PREDICATE]
    assert co == [("uric acid", "gout")]  # first occurrence order in the first text; added once
    assert g.degree("kidney") == 0


def test_cooccurrence_added_even_with_predicate_edge():
    vq = ["a1", "b1"]
    tf = _triples({"a1 b1": [{"subject": "a1", "predicate": "binds", "object": "b1"}]})
    g = build_query_graph(["a1 b1"], vq, tf)
    assert g.number_of_edges("a1", "b1") == 2


def test_empty_vq_graph():
    g = build_query_graph(["anything"], [], None)
    assert g.number_of_nodes() == 0

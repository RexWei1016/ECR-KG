import inspect
import math

import networkx as nx
import numpy as np
import pytest

from ecrkg.graph.ged import ApproxGED, rank_by_distance, score_from_distance
from ecrkg.graph.passage_graph import build_passage_graph

from conftest import FakeEncoder


def g(nodes, edges=()):
    return build_passage_graph([{"name": n, "class": "Disease"} for n in nodes],
                               [{"subject": s, "predicate": p, "object": o} for s, p, o in edges])


def make_ged(table=None):
    enc = FakeEncoder(table or {})
    return ApproxGED(enc.embed_terms)


def test_identical_graphs_zero():
    ged = make_ged()
    a = g(["x", "y", "z"], [("x", "treats", "y"), ("y", "causes", "z"), ("x", "treats", "y")])
    assert ged.distance(a, a.copy()) == 0.0


@pytest.mark.parametrize("nodes,edges", [(["a"], []), (["a", "b"], [("a", "r", "b")]), (["a", "b", "c"], [("a", "r", "b"), ("b", "s", "c"), ("a", "t", "a")])])
def test_empty_graph_vs_k_nodes_e_edges(nodes, edges):
    ged = make_ged()
    other = g(nodes, edges)
    expected = len(nodes) + len(edges)
    assert ged.distance(nx.MultiDiGraph(), other) == expected
    assert ged.distance(other, nx.MultiDiGraph()) == expected
    assert ged.distance(nx.MultiDiGraph(), nx.MultiDiGraph()) == 0.0


def test_single_node_substitution_is_one_minus_cos():
    table = {"aspirin": [1.0, 0.0], "ibuprofen": [0.6, 0.8]}
    ged = make_ged(table)
    d = ged.distance(g(["aspirin"]), g(["ibuprofen"]))
    assert d == pytest.approx(1 - 0.6)
    assert ged.node_sub_cost("aspirin", "ibuprofen") == pytest.approx(0.4)


def test_substitution_not_clipped_for_negative_cosine():
    ged = make_ged({"a": [1.0, 0.0], "b": [-1.0, 0.0]})
    assert ged.node_sub_cost("a", "b") == pytest.approx(2.0)
    # deleting + inserting (cost 2) ties with substitution here; result must be 2
    assert ged.distance(g(["a"]), g(["b"])) == pytest.approx(2.0)


def test_predicate_only_difference_costs_one_minus_cos():
    table = {"treats": [1.0, 0.0], "cures": [0.8, 0.6]}
    ged = make_ged(table)
    d = ged.distance(g(["x", "y"], [("x", "treats", "y")]), g(["x", "y"], [("x", "cures", "y")]))
    assert d == pytest.approx(1 - 0.8)
    assert d > 0


def test_direction_reversal_costs():
    ged = make_ged({"x": [1.0, 0.0], "y": [0.0, 1.0]})
    d = ged.distance(g(["x", "y"], [("x", "r", "y")]), g(["x", "y"], [("y", "r", "x")]))
    assert d > 0
    assert d == pytest.approx(2.0)  # edge deleted + inserted, or two orthogonal swaps


def test_small_graph_hand_computed():
    # Gq: a->b (r), b->c (s).  Gp: a->b (r), d isolated, c missing.
    # Deleting c, its edge and inserting d would cost 3; substituting c->d
    # costs 1 (orthogonal vectors) plus deleting edge b->c (1) = 2.
    table = {"a": [1, 0, 0, 0], "b": [0, 1, 0, 0], "c": [0, 0, 1, 0], "d": [0, 0, 0, 1]}
    ged = make_ged(table)
    gq = g(["a", "b", "c"], [("a", "r", "b"), ("b", "s", "c")])
    gp = g(["a", "b", "d"], [("a", "r", "b")])
    assert ged.distance(gq, gp) == pytest.approx(2.0)


def test_parallel_edges_counted():
    ged = make_ged()
    gq = g(["x", "y"], [("x", "r", "y"), ("x", "r", "y")])
    gp = g(["x", "y"], [("x", "r", "y")])
    assert ged.distance(gq, gp) == pytest.approx(1.0)


def test_four_node_graph_identity_and_isolated():
    ged = make_ged()
    gq = g(["a", "b", "c", "e"], [("a", "r", "b"), ("c", "s", "a")])
    gp = g(["a", "b", "c"], [("a", "r", "b"), ("c", "s", "a")])
    assert ged.distance(gq, gp) == pytest.approx(1.0)  # isolated e deleted


def test_no_timeout_parameter():
    params = inspect.signature(ApproxGED.distance).parameters
    assert "timeout" not in params
    assert "timeout" not in inspect.signature(ApproxGED.__init__).parameters


def test_score_mapping():
    assert score_from_distance(0.0) == 1.0
    xs = [0, 0.5, 1, 2, 4, 8, 20]
    ss = [score_from_distance(x) for x in xs]
    assert all(a > b for a, b in zip(ss, ss[1:]))
    assert score_from_distance(1.0, 0.2) == pytest.approx(1 - (2 / (1 + math.exp(-0.2)) - 1))


def test_rank_by_distance_ascending_and_stable():
    ids = ["p1", "p2", "p3", "p4"]
    d = {"p1": 2.0, "p2": 1.0, "p3": 1.0, "p4": 0.5}
    assert rank_by_distance(ids, d, 3) == ["p4", "p2", "p3"]
    assert rank_by_distance(ids, d, 10) == ["p4", "p2", "p3", "p1"]


def test_assignment_matrix_has_node_costs_only_fig2():
    # Fig. 2: the assignment matrix holds 1 - sim and unit epsilon costs;
    # edge costs follow the node assignment. Here 'a' is closer to the
    # isolated 'e' than to 'c' (which carries the matching edge), so the
    # node-only assignment maps a -> e and the edges are then edited.
    table = {"a": [1.0, 0.0, 0.0], "e": [1.0, 0.0, 0.0], "c": [0.9, 0.0, 0.43588989],
             "b": [0.0, 1.0, 0.0], "d": [0.0, 1.0, 0.0], "r": [0.0, 0.0, 1.0]}
    ged = make_ged(table)
    gq = g(["a", "b"], [("a", "r", "b")])
    gp = g(["c", "d", "e"], [("c", "r", "d")])
    phi = ged.assignment(gq, gp)
    assert phi == {"a": "e", "b": "d"}
    # nodes: a->e 0, b->d 0, insert c 1; edges: delete a->b 1, insert c->d 1
    assert ged.distance(gq, gp) == pytest.approx(3.0)

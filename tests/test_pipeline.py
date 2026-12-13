import json

import numpy as np
import pytest

from ecrkg.data.benchmarks import MCQSample, format_with_options
from ecrkg.graph.ged import ApproxGED, score_from_distance
from ecrkg.graph.passage_graph import serialize_kg
from ecrkg.pipeline.methods import ECRKG, METHODS
from ecrkg.pipeline.pool import build_pool, rank_by_dense
from ecrkg.pipeline.rewrite import make_subqueries

from conftest import FakeEncoder, FakeLLM

SAMPLE = MCQSample("q1", "Which drug is used for gout with high uric acid?",
                   {"A": "Allopurinol", "B": "Aspirin", "C": "Insulin", "D": "Heparin"}, "A")


def test_template_and_n_plus_one():
    q = SAMPLE.question
    subs = make_subqueries(["gout", "uric acid"], q)
    assert subs[0] == "Explain 'gout' in terms of application in biomedical domain."
    assert len(subs) == 3 and subs[-1] == q
    assert make_subqueries([], q) == [q]


class ScriptedStore:
    """search(vec, k) -> first k hits of a per-query scripted ranking."""

    def __init__(self, encoder, script, kgs):
        self.encoder = encoder
        self.script = script  # query text -> [(pid, dist)]
        self.kgs = kgs
        self.calls = []

    def search(self, vec, k):
        for text, hits in self.script.items():
            if np.allclose(self.encoder.vec(text), vec):
                self.calls.append((text, k))
                return [(pid, d, f"text of {pid}", {"kg": self.kgs.get(pid, "")}) for pid, d in hits[:k]]
        raise AssertionError("unknown query vector")


def test_pool_depth_dedup_and_no_truncation():
    enc = FakeEncoder()
    script = {"q1": [("p1", 0.1), ("p2", 0.2), ("p3", 0.3)], "q2": [("p2", 0.05), ("p4", 0.4), ("p5", 0.5)]}
    store = ScriptedStore(enc, script, {})
    pool = build_pool([enc.vec("q1"), enc.vec("q2")], store.search, 3)
    assert store.calls == [("q1", 3), ("q2", 3)]
    assert [e.passage_id for e in pool] == ["p1", "p2", "p3", "p4", "p5"]
    assert len(pool) <= 2 * 3
    p2 = pool[1]
    assert p2.min_distance == 0.05 and p2.first_query == 0
    assert [e.passage_id for e in rank_by_dense(pool, 2)] == ["p2", "p1"]


def _kg(names, triples=()):
    return serialize_kg([{"name": n, "class": "Disease"} for n in names],
                        [{"subject": s, "predicate": p, "object": o, "evidence": "x"} for s, p, o in triples])


TERMS = ["gout", "uric acid", "aspirin", "kidney", "heparin", "insulin", "x", "y"]
# orthogonal one-hot vectors: every substitution between different names costs 1
TERM_TABLE = {t: np.eye(8)[i] for i, t in enumerate(TERMS)}


def make_pipeline(script, kgs, entities=("gout", "uric acid"), generator_reply="A"):
    enc = FakeEncoder(TERM_TABLE)
    store = ScriptedStore(enc, script, kgs)
    ext = lambda stem: {"entities": list(entities), "raw": "x"}
    triples = lambda text: []
    gen = FakeLLM(default=generator_reply)
    pipe = ECRKG(enc, store.search, ext, triples, ApproxGED(enc.embed_terms), gen)
    return pipe, store, gen


def _script_for(ents, hits_by_query):
    q = SAMPLE.question  # original query = stem (Paper §3.3)
    texts = make_subqueries(list(ents), q)
    return {t: hits_by_query[i] for i, t in enumerate(texts)}, texts


KGS = {
    "p1": _kg(["aspirin"]),
    "p2": _kg(["gout", "uric acid"]),
    "p3": _kg([]),
    "p4": _kg(["gout"]),
    "p5": _kg(["gout", "uric acid", "kidney"]),
    "p6": _kg(["heparin", "insulin"]),
}


def _hits():
    return [
        [("p1", 0.1), ("p2", 0.2), ("p6", 0.25), ("p3", 0.3)],   # template 'gout'
        [("p4", 0.15), ("p2", 0.22), ("p5", 0.35), ("p1", 0.4)],  # template 'uric acid'
        [("p6", 0.05), ("p3", 0.12), ("p1", 0.3), ("p5", 0.31), ("p2", 0.5), ("p4", 0.6)],  # original query
    ]


def test_ecr_kg_pool_and_ranking_by_ged_only():
    script, texts = _script_for(("gout", "uric acid"), _hits())
    pipe, store, _ = make_pipeline(script, KGS)
    sel = pipe.select("ecr_kg", SAMPLE, 2)
    assert [k for _, k in store.calls] == [2, 2, 2]
    assert [e.passage_id for e in sel.pool] == ["p1", "p2", "p4", "p6", "p3"]  # deduped, query order
    assert len(sel.pool) <= 3 * 2
    assert [e.passage_id for e in sel.topk] == ["p2", "p4"]  # identical graph first, then 1 deletion
    assert sel.d["p2"] < sel.d["p4"] <= min(sel.d["p1"], sel.d["p3"], sel.d["p6"])


def test_ecr_kg_topk_invariant_to_dense_distances():
    script, _ = _script_for(("gout", "uric acid"), _hits())
    pipe, _, _ = make_pipeline(script, KGS)
    top_a = [e.passage_id for e in pipe.select("ecr_kg", SAMPLE, 3).topk]
    shuffled = {t: [(pid, 0.9 - 0.1 * i) for i, (pid, _) in enumerate(h)] for t, h in script.items()}
    pipe2, _, _ = make_pipeline(shuffled, KGS)
    top_b = [e.passage_id for e in pipe2.select("ecr_kg", SAMPLE, 3).topk]
    assert top_a == top_b


def test_ged_ties_keep_pool_order():
    kgs = {"p1": _kg(["x"]), "p2": _kg(["y"]), "p3": _kg(["gout", "uric acid"])}
    q = SAMPLE.question  # original query = stem (Paper §3.3)
    script = {q: [("p1", 0.1), ("p2", 0.2), ("p3", 0.3)]}
    pipe, _, _ = make_pipeline(script, kgs, entities=())
    sel = pipe.select("ecr_kg", SAMPLE, 3)
    # V_q is empty -> d(p) = |V_p| + |E_p|: p1 = p2 = 1 (tie, pool order kept), p3 = 2
    assert [e.passage_id for e in sel.topk] == ["p1", "p2", "p3"]
    assert sel.d == {"p1": 1.0, "p2": 1.0, "p3": 2.0}


def test_ablation_queries_depths_and_orderings():
    ents = ("gout", "uric acid")
    q = SAMPLE.question  # original query = stem (Paper §3.3)
    script, texts = _script_for(ents, _hits())
    k = 2
    n = len(ents)

    pipe, store, _ = make_pipeline(script, KGS)
    sel = pipe.select("standard_rag", SAMPLE, k)
    assert sel.subqueries == [q] and store.calls == [(q, k)]
    assert [e.passage_id for e in sel.topk] == ["p6", "p3"] and sel.d is None

    pipe, store, _ = make_pipeline(script, KGS)
    sel = pipe.select("deeper_rag", SAMPLE, k)
    assert sel.subqueries == [q] and store.calls == [(q, (n + 1) * k)]
    assert sel.depth == (n + 1) * k
    assert [e.passage_id for e in sel.topk] == ["p6", "p3"] and sel.d is None

    pipe, store, _ = make_pipeline(script, KGS)
    sel = pipe.select("entity_retrieval", SAMPLE, k)
    assert sel.subqueries == texts and [c[1] for c in store.calls] == [k] * (n + 1)
    assert [e.passage_id for e in sel.topk] == ["p6", "p1"]  # min dense distance over sub-queries
    assert sel.d is None

    pipe, store, _ = make_pipeline(script, KGS)
    sel = pipe.select("ged_only", SAMPLE, k)
    assert sel.subqueries == [q] and store.calls == [(q, (n + 1) * k)]
    assert [e.passage_id for e in sel.topk] == ["p2", "p5"]
    assert sel.d is not None

    pipe, store, _ = make_pipeline(script, KGS)
    sel = pipe.select("ecr_kg", SAMPLE, k)
    assert sel.subqueries == texts and sel.depth == k

    with pytest.raises(ValueError):
        pipe.select("not_a_method", SAMPLE, k)
    assert set(METHODS) == {"standard_rag", "deeper_rag", "entity_retrieval", "ged_only", "ecr_kg"}


def test_answer_record_and_generator_input():
    script, _ = _script_for(("gout", "uric acid"), _hits())
    pipe, _, gen = make_pipeline(script, KGS, generator_reply=" a ")
    rec = pipe.answer("ecr_kg", SAMPLE, 2)
    assert rec["pred"] == "A" and rec["correct"] is True
    for key in ("qid", "method", "k", "entities", "subqueries", "pool_ids", "topk_ids", "d", "S",
                "raw_output", "pred", "gold", "correct"):
        assert key in rec
    assert rec["d"] == [1.0, 2.0]
    assert rec["S"] == [pytest.approx(score_from_distance(1.0)), pytest.approx(score_from_distance(2.0))]
    user = gen.messages[0][1]["content"]
    assert "1. text of p2\n2. text of p4" in user
    # retrieval uses the stem (Paper §3.3); the generator gets the stem with the options
    assert rec["subqueries"][-1] == SAMPLE.question
    assert format_with_options(SAMPLE) in user
    assert "(" + "'" not in user and "0." not in user.split("reference:")[1]


def test_entity_extraction_shared_across_methods_and_k():
    script, _ = _script_for(("gout", "uric acid"), _hits())
    pipe, _, _ = make_pipeline(script, KGS)
    calls = []
    orig = pipe.extract_entities
    pipe.extract_entities = lambda stem: calls.append(stem) or orig(stem)
    for m in ("ecr_kg", "ged_only", "entity_retrieval", "deeper_rag"):
        for k in (1, 2):
            pipe.select(m, SAMPLE, k)
    assert calls == [SAMPLE.question]  # stem only, once

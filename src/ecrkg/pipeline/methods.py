"""Online inference: ECR-KG and the paper's baseline / ablation settings.

Paper §3.3-3.4, §4.2, §4.4; Algorithm 2.

Methods (Paper Table 3 rows):

==================  =================  ==========  ===================
method              Q (retrieval)      depth       final ordering
==================  =================  ==========  ===================
standard_rag        [q]                k           dense distance
deeper_rag          [q]                (n+1) * k   dense distance
entity_retrieval    templates + [q]    k           min dense distance
ged_only            [q]                (n+1) * k   GED distance d(p)
ecr_kg              templates + [q]    k           GED distance d(p)
==================  =================  ==========  ===================

``q`` is the original query, i.e. the question stem (Paper §3.3: the
templated sub-queries "plus the original stem"); ``n`` is the number of
extracted entities of that question. The query graph uses the stem and the
template sub-queries. The generator receives the stem with the four options. Within one process, entity extraction and
the query graph are computed once per question and reused for all k. Across
methods (separate ``run-qa`` invocations) V_q is shared through the entity
cache file (same ``--output-dir`` or the same ``--entity-cache``); the query
graph is rebuilt in each process (triple extraction at temperature 0). All
methods call the generator identically.

``deeper_rag`` retrieves more deeply for the original query so that the
pool size is comparable to the full pipeline (Paper §4.4). The paper does
not specify how the deeper pool is reduced to the k passages given to the
generator; this implementation orders it by dense distance and keeps the
top k (implementation choice).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import networkx as nx
import numpy as np

from ..data.benchmarks import MCQSample, format_with_options
from ..generate import generate_answer
from ..graph.ged import ApproxGED, rank_by_distance, score_from_distance
from ..graph.passage_graph import deserialize_graph
from ..graph.query_graph import build_query_graph
from ..answer_parsing import parse_answer
from ..evaluate import is_correct
from .pool import PoolEntry, SearchFn, build_pool, rank_by_dense
from .rewrite import make_subqueries

METHODS = ("standard_rag", "deeper_rag", "entity_retrieval", "ged_only", "ecr_kg")
GED_METHODS = ("ged_only", "ecr_kg")
NEEDS_ENTITIES = ("deeper_rag", "entity_retrieval", "ged_only", "ecr_kg")


@dataclass
class QuestionState:
    """Per-question cache shared across methods and k values."""

    entities: Optional[List[str]] = None
    entity_raw: Optional[str] = None
    gq: Optional[nx.MultiDiGraph] = None
    qvecs: Dict[str, np.ndarray] = field(default_factory=dict)
    d: Dict[str, float] = field(default_factory=dict)


@dataclass
class Selection:
    subqueries: List[str]
    depth: int
    pool: List[PoolEntry]
    topk: List[PoolEntry]
    d: Optional[Dict[str, float]] = None


class ECRKG:
    """Online inference (Algorithm 2) with the baseline and ablation variants."""

    def __init__(
        self,
        encoder: Any,
        search: SearchFn,
        extract_entities: Callable[[str], Dict[str, Any]],
        query_triples: Optional[Callable[[str], List[Dict[str, str]]]],
        ged: ApproxGED,
        generator: Any,
        entity_cache: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        self.encoder = encoder
        self.search = search
        self.extract_entities = extract_entities
        self.query_triples = query_triples
        self.ged = ged
        self.generator = generator
        self.entity_cache = entity_cache if entity_cache is not None else {}
        self._states: Dict[str, QuestionState] = {}

    # -- shared per-question state ------------------------------------------
    def state(self, sample: MCQSample) -> QuestionState:
        return self._states.setdefault(sample.qid, QuestionState())

    def entities(self, sample: MCQSample) -> List[str]:
        """``V_q <- M_ext.ExtractEntities(q)`` on the stem -- Algorithm 2, line 1."""
        st = self.state(sample)
        if st.entities is None:
            cached = self.entity_cache.get(sample.qid)
            if cached is None:
                cached = self.extract_entities(sample.question)
                self.entity_cache[sample.qid] = cached
            st.entities = list(cached["entities"])
            st.entity_raw = cached.get("raw")
        return st.entities

    def query_graph(self, sample: MCQSample) -> nx.MultiDiGraph:
        """``G_q <- BuildQueryGraph(Q, V_q)`` -- Algorithm 2, line 3.

        Graph texts are the question stem and the template sub-queries.
        """
        st = self.state(sample)
        if st.gq is None:
            vq = self.entities(sample)
            templates = make_subqueries(vq, sample.question)[:-1]
            st.gq = build_query_graph([sample.question] + templates, vq, self.query_triples)
        return st.gq

    def _vectors(self, sample: MCQSample, texts: Sequence[str]) -> List[np.ndarray]:
        st = self.state(sample)
        missing = [t for t in dict.fromkeys(texts) if t not in st.qvecs]
        if missing:
            for t, v in zip(missing, self.encoder.embed_queries(missing)):
                st.qvecs[t] = np.asarray(v)
        return [st.qvecs[t] for t in texts]

    def _distances(self, sample: MCQSample, pool: Sequence[PoolEntry]) -> Dict[str, float]:
        """``d(p) <- ApproxGED(G_q, G_p)`` for every p in the pool -- Algorithm 2, lines 9-12."""
        st = self.state(sample)
        gq = self.query_graph(sample)
        for entry in pool:
            if entry.passage_id not in st.d:
                gp = deserialize_graph(entry.metadata.get("kg"))
                st.d[entry.passage_id] = self.ged.distance(gq, gp)
        return {e.passage_id: st.d[e.passage_id] for e in pool}

    # -- evidence selection -------------------------------------------------
    def select(self, method: str, sample: MCQSample, k: int) -> Selection:
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
        if method == "ecr_kg":
            return self._select_ecr_kg(sample, k)
        q_ret = sample.question  # original query = stem (Paper §3.3)
        if method == "standard_rag":
            # Paper §4.2: original query retrieved once, top-k by dense similarity.
            queries, depth = [q_ret], k
            pool = build_pool(self._vectors(sample, queries), self.search, depth)
            return Selection(queries, depth, pool, rank_by_dense(pool, k))
        n = len(self.entities(sample))
        if method == "deeper_rag":
            # Paper §4.4 (Table 3 row 2): deeper retrieval on the original query.
            # Reduction to the top k by dense distance: implementation choice
            # (see module docstring).
            queries, depth = [q_ret], (n + 1) * k
            pool = build_pool(self._vectors(sample, queries), self.search, depth)
            return Selection(queries, depth, pool, rank_by_dense(pool, k))
        if method == "entity_retrieval":
            # Paper §4.4 (Table 3 row 3): rewriting + expanded pool, no re-ranking.
            queries, depth = make_subqueries(self.entities(sample), q_ret), k
            pool = build_pool(self._vectors(sample, queries), self.search, depth)
            return Selection(queries, depth, pool, rank_by_dense(pool, k))
        # ged_only -- Paper §4.4 (Table 3 row 4): GED re-ranking on the deeper pool.
        queries, depth = [q_ret], (n + 1) * k
        pool = build_pool(self._vectors(sample, queries), self.search, depth)
        d = self._distances(sample, pool)
        ids = rank_by_distance([e.passage_id for e in pool], d, k)
        by_id = {e.passage_id: e for e in pool}
        return Selection(queries, depth, pool, [by_id[i] for i in ids], d)

    def _select_ecr_kg(self, sample: MCQSample, k: int) -> Selection:
        """Full ECR-KG evidence selection -- Algorithm 2, lines 1-13."""
        q_ret = sample.question                             # original query = stem (Paper §3.3)
        vq = self.entities(sample)                          # Alg.2 line 1
        queries = make_subqueries(vq, q_ret)                # Alg.2 line 2
        self.query_graph(sample)                            # Alg.2 line 3
        vecs = self._vectors(sample, queries)
        pool = build_pool(vecs, self.search, k)             # Alg.2 lines 4-8
        d = self._distances(sample, pool)                   # Alg.2 lines 9-10
        ids = rank_by_distance([e.passage_id for e in pool], d, k)  # Alg.2 line 13
        by_id = {e.passage_id: e for e in pool}
        return Selection(queries, k, pool, [by_id[i] for i in ids], d)

    # -- answering ------------------------------------------------------------
    def answer(self, method: str, sample: MCQSample, k: int) -> Dict[str, Any]:
        """Select evidence, generate and score one question (Algorithm 2, line 14-15)."""
        sel = self.select(method, sample, k)
        raw = generate_answer(self.generator, format_with_options(sample), [e.text for e in sel.topk])
        pred = parse_answer(raw)
        st = self.state(sample)
        rec: Dict[str, Any] = {
            "qid": sample.qid,
            "method": method,
            "k": k,
            "entities": st.entities if st.entities is not None else [],
            "subqueries": sel.subqueries,
            "depth": sel.depth,
            "pool_ids": [e.passage_id for e in sel.pool],
            "topk_ids": [e.passage_id for e in sel.topk],
            "d": None,
            "S": None,
            "raw_output": raw,
            "pred": pred,
            "gold": sample.answer,
            "correct": is_correct(pred, sample.answer),
        }
        if sel.d is not None:
            rec["d"] = [sel.d[e.passage_id] for e in sel.topk]
            # Alg.2 line 11: reporting scale only, not used for ranking.
            rec["S"] = [score_from_distance(x, self.ged.alpha) for x in rec["d"]]
        return rec

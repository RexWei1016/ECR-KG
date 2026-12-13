"""Passage-side three-stage triple extraction (Paper §3.2; Algorithm 1, lines 4-6).

Stage 1 -- ExtractEntities: biomedical entities of six classes only.
Stage 2 -- ProbeRelations: the predicate relation for each entity pair. All
           unordered pairs of distinct stage-1 entities are enumerated and
           listed in one prompt per passage (the paper does not say whether
           pairs are probed in one call or one call per pair; one call is a
           neutral choice). A returned triple must connect the two entities
           of a listed pair, in either direction.
Stage 3 -- ValidateEvidence: ``T <- ValidateEvidence(p, T)`` filters the
           stage-2 set T. The model is asked for an evidence span for each
           triple of T; only triples of T are kept (a stage-3 triple is matched
           to T by exact subject, predicate and object after stripping
           whitespace), and their predicate is the stage-2 predicate. Triples
           returned by stage 3 that are not in T are discarded and counted.

Discard rules (Paper §3.2; the paper does not specify how they are judged,
the checks below are neutral rule-based defaults):

(a) subject and object must both be stage-1 entity names (exact match after
    stripping surrounding whitespace) and must form one of the listed pairs;
(b) stage 3 must return an evidence string that is a substring of the passage
    after collapsing runs of whitespace to a single space in both.

An entity whose class is not one of the six classes is discarded. When the
stage-1 output cannot be parsed as JSON the passage becomes an empty graph.
When the stage-2 or stage-3 output cannot be parsed, the stage-1 entities are
kept as nodes and the edge set is empty (Algorithm 1 line 8,
``G_p <- (V_p, E_p)``). Every parse failure is counted in ``errors``; there is
no retry.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..llm.base import TextLLM
from ..prompts import ENTITY_CLASSES, STAGE1_ENTITIES, STAGE2_RELATIONS, STAGE3_EVIDENCE, fill
from .json_utils import extract_json

_CLASS_LOOKUP = {c.lower(): c for c in ENTITY_CLASSES}


def _collapse_ws(s: str) -> str:
    return " ".join(s.split())


def canonical_class(raw: object) -> Optional[str]:
    """Map a class label to one of the six classes (case-insensitive), else None."""
    if not isinstance(raw, str):
        return None
    return _CLASS_LOOKUP.get(raw.strip().lower())


def evidence_in_passage(evidence: object, passage: str) -> bool:
    """Rule (b): evidence is a whitespace-normalised substring of the passage."""
    if not isinstance(evidence, str):
        return False
    ev = _collapse_ws(evidence)
    return bool(ev) and ev in _collapse_ws(passage)


@dataclass
class ExtractionStats:
    passages: int = 0
    errors: int = 0
    entities_dropped_class: int = 0
    triples_dropped_endpoint: int = 0
    triples_dropped_evidence: int = 0
    triples_dropped_not_in_stage2: int = 0

    def as_dict(self) -> Dict[str, int]:
        return dict(self.__dict__)


@dataclass
class PassageKG:
    entities: List[Dict[str, str]] = field(default_factory=list)
    triples: List[Dict[str, Optional[str]]] = field(default_factory=list)

    def to_json_dict(self) -> Dict[str, list]:
        return {"entities": list(self.entities), "triples": list(self.triples)}


class PassageTripleExtractor:
    """``M_ext`` on the passage side (Algorithm 1, lines 4-6)."""

    def __init__(self, llm: TextLLM, options: Optional[Dict] = None):
        self.llm = llm
        self.options = dict(options if options is not None else {"temperature": 0})
        self.stats = ExtractionStats()

    def _ask(self, prompt: str):
        return extract_json(self.llm.complete(prompt, self.options or None))

    def extract_entities(self, passage: str) -> Optional[List[Dict[str, str]]]:
        """Stage 1 (Algorithm 1, line 4): entities of the six classes only.

        Returns ``None`` on a JSON parse failure.
        """
        data = self._ask(fill(STAGE1_ENTITIES, passage=passage))
        if not isinstance(data, dict) or not isinstance(data.get("entities"), list):
            return None
        out: List[Dict[str, str]] = []
        seen = set()
        for ent in data["entities"]:
            if not isinstance(ent, dict) or not isinstance(ent.get("name"), str):
                continue
            name = ent["name"].strip()
            cls = canonical_class(ent.get("class"))
            if not name:
                continue
            if cls is None:
                self.stats.entities_dropped_class += 1
                continue
            if name in seen:
                continue
            seen.add(name)
            out.append({"name": name, "class": cls})
        return out

    @staticmethod
    def entity_pairs(names: List[str]) -> List[Tuple[str, str]]:
        """All unordered pairs of distinct entity names, in stage-1 order."""
        return [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]

    def probe_relations(self, passage: str, entities: List[Dict[str, str]]) -> Optional[List[Dict[str, str]]]:
        """Stage 2 (Algorithm 1, line 5): probe predicates for entity pairs.

        Applies discard rule (a). Returns ``None`` on a JSON parse failure.
        """
        names = [e["name"] for e in entities]
        pairs = self.entity_pairs(names)
        if not pairs:
            return []
        data = self._ask(
            fill(STAGE2_RELATIONS, pair_list=json.dumps([list(x) for x in pairs], ensure_ascii=False), passage=passage)
        )
        if not isinstance(data, dict) or not isinstance(data.get("triples"), list):
            return None
        allowed = {frozenset(x) for x in pairs}
        out: List[Dict[str, str]] = []
        seen = set()
        for t in data["triples"]:
            if not isinstance(t, dict):
                continue
            s, p, o = t.get("subject"), t.get("predicate"), t.get("object")
            if not (isinstance(s, str) and isinstance(p, str) and isinstance(o, str)) or not p.strip():
                self.stats.triples_dropped_endpoint += 1
                continue
            s, p, o = s.strip(), p.strip(), o.strip()
            if s == o or frozenset((s, o)) not in allowed:
                self.stats.triples_dropped_endpoint += 1
                continue
            if (s, p, o) in seen:
                continue
            seen.add((s, p, o))
            out.append({"subject": s, "predicate": p, "object": o})
        return out

    def validate_evidence(self, passage: str, triples: List[Dict[str, str]]) -> Optional[List[Dict[str, Optional[str]]]]:
        """Stage 3 (Algorithm 1, line 6): ``T <- ValidateEvidence(p, T)``.

        Keeps only triples of the stage-2 set ``T`` that receive a grounded
        evidence span (discard rule (b)). Anything stage 3 returns that is not
        in ``T`` is discarded. Returns ``None`` on a parse failure.
        """
        data = self._ask(
            fill(STAGE3_EVIDENCE, triples_json=json.dumps({"triples": triples}, ensure_ascii=False), passage=passage)
        )
        if not isinstance(data, dict) or not isinstance(data.get("triples"), list):
            return None
        in_t = {(t["subject"], t["predicate"], t["object"]) for t in triples}
        evidence: Dict[Tuple[str, str, str], str] = {}
        for t in data["triples"]:
            if not isinstance(t, dict):
                continue
            s, p, o = t.get("subject"), t.get("predicate"), t.get("object")
            key = tuple(x.strip() if isinstance(x, str) else x for x in (s, p, o))
            if key not in in_t:
                self.stats.triples_dropped_not_in_stage2 += 1
                continue
            ev = t.get("evidence")
            if key not in evidence and evidence_in_passage(ev, passage):
                evidence[key] = ev.strip()
        kept = []
        for t in triples:
            key = (t["subject"], t["predicate"], t["object"])
            if key not in evidence:
                self.stats.triples_dropped_evidence += 1
                continue
            kept.append({"subject": key[0], "predicate": key[1], "object": key[2], "evidence": evidence[key]})
        return kept

    def extract(self, passage: str) -> PassageKG:
        """Algorithm 1, lines 4-7 for one passage; the result defines G_p."""
        self.stats.passages += 1
        entities = self.extract_entities(passage)                 # line 4
        if entities is None:
            self.stats.errors += 1
            return PassageKG()
        triples = self.probe_relations(passage, entities)         # line 5
        if triples is None:
            self.stats.errors += 1
            return PassageKG(entities=entities)
        if not triples:
            return PassageKG(entities=entities)
        validated = self.validate_evidence(passage, triples)      # line 6
        if validated is None:
            self.stats.errors += 1
            return PassageKG(entities=entities)
        return PassageKG(entities=entities, triples=validated)

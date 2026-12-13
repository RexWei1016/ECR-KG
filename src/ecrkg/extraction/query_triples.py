"""Explicit predicates for the query graph (Paper §3.3; Algorithm 2, line 3).

The paper does not specify how explicit predicates are pulled from the
sub-queries (implementation choice). This module applies a triple
extraction system prompt (``prompts.QUERY_TRIPLE_SYSTEM_PROMPT``, temperature
0, chat format) to one text and parses the JSON between the first ``{`` and
the last ``}``.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ..llm.base import ChatLLM
from ..prompts import QUERY_TRIPLE_SYSTEM_PROMPT
from .json_utils import extract_json


class QueryTripleExtractor:
    def __init__(self, llm: ChatLLM, options: Optional[Dict] = None):
        self.llm = llm
        self.options = dict(options if options is not None else {"temperature": 0})
        self.parse_failures = 0

    def messages(self, text: str) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": QUERY_TRIPLE_SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ]

    def __call__(self, text: str) -> List[Dict[str, str]]:
        """Triples ``{subject, predicate, object}`` stated in ``text`` (may be empty)."""
        raw = self.llm.chat(self.messages(text), self.options or None)
        data = extract_json(raw)
        if not isinstance(data, dict) or not isinstance(data.get("triples"), list):
            self.parse_failures += 1
            return []
        out = []
        for t in data["triples"]:
            if not isinstance(t, dict):
                continue
            s, p, o = t.get("subject"), t.get("predicate"), t.get("object")
            if isinstance(s, str) and isinstance(p, str) and isinstance(o, str):
                out.append({"subject": s, "predicate": p, "object": o})
        return out

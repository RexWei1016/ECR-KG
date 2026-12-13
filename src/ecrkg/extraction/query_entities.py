"""Query-side entity extraction (Paper §3.3; Algorithm 2, line 1)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from ..llm.base import TextLLM
from ..prompts import QUERY_ENTITY_PROMPT, fill

_BOLD = re.compile(r"\*\*(.*?)\*\*")


def build_entity_prompt(question_stem: str) -> str:
    """The entity-extraction prompt with the question stem inserted.

    The input is the question stem only, without options, as in the example
    of Paper §3.3 ("given the stem ..., the extractor identifies ...").
    """
    return fill(QUERY_ENTITY_PROMPT, question=question_stem)


def parse_entities(response: str) -> List[str]:
    """Parse ``**X**, **Y**`` output into an ordered set V_q.

    Algorithm 2, line 1 (V_q is a set): names are stripped, empty names
    dropped, exact duplicates removed keeping the first occurrence.
    """
    out: List[str] = []
    seen = set()
    for name in _BOLD.findall((response or "").strip()):
        name = name.strip()
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out


class QueryEntityExtractor:
    """``M_ext.ExtractEntities(q)`` on the query side (Algorithm 2, line 1).

    Decoding options default to the backend's defaults (not specified by the
    paper; implementation choice); a seed may be given via
    ``extractor.entity_options``.
    """

    def __init__(self, llm: TextLLM, options: Optional[Dict] = None):
        self.llm = llm
        self.options = dict(options or {})

    def extract(self, question_stem: str) -> Dict[str, object]:
        raw = self.llm.complete(build_entity_prompt(question_stem), self.options or None)
        return {"entities": parse_entities(raw), "raw": raw}

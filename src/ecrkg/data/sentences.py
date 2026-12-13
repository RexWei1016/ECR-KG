"""Rule-based sentence splitter (Paper §3.2; Algorithm 1 line 2).

The paper segments PubMed abstracts at sentence level but does not name a
splitting tool. This rule-based splitter is a neutral default without extra
dependencies (not specified by the paper).
"""

from __future__ import annotations

import re
from typing import List

# Abbreviations after which segmentation does not break. Matched
# case-insensitively against the last whitespace-delimited token of a
# candidate sentence (leading brackets/quotes ignored).
_NO_BREAK_ABBREVIATIONS = frozenset(
    {
        "e.g.", "i.e.", "al.", "vs.", "cf.", "ca.", "approx.", "etc.", "viz.", "resp.",
        "fig.", "figs.", "tab.", "eq.", "eqs.", "ref.", "refs.", "no.", "nos.", "vol.",
        "i.v.", "i.m.", "i.p.", "s.c.", "p.o.", "i.c.v.", "i.d.",
        "dr.", "prof.", "mr.", "mrs.", "ms.", "st.", "sp.", "spp.", "subsp.", "var.",
    }
)


def _ends_with_abbreviation(part: str) -> bool:
    token = part.rsplit(None, 1)[-1].lstrip("([{\"'")
    if not token.endswith("."):
        return False
    if token.lower() in _NO_BREAK_ABBREVIATIONS:
        return True
    # a single capital letter + period: genus abbreviations (E. coli) and initials
    return len(token) == 2 and token[0].isalpha() and token[0].isupper()


def split_sentences(text: str) -> List[str]:
    """Split after ``. ! ?`` + whitespace, except after a single capital letter
    (``E. coli``) or a common abbreviation (``e.g.``, ``et al.``, ``vs.``).

    Decimal points are never split (no whitespace follows them). Empty
    sentences are dropped. Algorithm 1, line 2 (SentenceSplit).
    """
    sentences: List[str] = []
    pending = ""
    for part in re.split(r"(?<=[\.!?])\s+", (text or "").strip()):
        if not part:
            continue
        pending = f"{pending} {part}" if pending else part
        if _ends_with_abbreviation(pending):
            continue
        sentences.append(pending.strip())
        pending = ""
    if pending.strip():
        sentences.append(pending.strip())
    return [s for s in sentences if s]

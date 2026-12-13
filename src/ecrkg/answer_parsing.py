"""Option-letter parsing (Paper §4.2: correct iff the letter matches the key).

The generator is instructed to output only the option letter (§4.2); the
paper does not specify how its output is parsed (implementation choice). The
output is stripped of surrounding whitespace and the four rules below are
tried in order; the first rule that yields exactly one letter decides. If no
rule does, the result is ``None``, which is scored as incorrect and counted as
unparsable.

1. ``whole``: the whole output is one letter A-D (either case), optionally
   inside parentheses or brackets and optionally followed by ``.`` or ``:``
   (``B``, ``b``, ``(B)``, ``[B]``, ``B.``, ``B:``).
2. ``leading``: the output starts with an upper-case letter A-D that is
   marked as an option label, i.e. either enclosed in parentheses or
   brackets (``(B) Aspirin``, ``[B] Aspirin``) or directly followed by
   ``.``, ``)``, ``]`` or ``:`` (``B. Aspirin``, ``B) Aspirin``,
   ``B: Aspirin``), and the label is followed by whitespace or the end of
   the output. A letter followed only by a space or by another character
   (``A patient ...``, ``A vs B``, ``A-B``, ``A)B``) is not a label. If the
   output also contains an answer phrase (rule 3) naming a different
   letter, the output is ambiguous and yields ``None``.
3. ``phrase``: an explicit answer phrase followed by an upper-case letter
   A-D. The phrases are ``answer is X``, ``answer is: X``, ``answer: X``,
   ``answer would be X``, ``answer will be X``, ``answer should be X`` (each
   optionally followed by ``option`` before the letter, as in ``answer is
   option X``) and ``option X``. The phrase words are matched
   case-insensitively and with any amount of whitespace; the letter must be
   upper case and may be inside parentheses or brackets. All phrases in the
   output must name the same letter, and a phrase whose letter starts a list
   of letters (``answer: B or C``) makes the output ambiguous (``None``).
4. ``unique``: exactly one distinct upper-case letter A-D occurs in the
   output as a standalone token (not adjacent to another letter). A
   sentence-initial ``A`` followed by a lower-case word (the English article,
   as in ``A patient with ...``) is not counted.

Before rule 2, an output that starts with a list of letters (``A or B``,
``B and C``, ``A vs B``, ``A/B``, ``A, B``, ``A & B``) is treated as ambiguous and yields
``None``. Rules 3 and 4 also yield nothing when they find more than one
distinct letter.

Only the ASCII letters A-D count. Lower-case letters count only under
rule 1 (``c.``); a lower-case letter after an answer phrase (``The answer is
c``, ``Option b``) and full-width letters (U+FF21 to U+FF24) yield ``None``.
"""

from __future__ import annotations

import re
from typing import Optional, Tuple

_LETTER = r"[\(\[]?\s*([A-D])\s*[\)\]]?"

_WHOLE = re.compile(r"^[\(\[]?\s*([A-Da-d])\s*[\)\]]?\s*[.:]?$")
_LEADING = re.compile(r"^(?:[\(\[]\s*([A-D])\s*[\)\]]|([A-D])[.):\]])(?=\s|$)")
# a letter that starts a list of letters ("A or B", "B and C", "A vs B", "A/B", "C, D", "A & B")
_LIST_AT = re.compile(r"[A-D][\)\]]?\s*(?:(?i:or|and|vs|versus)\b\.?|/|,|&)\s*[\(\[]?[A-D](?![A-Za-z])")
_LEADING_LIST = re.compile(r"[\(\[]?" + _LIST_AT.pattern)
_PHRASES = re.compile(
    r"(?i:\banswer\s*(?:is\s*:?|would\s+be|will\s+be|should\s+be|:)\s*(?:option\s*)?)" + _LETTER + r"(?![A-Za-z])"
    r"|(?i:\boption\s*)" + _LETTER + r"(?![A-Za-z])"
)
_STANDALONE = re.compile(r"(?<![A-Za-z])([A-D])(?![A-Za-z])")
# sentence-initial English article "A" ("A patient with ...")
_ARTICLE = re.compile(r"(?:^|(?<=[.!?;:]\s))A(?=\s+[a-z])")

_AMBIGUOUS = object()


def _single(letters) -> Optional[str]:
    distinct = {x for x in letters if x}
    return distinct.pop() if len(distinct) == 1 else None


def _phrase_letters(text: str):
    """Distinct letters named by answer phrases, or ``_AMBIGUOUS`` if a
    phrase letter starts a list of letters."""
    letters = set()
    for m in _PHRASES.finditer(text):
        group = 1 if m.group(1) else 2
        if _LIST_AT.match(text, m.start(group)):
            return _AMBIGUOUS
        letters.add(m.group(group))
    return letters


def parse_answer_with_rule(raw: str) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(letter, rule_name)``; ``(None, None)`` if unparsable."""
    text = (raw or "").strip()
    if not text:
        return None, None
    m = _WHOLE.match(text)
    if m:
        return m.group(1).upper(), "whole"
    if _LEADING_LIST.match(text):
        return None, None
    phrases = _phrase_letters(text)
    if phrases is _AMBIGUOUS:
        return None, None
    m = _LEADING.match(text)
    if m:
        letter = m.group(1) or m.group(2)
        if phrases - {letter}:
            return None, None
        return letter, "leading"
    letter = _single(phrases)
    if letter:
        return letter, "phrase"
    if phrases:
        return None, None
    articles = {m.start() for m in _ARTICLE.finditer(text)}
    letter = _single(m.group(1) for m in _STANDALONE.finditer(text) if m.start() not in articles)
    if letter:
        return letter, "unique"
    return None, None


def parse_answer(raw: str) -> Optional[str]:
    """Option letter A-D parsed from a generator output, or ``None``."""
    return parse_answer_with_rule(raw)[0]

"""Per-question records and Acc@k (Paper §4.2).

Acc@k is the end-to-end answer accuracy given the top-k passages. A
prediction is correct iff the parsed letter equals the gold letter; an
unparsable output (``pred is None``) counts as incorrect and is counted in
``unparsed``. The binomial standard error ``sqrt(acc (1 - acc) / N)`` is
reported alongside.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional


def is_correct(pred: Optional[str], gold: str) -> bool:
    return pred is not None and pred == gold


def accuracy(records: Iterable[Mapping[str, Any]]) -> Dict[str, float]:
    n = correct = unparsed = 0
    for r in records:
        n += 1
        correct += int(bool(r["correct"]))
        unparsed += int(r.get("pred") is None)
    acc = correct / n if n else 0.0
    se = math.sqrt(acc * (1.0 - acc) / n) if n else 0.0
    return {"n": n, "correct": correct, "acc": acc, "se": se, "unparsed": unparsed}


class RecordWriter:
    """Append-only JSONL writer for per-question records (outside the repo)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8")

    def write(self, record: Mapping[str, Any]) -> None:
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def read_records(path: str | Path):
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]

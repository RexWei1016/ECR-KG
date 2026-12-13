"""Benchmark loading and verification (Paper §4.1).

Both benchmarks come from the MIRAGE ``benchmark.json`` file: its ``medmcqa``
entry is the MedMCQA official dev (validation) split (4,183 questions) and its
``medqa`` entry is the MedQA-USMLE English 4-option test set (1,273
questions). The file is not redistributed with this repository; use
``scripts/download_benchmarks.py``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional

# Pinned to the commit whose benchmark.json has the SHA-256 below (the latest
# commit touching benchmark.json when this release was prepared), so that a
# later upstream change cannot break the download.
MIRAGE_COMMIT = "3490d7b5b5fcb96288860ec74d18c3e398a56703"
MIRAGE_URL = f"https://raw.githubusercontent.com/Teddy-XiongGZ/MIRAGE/{MIRAGE_COMMIT}/benchmark.json"
MIRAGE_SHA256 = "6f7f08c64cd2efe02a5d0c247229813c90db345d9dd6e3a451b5d24146d0f8fa"
EXPECTED_COUNTS: Dict[str, int] = {"medmcqa": 4183, "medqa": 1273}
LETTERS = ("A", "B", "C", "D")


class BenchmarkError(ValueError):
    """Raised when a benchmark file does not pass verification."""


@dataclass(frozen=True)
class MCQSample:
    qid: str
    question: str
    options: Dict[str, str]
    answer: str


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_benchmark(
    path: str | Path,
    expected_sha256: Optional[str] = MIRAGE_SHA256,
    expected_counts: Mapping[str, int] = EXPECTED_COUNTS,
) -> Dict[str, int]:
    """Verify checksum, question counts and option format; raise on any mismatch.

    Paper §4.1: MedMCQA validation (all 4,183) and MedQA English test (1,273),
    four options each.
    """
    if expected_sha256 is not None:
        digest = sha256_file(path)
        if digest != expected_sha256:
            raise BenchmarkError(f"SHA-256 mismatch: got {digest}, expected {expected_sha256}")
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    counts: Dict[str, int] = {}
    for name, n_expected in expected_counts.items():
        if name not in data:
            raise BenchmarkError(f"dataset {name!r} missing from {path}")
        items = data[name]
        if len(items) != n_expected:
            raise BenchmarkError(f"{name}: {len(items)} questions, expected {n_expected}")
        for key, item in items.items():
            options = item.get("options")
            if not isinstance(options, dict) or tuple(sorted(options)) != LETTERS:
                raise BenchmarkError(f"{name}/{key}: options must be exactly A-D")
            if item.get("answer") not in LETTERS:
                raise BenchmarkError(f"{name}/{key}: answer must be one of A-D")
            if not isinstance(item.get("question"), str):
                raise BenchmarkError(f"{name}/{key}: question must be a string")
        counts[name] = len(items)
    return counts


def load_mirage(path: str | Path, name: str) -> List[MCQSample]:
    """Load one dataset from a MIRAGE-format file, ordered by ``sorted(key)``.

    Question order (sorted keys) is not specified by the paper
    (implementation choice).
    """
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if name not in data:
        raise KeyError(f"{name!r} not in {path}")
    items = data[name]
    out = []
    for key in sorted(items.keys()):
        item = items[key]
        out.append(
            MCQSample(
                qid=str(key),
                question=item["question"],
                options={k: item["options"][k] for k in LETTERS},
                answer=item["answer"],
            )
        )
    return out


def format_with_options(sample: MCQSample) -> str:
    """Question stem plus the four options, as given to the generator.

    Format not specified by the paper (implementation choice):
    ``"{question}\\n(A) .. (B) .. (C) .. (D) .."``.
    """
    o = sample.options
    return f"{sample.question}\n(A) {o['A']} (B) {o['B']} (C) {o['C']} (D) {o['D']}"

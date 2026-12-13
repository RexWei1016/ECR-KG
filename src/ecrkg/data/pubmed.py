"""PubMed abstract readers and corpus construction (Paper §3.2; Algorithm 1 line 2).

Two input formats are supported:

* MedRAG PubMed JSONL (one abstract per line; fields ``id`` / ``PMID``,
  ``title``, ``content``);
* NLM PubMed baseline XML (``*.xml`` or ``*.xml.gz``).

Only the abstract body is used (titles are not part of the passages; not
specified by the paper, neutral default). Pass a PMID list to restrict the
input (the demo PubMed source list is ``data/demo_pubmed_pmids.txt``; see
``pubmed_sources.py`` for obtaining and checking those abstracts), or a
passage manifest to reuse an existing passage list as-is.
"""

from __future__ import annotations

import gzip
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Set

from .sentences import split_sentences


@dataclass(frozen=True)
class Abstract:
    pmid: str
    text: str


def open_text(path: str | Path):
    """Open a text input file, tolerating a byte-order mark.

    UTF-8 with or without BOM is read as UTF-8 (the BOM is dropped); a file
    starting with a UTF-16 BOM (e.g. written by Windows PowerShell 5.1 ``>``)
    is read as UTF-16.
    """
    with open(path, "rb") as fh:
        head = fh.read(2)
    enc = "utf-16" if head in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    return open(path, "r", encoding=enc)


def _norm_pmid(raw: object) -> str:
    s = str(raw).strip().lstrip("\ufeff").strip()
    s = re.sub(r"^(PMID|pmid)\s*[:_]?\s*", "", s)
    return s


def read_pmid_list(path: str | Path) -> Set[str]:
    with open_text(path) as fh:
        return {_norm_pmid(line) for line in fh if line.strip()}


def _expand(paths: Iterable[str | Path], patterns: tuple) -> List[Path]:
    out: List[Path] = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for pat in patterns:
                out.extend(sorted(p.glob(pat)))
        else:
            out.append(p)
    return out


def iter_medrag_jsonl(paths: Iterable[str | Path]) -> Iterator[Abstract]:
    """Yield abstracts from MedRAG-format PubMed JSONL files."""
    for path in _expand(paths, ("*.jsonl",)):
        with open_text(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                pmid = rec.get("PMID", rec.get("pmid", rec.get("id", "")))
                text = rec.get("content")
                if text is None:
                    raise ValueError(f"{path}: record without 'content' field")
                yield Abstract(pmid=_norm_pmid(pmid), text=str(text))


def _open_xml(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return open(path, "rb")


def iter_baseline_xml(paths: Iterable[str | Path]) -> Iterator[Abstract]:
    """Yield abstracts from NLM PubMed baseline XML files (``PubmedArticle``).

    Multiple ``AbstractText`` sections are joined with a single space; inline
    markup inside them is flattened to its text.
    """
    for path in _expand(paths, ("*.xml.gz", "*.xml")):
        with _open_xml(Path(path)) as fh:
            for _, elem in ET.iterparse(fh, events=("end",)):
                if elem.tag != "PubmedArticle":
                    continue
                pmid_el = elem.find("MedlineCitation/PMID")
                parts = [
                    " ".join("".join(t.itertext()).split())
                    for t in elem.findall("MedlineCitation/Article/Abstract/AbstractText")
                ]
                text = " ".join(p for p in parts if p)
                if pmid_el is not None and text:
                    yield Abstract(pmid=_norm_pmid(pmid_el.text or ""), text=text)
                elem.clear()


def abstracts_to_passages(
    abstracts: Iterable[Abstract], pmids: Optional[Set[str]] = None
) -> Iterator[Dict[str, object]]:
    """Sentence-level segmentation of abstracts into passages.

    Algorithm 1, line 2: ``P <- SentenceSplit(C)``. Passage IDs are
    ``"<pmid>-<n>"`` with ``n`` the 0-based sentence index; a PMID seen twice
    is kept only the first time.
    """
    seen: Set[str] = set()
    for ab in abstracts:
        if pmids is not None and ab.pmid not in pmids:
            continue
        if ab.pmid in seen:
            continue
        seen.add(ab.pmid)
        for n, sent in enumerate(split_sentences(ab.text)):
            yield {"passage_id": f"{ab.pmid}-{n}", "pmid": ab.pmid, "sent_idx": n, "text": sent}


def iter_passage_manifest(path: str | Path) -> Iterator[Dict[str, object]]:
    """Read an existing passage list (``passage_id`` and ``text`` required) as-is."""
    with open_text(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "passage_id" not in rec or "text" not in rec:
                raise ValueError("manifest records need 'passage_id' and 'text'")
            pid = str(rec["passage_id"])
            pmid = str(rec.get("pmid", pid.rsplit("-", 1)[0]))
            yield {
                "passage_id": pid,
                "pmid": pmid,
                "sent_idx": rec.get("sent_idx"),
                "text": str(rec["text"]),
            }

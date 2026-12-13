"""Rebuilding a list of PubMed abstracts in MedRAG JSONL format, with checks.

The paper's method (§3.2) uses sentence-level passages from PubMed
abstracts. This repository ships a demo source for building a corpus of that
kind (not the corpus used in the paper): the PMID list
``data/demo_pubmed_pmids.txt`` names the PubMed records of one MedRAG-format
PubMed chunk file (``pubmed24n0001``; see README, section 2), and
``data/demo_pubmed_source.json`` records the SHA-256 of that file and the
SHA-256 of each record's ``content`` field, in the order of the PMID list.
Three ways to obtain the abstracts are supported:

* (a) an existing local copy of that chunk file (not publicly
  distributed): verified by file SHA-256 and
  per-record content digests (:func:`compare_digests`);
* (b) NCBI E-utilities ``efetch`` for the listed PMIDs
  (:func:`efetch_pubmed_xml`), converted to MedRAG records;
* (c) NLM PubMed baseline XML files (``pubmedNNnXXXX.xml.gz``), filtered by
  the PMID list and converted to MedRAG records.

For (b) and (c) the conversion follows the public MedRAG conversion script
(``src/data/pubmed.py`` in https://github.com/Teddy-XiongGZ/MedRAG, NCBI
Public Domain Notice): ``content`` is the raw text of the ``AbstractText``
elements of ``<Article>``, joined by one space, with XML character references
left as they are and every ``>`` character removed; records without abstract
text are skipped; ``contents`` is ``title + ". " + content`` (or ``title + " "
+ content`` if the title already ends in ``. ? !``). MedRAG reads the
pretty-printed baseline files line by line; here the elements are located by
pattern matching on the raw XML text so that the same rule also applies to
the compact XML returned by ``efetch``. An ``AbstractText`` element that spans
several lines in a baseline file is taken whole here. Upstream records can
change after the chunk file was produced, so a rebuilt record may differ from
the recorded digest; :func:`compare_digests` reports how many records match.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence

from .pubmed import _expand, _norm_pmid, open_text

EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
USER_AGENT = "ecrkg-corpus-tools"
TOOL_NAME = "ecrkg"
# NCBI E-utilities: at most 3 requests per second (10 with an API key). This
# module stays at <= 3 per second in both cases.
MIN_INTERVAL_S = 0.34
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})

_ARTICLE_RE = re.compile(r"<PubmedArticle(?:\s[^>]*)?>(.*?)</PubmedArticle>", re.DOTALL)
_PMID_RE = re.compile(r"<PMID(?:\s[^>]*)?>\s*(\d+)\s*</PMID>")
_INNER_ARTICLE_RE = re.compile(r"<Article(?:\s[^>]*)?>(.*?)</Article>", re.DOTALL)
_TITLE_RE = re.compile(r"<ArticleTitle(?:\s[^>]*)?>(.*?)</ArticleTitle>", re.DOTALL)
_ABSTRACT_TEXT_RE = re.compile(r"<AbstractText(?:\s[^>]*)?>(.*?)</AbstractText>", re.DOTALL)


# ---------------------------------------------------------------------------
# Digests and the source manifest
# ---------------------------------------------------------------------------


def content_sha256(content: str) -> str:
    """SHA-256 (hex) of a record's ``content`` string encoded as UTF-8."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest_list_sha256(digests: Sequence[str]) -> str:
    """SHA-256 of the newline-joined digest list (a single check value)."""
    return hashlib.sha256("\n".join(digests).encode("ascii")).hexdigest()


def read_pmid_sequence(path: str | Path) -> List[str]:
    """PMIDs in file order (blank lines skipped)."""
    with open_text(path) as fh:
        return [_norm_pmid(line) for line in fh if line.strip()]


def load_source_manifest(path: str | Path) -> Dict[str, Any]:
    """Read ``demo_pubmed_source.json`` and its PMID list; return the manifest
    with an added ``expected`` mapping PMID -> content SHA-256."""
    path = Path(path)
    with open_text(path) as fh:
        manifest = json.load(fh)
    pmids = read_pmid_sequence(path.parent / manifest["pmid_list"])
    digests = manifest["content_sha256"]
    if len(pmids) != len(digests) or len(pmids) != manifest["n_abstracts"]:
        raise ValueError("PMID list and digest list lengths disagree with n_abstracts")
    if digest_list_sha256(digests) != manifest["content_sha256_list_sha256"]:
        raise ValueError("digest list does not match content_sha256_list_sha256")
    manifest["expected"] = dict(zip(pmids, digests))
    manifest["pmids"] = pmids
    return manifest


def compare_digests(records: Iterable[Dict[str, Any]], expected: Dict[str, str]) -> Dict[str, Any]:
    """Compare MedRAG records against expected content digests.

    Returns counts of matching and differing records, listed PMIDs that are
    absent from ``records``, and records whose PMID is not listed.
    """
    matched: List[str] = []
    differing: List[str] = []
    extra = 0
    seen = set()
    for rec in records:
        pmid = _norm_pmid(rec.get("id", rec.get("PMID", "")))
        if pmid not in expected:
            extra += 1
            continue
        if pmid in seen:
            continue
        seen.add(pmid)
        (matched if content_sha256(str(rec["content"])) == expected[pmid] else differing).append(pmid)
    missing = [p for p in expected if p not in seen]
    return {
        "listed": len(expected),
        "matched": len(matched),
        "differing": len(differing),
        "missing": len(missing),
        "not_listed": extra,
        "differing_pmids": differing,
        "missing_pmids": missing,
    }


def format_report(report: Dict[str, Any], max_ids: int = 20) -> str:
    lines = [
        f"listed PMIDs: {report['listed']}  content digest match: {report['matched']}  "
        f"differ: {report['differing']}  missing: {report['missing']}  not listed: {report['not_listed']}"
    ]
    for key in ("differing_pmids", "missing_pmids"):
        ids = report[key]
        if ids:
            more = f" ... (+{len(ids) - max_ids})" if len(ids) > max_ids else ""
            lines.append(f"{key}: {' '.join(ids[:max_ids])}{more}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# XML -> MedRAG records
# ---------------------------------------------------------------------------


def medrag_concat(title: str, content: str) -> str:
    title = title.strip()
    sep = " " if title.endswith((".", "?", "!")) else ". "
    return title + sep + content.strip()


def _medrag_record(chunk: str) -> Optional[Dict[str, str]]:
    pmid_m = _PMID_RE.search(chunk)
    art_m = _INNER_ARTICLE_RE.search(chunk)
    if pmid_m is None or art_m is None:
        return None
    article = art_m.group(1)
    title_m = _TITLE_RE.search(article)
    title = title_m.group(1) if title_m else ""
    content = ""
    for inner in _ABSTRACT_TEXT_RE.findall(article):
        piece = inner.replace(">", "")
        content = piece if len(content) == 0 else content + " " + piece
    if content.strip() == "":
        return None
    pmid = pmid_m.group(1)
    return {"id": f"PMID:{pmid}", "title": title, "content": content, "contents": medrag_concat(title, content)}


def medrag_records_from_xml(xml_text: str) -> Iterator[Dict[str, str]]:
    """MedRAG-format records from PubMed XML text (``PubmedArticle`` elements)."""
    for m in _ARTICLE_RE.finditer(xml_text):
        rec = _medrag_record(m.group(1))
        if rec is not None:
            yield rec


def _iter_article_chunks(fh) -> Iterator[str]:
    buf: List[str] = []
    inside = False
    for line in fh:
        if not inside:
            i = line.find("<PubmedArticle")
            if i < 0:
                continue
            inside, line = True, line[i:]
        buf.append(line)
        if "</PubmedArticle>" in line:
            yield "".join(buf)
            buf, inside = [], False


def iter_baseline_medrag(paths: Iterable[str | Path], pmids: Optional[set] = None) -> Iterator[Dict[str, str]]:
    """MedRAG-format records from NLM baseline XML(.gz) files, optionally
    restricted to a PMID set."""
    for path in _expand(paths, ("*.xml.gz", "*.xml")):
        path = Path(path)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for chunk in _iter_article_chunks(fh):
                for rec in medrag_records_from_xml(chunk):
                    if pmids is None or rec["id"][5:] in pmids:
                        yield rec


# ---------------------------------------------------------------------------
# NCBI E-utilities efetch
# ---------------------------------------------------------------------------


def efetch_pubmed_xml(
    pmids: Sequence[str],
    batch_size: int = 200,
    api_key: Optional[str] = None,
    email: Optional[str] = None,
    timeout: float = 60.0,
    max_retries: int = 3,
    post: Optional[Callable[..., Any]] = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> Iterator[str]:
    """Yield the raw PubMed XML returned by ``efetch`` for each batch of PMIDs.

    ``api_key`` and ``email`` default to the ``NCBI_API_KEY`` and
    ``NCBI_EMAIL`` environment variables; neither has a built-in value.
    Requests are spaced at least ``MIN_INTERVAL_S`` apart; HTTP 429 / 5xx and
    connection errors are retried up to ``max_retries`` times.
    """
    import requests

    post = post or requests.post
    api_key = api_key if api_key is not None else os.environ.get("NCBI_API_KEY") or None
    email = email if email is not None else os.environ.get("NCBI_EMAIL") or None
    headers = {"User-Agent": USER_AGENT}
    last = [None]

    def _wait():
        if last[0] is not None:
            gap = MIN_INTERVAL_S - (clock() - last[0])
            if gap > 0:
                sleep(gap)
        last[0] = clock()

    for start in range(0, len(pmids), batch_size):
        data = {"db": "pubmed", "id": ",".join(pmids[start : start + batch_size]), "retmode": "xml", "tool": TOOL_NAME}
        if api_key:
            data["api_key"] = api_key
        if email:
            data["email"] = email
        attempt = 0
        while True:
            _wait()
            try:
                r = post(EFETCH_URL, data=data, headers=headers, timeout=timeout)
                if r.status_code in RETRY_STATUS and attempt < max_retries:
                    raise _Retryable(f"HTTP {r.status_code}")
                r.raise_for_status()
                r.encoding = "utf-8"
                yield r.text
                break
            except (_Retryable, requests.ConnectionError, requests.Timeout):
                if attempt >= max_retries:
                    raise
                sleep(2.0 * (2**attempt))
                attempt += 1


class _Retryable(Exception):
    pass


def ordered_records(records: Iterable[Dict[str, str]], pmids: Sequence[str]) -> List[Dict[str, str]]:
    """Keep the first record per listed PMID, in PMID-list order."""
    by_pmid: Dict[str, Dict[str, str]] = {}
    for rec in records:
        by_pmid.setdefault(rec["id"][5:], rec)
    return [by_pmid[p] for p in pmids if p in by_pmid]


def write_jsonl(records: Iterable[Dict[str, Any]], out: str | Path) -> int:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    tmp = out.with_name(out.name + ".part")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    return n

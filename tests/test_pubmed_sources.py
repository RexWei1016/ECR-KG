"""Demo PubMed source list, digest checks and MedRAG-format rebuilding (offline)."""

import gzip
import json
from pathlib import Path

import pytest

from ecrkg import cli
from ecrkg.data import pubmed_sources as ps

REPO = Path(__file__).resolve().parents[1]

COMPACT_XML = (
    '<?xml version="1.0" ?><PubmedArticleSet>'
    '<PubmedArticle><MedlineCitation Status="MEDLINE"><PMID Version="1">11</PMID>'
    '<Article PubModel="Print"><ArticleTitle>First title</ArticleTitle>'
    '<Abstract><AbstractText Label="BACKGROUND">Alpha &amp; beta.</AbstractText>'
    '<AbstractText Label="RESULTS">Gamma <i>delta</i> x &lt; 2.</AbstractText></Abstract></Article>'
    '<OtherAbstract><AbstractText>Not part of the article.</AbstractText></OtherAbstract>'
    '<CommentsCorrectionsList><CommentsCorrections><PMID Version="1">999</PMID>'
    '</CommentsCorrections></CommentsCorrectionsList></MedlineCitation></PubmedArticle>'
    '<PubmedArticle><MedlineCitation><PMID Version="1">12</PMID>'
    '<Article><ArticleTitle>No abstract</ArticleTitle></Article></MedlineCitation></PubmedArticle>'
    '<PubmedArticle><MedlineCitation><PMID Version="1">13</PMID>'
    '<Article><ArticleTitle>Ends with a question?</ArticleTitle><Abstract>'
    '<AbstractText>Single part.</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle>'
    "</PubmedArticleSet>"
)

PRETTY_XML = """<?xml version="1.0" encoding="utf-8"?>
<PubmedArticleSet>
<PubmedArticle>
    <MedlineCitation Status="MEDLINE" Owner="NLM">
      <PMID Version="1">21</PMID>
      <Article PubModel="Print">
        <ArticleTitle>Pretty title.</ArticleTitle>
        <Abstract>
          <AbstractText>Pretty abstract one.</AbstractText>
        </Abstract>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
<PubmedArticle>
    <MedlineCitation Status="MEDLINE" Owner="NLM">
      <PMID Version="1">22</PMID>
      <Article PubModel="Print">
        <ArticleTitle>Other</ArticleTitle>
        <Abstract>
          <AbstractText>Pretty abstract two.</AbstractText>
        </Abstract>
      </Article>
    </MedlineCitation>
  </PubmedArticle>
</PubmedArticleSet>
"""


def test_medrag_records_from_compact_xml():
    recs = list(ps.medrag_records_from_xml(COMPACT_XML))
    assert [r["id"] for r in recs] == ["PMID:11", "PMID:13"]  # PMID 12 has no abstract
    first = recs[0]
    # parts joined by one space; character references kept; every '>' removed (MedRAG rule)
    assert first["content"] == "Alpha &amp; beta. Gamma <idelta</i x &lt; 2."
    assert first["title"] == "First title"
    assert first["contents"] == "First title. " + first["content"]
    assert recs[1]["contents"] == "Ends with a question? Single part."


def test_baseline_pretty_xml_gz_with_pmid_filter(tmp_path):
    p = tmp_path / "pubmed99n0001.xml.gz"
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        fh.write(PRETTY_XML)
    all_recs = list(ps.iter_baseline_medrag([p]))
    assert [r["id"] for r in all_recs] == ["PMID:21", "PMID:22"]
    assert all_recs[0]["contents"] == "Pretty title. Pretty abstract one."
    only = list(ps.iter_baseline_medrag([tmp_path], {"22"}))
    assert [r["content"] for r in only] == ["Pretty abstract two."]


def _manifest(tmp_path, records):
    pmids = [r["id"][5:] for r in records]
    digests = [ps.content_sha256(r["content"]) for r in records]
    (tmp_path / "pmids.txt").write_text("\n".join(pmids) + "\n", encoding="utf-8")
    src = tmp_path / "source.jsonl"
    src.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    m = {
        "source": {"file": "source.jsonl", "sha256": ps.file_sha256(src)},
        "pmid_list": "pmids.txt",
        "n_abstracts": len(pmids),
        "content_sha256_list_sha256": ps.digest_list_sha256(digests),
        "content_sha256": digests,
    }
    path = tmp_path / "source.json"
    path.write_text(json.dumps(m), encoding="utf-8")
    return path, src


RECS = [
    {"id": "PMID:5", "title": "t", "content": "One. Two."},
    {"id": "PMID:3", "title": "t", "content": "Three."},
    {"id": "PMID:8", "title": "t", "content": "Eight."},
]


def test_manifest_and_compare_digests(tmp_path):
    path, _ = _manifest(tmp_path, RECS)
    m = ps.load_source_manifest(path)
    assert m["pmids"] == ["5", "3", "8"]
    changed = [RECS[0], dict(RECS[1], content="Three!"), {"id": "PMID:77", "content": "x"}]
    rep = ps.compare_digests(changed, m["expected"])
    assert (rep["matched"], rep["differing"], rep["missing"], rep["not_listed"]) == (1, 1, 1, 1)
    assert rep["differing_pmids"] == ["3"] and rep["missing_pmids"] == ["8"]


def test_manifest_tampered_digest_list_is_rejected(tmp_path):
    path, _ = _manifest(tmp_path, RECS)
    m = json.loads(path.read_text(encoding="utf-8"))
    m["content_sha256"][0] = "0" * 64
    path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(ValueError):
        ps.load_source_manifest(path)
    # the CLI stops with a message instead of a traceback
    argv = ["build-corpus", "--pubmed-jsonl", str(tmp_path / "source.jsonl"), "--verify-source", str(path),
            "--out", str(tmp_path / "passages.jsonl")]
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert "invalid source manifest" in str(exc.value.code)


def test_build_corpus_verify_source(tmp_path, capsys):
    path, src = _manifest(tmp_path, RECS)
    out = tmp_path / "passages.jsonl"
    argv = ["build-corpus", "--pubmed-jsonl", str(src), "--pmid-list", str(tmp_path / "pmids.txt"),
            "--verify-source", str(path), "--strict", "--out", str(out)]
    assert cli.main(argv) == 0
    text = capsys.readouterr().out
    assert "matches the recorded source file" in text and "content digest match: 3" in text
    assert [json.loads(x)["passage_id"] for x in out.read_text(encoding="utf-8").splitlines()] == [
        "5-0", "5-1", "3-0", "8-0"]
    # a changed record fails under --strict
    src.write_text(src.read_text(encoding="utf-8").replace("Eight.", "Eight!"), encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.main(argv)
    assert "differs from the recorded source file" in capsys.readouterr().out


class _Resp:
    def __init__(self, status, text=""):
        self.status_code, self.text, self.encoding = status, text, None

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_efetch_batches_rate_limit_retry_and_params(monkeypatch):
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    monkeypatch.delenv("NCBI_EMAIL", raising=False)
    calls, sleeps, now = [], [], [0.0]
    replies = [_Resp(429), _Resp(200, "<x1/>"), _Resp(200, "<x2/>")]

    def post(url, data, headers, timeout):
        calls.append((url, dict(data), dict(headers), now[0]))
        return replies.pop(0)

    def sleep(s):
        sleeps.append(s)
        now[0] += s

    out = list(ps.efetch_pubmed_xml(["1", "2", "3"], batch_size=2, post=post, sleep=sleep, clock=lambda: now[0]))
    assert out == ["<x1/>", "<x2/>"]
    assert [c[1]["id"] for c in calls] == ["1,2", "1,2", "3"]
    assert all(c[0] == ps.EFETCH_URL for c in calls)
    assert all(c[2]["User-Agent"] == ps.USER_AGENT for c in calls)
    assert all("email" not in c[1] and "api_key" not in c[1] for c in calls)
    times = [c[3] for c in calls]
    assert all(b - a >= ps.MIN_INTERVAL_S - 1e-9 for a, b in zip(times, times[1:]))


def test_efetch_reads_optional_env(monkeypatch):
    monkeypatch.setenv("NCBI_API_KEY", "k")
    monkeypatch.setenv("NCBI_EMAIL", "someone@example.org")
    seen = []

    def post(url, data, headers, timeout):
        seen.append(data)
        return _Resp(200, "")

    list(ps.efetch_pubmed_xml(["1"], post=post, sleep=lambda s: None))
    assert seen[0]["api_key"] == "k" and seen[0]["email"] == "someone@example.org"


def test_fetch_pubmed_cli_with_fake_efetch(tmp_path, monkeypatch, capsys):
    recs = list(ps.medrag_records_from_xml(COMPACT_XML))
    path, _ = _manifest(tmp_path, recs)
    monkeypatch.setattr(ps, "efetch_pubmed_xml", lambda pmids, batch_size: iter([COMPACT_XML]))
    pm = tmp_path / "req.txt"
    pm.write_text("13\n11\n12\n", encoding="utf-8")
    out = tmp_path / "fetched.jsonl"
    assert cli.main(["fetch-pubmed", "--pmid-list", str(pm), "--out", str(out), "--verify-source", str(path)]) == 0
    got = [json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines()]
    assert got == ["PMID:13", "PMID:11"]  # list order; PMID 12 has no abstract
    text = capsys.readouterr().out
    assert "content digest match: 2" in text


def test_convert_baseline_cli(tmp_path):
    p = tmp_path / "pubmed99n0001.xml"
    p.write_text(PRETTY_XML, encoding="utf-8")
    pm = tmp_path / "pm.txt"
    pm.write_text("22\n", encoding="utf-8")
    out = tmp_path / "conv.jsonl"
    assert cli.main(["convert-baseline", "--baseline-xml", str(p), "--pmid-list", str(pm), "--out", str(out)]) == 0
    assert [json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines()] == ["PMID:22"]


def test_shipped_demo_pubmed_files_are_consistent():
    pmids_file = REPO / "data" / "demo_pubmed_pmids.txt"
    source = REPO / "data" / "demo_pubmed_source.json"
    m = ps.load_source_manifest(source)
    assert m["n_abstracts"] == len(m["pmids"]) == len(set(m["pmids"]))
    assert all(p.isdigit() for p in m["pmids"])
    assert pmids_file.stat().st_size + source.stat().st_size < 2_000_000
    # identifiers and digests only: no record text
    raw = json.loads(source.read_text(encoding="utf-8"))
    assert set(raw) == {"description", "source", "pmid_list", "n_abstracts", "content_digest",
                        "content_sha256_list_sha256", "content_sha256"}
    assert all(len(d) == 64 for d in raw["content_sha256"])

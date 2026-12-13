import gzip
import json

import numpy as np
import pytest

from ecrkg.config import DEFAULT_CONFIG_PATH, load_config
from ecrkg.data.benchmarks import (
    BenchmarkError,
    format_with_options,
    load_mirage,
    sha256_file,
    verify_benchmark,
)
from ecrkg.data.pubmed import abstracts_to_passages, iter_baseline_xml, iter_medrag_jsonl, read_pmid_list
from ecrkg.data.sentences import split_sentences
from ecrkg.encoders.dragon import DragonEncoder, masked_mean
from ecrkg.provenance import REDACTED, redact, redact_text

from conftest import FakeEncoder


def _bench(tmp_path, n_mcq=3, n_qa=2, bad=None):
    data = {"medmcqa": {}, "medqa": {}}
    for name, n in (("medmcqa", n_mcq), ("medqa", n_qa)):
        for i in range(n):
            data[name][f"{name}-{i:03d}"] = {
                "question": f"Q{i}?",
                "options": {"A": "a", "B": "b", "C": "c", "D": "d"},
                "answer": "B",
            }
    if bad == "options":
        data["medqa"]["medqa-000"]["options"]["E"] = "e"
    if bad == "answer":
        data["medqa"]["medqa-000"]["answer"] = "E"
    p = tmp_path / "benchmark.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_verify_benchmark_pass_and_fail(tmp_path):
    p = _bench(tmp_path)
    counts = {"medmcqa": 3, "medqa": 2}
    assert verify_benchmark(p, sha256_file(p), counts) == counts
    with pytest.raises(BenchmarkError):
        verify_benchmark(p)  # official checksum
    with pytest.raises(BenchmarkError):
        verify_benchmark(p, None, {"medmcqa": 4183, "medqa": 1273})
    for bad in ("options", "answer"):
        q = _bench(tmp_path, bad=bad)
        with pytest.raises(BenchmarkError):
            verify_benchmark(q, None, counts)


def test_load_mirage_sorted_and_format(tmp_path):
    p = _bench(tmp_path)
    s = load_mirage(p, "medmcqa")
    assert [x.qid for x in s] == ["medmcqa-000", "medmcqa-001", "medmcqa-002"]
    assert format_with_options(s[0]) == "Q0?\n(A) a (B) b (C) c (D) d"


def test_sentence_splitter_abbreviations():
    text = "E. coli was isolated, e.g. from urine. Smith et al. reported 2.5 mg dosing! Was it safe? Yes."
    assert split_sentences(text) == [
        "E. coli was isolated, e.g. from urine.",
        "Smith et al. reported 2.5 mg dosing!",
        "Was it safe?",
        "Yes.",
    ]
    assert split_sentences("   ") == []


def test_medrag_jsonl_pmid_filter_and_ids(tmp_path):
    f = tmp_path / "pubmed.jsonl"
    rows = [
        {"id": "PMID:111", "title": "T1", "content": "First sentence. Second sentence."},
        {"id": "PMID:222", "title": "T2", "content": "Other abstract."},
        {"id": "PMID:111", "title": "T1", "content": "Duplicate PMID ignored."},
    ]
    f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    pl = tmp_path / "pmids.txt"
    pl.write_text("111\n", encoding="utf-8")
    passages = list(abstracts_to_passages(iter_medrag_jsonl([f]), read_pmid_list(pl)))
    assert [p["passage_id"] for p in passages] == ["111-0", "111-1"]
    assert passages[1] == {"passage_id": "111-1", "pmid": "111", "sent_idx": 1, "text": "Second sentence."}
    assert all("T1" not in p["text"] for p in passages)  # titles excluded


def test_baseline_xml(tmp_path):
    xml = """<?xml version="1.0"?><PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>333</PMID>
    <Article><ArticleTitle>Title</ArticleTitle><Abstract><AbstractText Label="BACKGROUND">Gout is <i>common</i>.</AbstractText>
    <AbstractText>Allopurinol helps.</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""
    p = tmp_path / "x.xml.gz"
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        fh.write(xml)
    abstracts = list(iter_baseline_xml([p]))
    assert abstracts[0].pmid == "333"
    assert [x["text"] for x in abstracts_to_passages(abstracts)] == ["Gout is common.", "Allopurinol helps."]


def test_default_config_matches_paper(monkeypatch):
    env = {"ECRKG_GEN_BASE_URL": "http://h/v1", "ECRKG_GEN_API_KEY": "k", "ECRKG_GEN_MODEL": "m"}
    cfg = load_config([DEFAULT_CONFIG_PATH], env=env)
    assert cfg.ged.alpha == 0.2 and cfg.ged.node_indel == 1.0
    assert cfg.eval.k == [1, 5, 10]
    assert cfg.generator.temperature == 0.0 and cfg.generator.model == "m"
    assert cfg.encoder.query_model.endswith("dragon-plus-query-encoder")
    assert cfg.encoder.passage_model.endswith("dragon-plus-context-encoder")
    assert cfg.extractor.ollama_model == "llama3.1:8b-instruct-q4_K_M"
    assert cfg.extractor.entity_options == {} and cfg.extractor.triple_options == {"temperature": 0}
    assert cfg.index.space == "l2"


def test_config_overrides_and_type_checks(tmp_path):
    over = tmp_path / "o.yaml"
    over.write_text("ged:\n  alpha: 0.5\n", encoding="utf-8")
    cfg = load_config([DEFAULT_CONFIG_PATH, over], ["eval.k=[1,5]", "extractor.entity_options={seed: 7}"], env={})
    assert cfg.ged.alpha == 0.5 and cfg.eval.k == [1, 5] and cfg.extractor.entity_options == {"seed": 7}
    assert cfg.generator.base_url == ""  # unset env -> empty
    with pytest.raises(ValueError):
        load_config([DEFAULT_CONFIG_PATH], ["ged.unknown=1"], env={})
    with pytest.raises(TypeError):
        load_config([DEFAULT_CONFIG_PATH], ["ged.alpha=abc"], env={})
    with pytest.raises(ValueError):
        load_config([DEFAULT_CONFIG_PATH], ["encoder.pooling=cls"], env={})


def test_masked_mean_equals_unpadded_mean():
    rng = np.random.default_rng(0)
    h = rng.normal(size=(2, 5, 3))
    mask = np.array([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
    out = masked_mean(h, mask)
    assert np.allclose(out[0], h[0, :3].mean(0))
    assert np.allclose(out[1], h[1].mean(0))


def test_masked_mean_torch_if_available():
    torch = pytest.importorskip("torch")
    h = torch.randn(2, 4, 3)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])
    out = masked_mean(h, mask)
    assert torch.allclose(out[0], h[0, :2].mean(0))


def test_encoder_routes_and_term_cache():
    fake = FakeEncoder()
    enc = DragonEncoder("Q-MODEL", "P-MODEL", encode_fn=fake.encode_fn)
    enc.embed_queries(["q"])
    enc.embed_passages(["p"])
    assert fake.calls == [("Q-MODEL", ["q"]), ("P-MODEL", ["p"])]
    a = enc.embed_terms(["gout", "gout", "uric acid"])
    b = enc.embed_terms(["gout"])
    assert fake.calls[2] == ("Q-MODEL", ["gout", "uric acid"]) and len(fake.calls) == 3
    assert np.allclose(a[0], b[0])
    with pytest.raises(ValueError):
        DragonEncoder(pooling="cls")


def test_provenance_redaction():
    assert redact_text("call --api-key=abc123 now") == f"call --api-key={REDACTED} now"
    assert REDACTED in redact_text("Authorization: Bearer tok_ABC")
    assert "sk-abcdef123" not in redact_text("key sk-abcdef123")
    assert "hf_abcdEFGH1234" not in redact_text("token hf_abcdEFGH1234")
    out = redact({"generator": {"api_key": "secret-value", "model": "m"}, "argv": ["--token", "x"]})
    assert out["generator"]["api_key"] == REDACTED and out["generator"]["model"] == "m"

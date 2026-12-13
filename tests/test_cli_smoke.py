"""End-to-end CLI smoke test on a tiny synthetic corpus with injected fakes.

No LLM API is called and no model is downloaded: the CLI component factories
are replaced by an in-memory fake encoder, fake extractor LLM and fake
generator. ChromaDB is real (temporary directory); skipped if not installed.
"""

import json
import re

import pytest

from ecrkg import cli
from ecrkg.evaluate import read_records
from ecrkg.provenance import redact_argv, REDACTED

from conftest import FakeEncoder, FakeLLM, chromadb_available

VOCAB = ["gout", "allopurinol", "uric acid", "kidney", "insulin", "diabetes"]


def _passage_of(prompt):
    return prompt.split("Passage:\n", 1)[1]


def _stage1(prompt):
    p = _passage_of(prompt).lower()
    return json.dumps({"entities": [{"name": v, "class": "Disease"} for v in VOCAB if v in p]})


def _stage2(prompt):
    pairs = json.loads(prompt.split("Entity pairs: ", 1)[1].split("\nPassage:", 1)[0])
    return json.dumps({"triples": [{"subject": a, "predicate": "is associated with", "object": b}
                                   for a, b in pairs]})


def _stage3(prompt):
    triples = json.loads(prompt.split("Triples: ", 1)[1].split("\nPassage:", 1)[0])["triples"]
    passage = _passage_of(prompt)
    return json.dumps({"triples": [dict(t, evidence=passage) for t in triples]})


def _query_entities(prompt):
    q = prompt.split("Below is the text:\n", 1)[1].lower()
    return ", ".join(f"**{v}**" for v in VOCAB if v in q)


def make_fake_llm():
    return FakeLLM(
        [
            ("copy the exact span", _stage3),
            ("Extract the biomedical entities", _stage1),
            ("Below is the text", _query_entities),
            ("Entity pairs: [", _stage2),
            ("Extract all proper nouns", '{"triples": []}'),
        ]
    )


@pytest.mark.skipif(not chromadb_available(), reason="chromadb not installed")
def test_cli_end_to_end(tmp_path, monkeypatch, capsys):
    enc = FakeEncoder()
    llm = make_fake_llm()
    gen = FakeLLM(default="A")
    monkeypatch.setattr(cli, "make_encoder", lambda cfg: _Enc(enc))
    monkeypatch.setattr(cli, "make_extractor_llm", lambda cfg: llm)
    monkeypatch.setattr(cli, "make_generator", lambda cfg: gen)

    src = tmp_path / "pubmed.jsonl"
    rows = [
        {"id": "PMID:1", "title": "t", "content": "Allopurinol lowers uric acid in gout. The kidney excretes uric acid."},
        {"id": "PMID:2", "title": "t", "content": "Insulin treats diabetes. Diabetes affects the kidney."},
        {"id": "PMID:3", "title": "t", "content": "Gout flares are painful. No entities here at all."},
    ]
    src.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    bench = tmp_path / "benchmark.json"
    bench.write_text(json.dumps({"medmcqa": {
        "m1": {"question": "Which drug lowers uric acid in gout?", "options": {"A": "Allopurinol", "B": "Insulin", "C": "x", "D": "y"}, "answer": "A"},
        "m2": {"question": "Which hormone treats diabetes?", "options": {"A": "Glucagon", "B": "Insulin", "C": "x", "D": "y"}, "answer": "B"},
    }, "medqa": {}}), encoding="utf-8")

    data = tmp_path / "data"
    idx = tmp_path / "idx"
    out = tmp_path / "out"
    assert cli.main(["build-corpus", "--medrag-jsonl", str(src), "--out", str(data / "passages.jsonl")]) == 0
    passages = [json.loads(l) for l in open(data / "passages.jsonl", encoding="utf-8")]
    assert [p["passage_id"] for p in passages] == ["1-0", "1-1", "2-0", "2-1", "3-0", "3-1"]

    args = ["extract-graphs", "--passages", str(data / "passages.jsonl"), "--out", str(data / "graphs.jsonl")]
    assert cli.main(args) == 0
    n_prompts = len(llm.prompts)
    assert cli.main(args) == 0  # resumable: nothing re-extracted
    assert len(llm.prompts) == n_prompts
    graphs = {r["passage_id"]: json.loads(r["kg"]) for r in map(json.loads, open(data / "graphs.jsonl", encoding="utf-8"))}
    assert len(graphs) == 6 and graphs["3-1"] == {"entities": [], "triples": []}
    assert graphs["1-0"]["triples"][0]["evidence"]

    assert cli.main(["build-index", "--passages", str(data / "passages.jsonl"), "--graphs", str(data / "graphs.jsonl"),
                     "--index-path", str(idx)]) == 0

    for method in ("standard_rag", "deeper_rag", "entity_retrieval", "ged_only", "ecr_kg"):
        rc = cli.main(["run-qa", "--method", method, "--dataset", "medmcqa", "--benchmark", str(bench),
                       "--k", "1", "2", "--output-dir", str(out), "--index-path", str(idx)])
        assert rc == 0
        for k in (1, 2):
            recs = read_records(out / f"records_{method}_medmcqa_k{k}.jsonl")
            assert len(recs) == 2 and all(len(r["topk_ids"]) == k for r in recs)
            if method in ("ged_only", "ecr_kg"):
                assert all(r["d"] is not None and r["S"] is not None for r in recs)
    printed = capsys.readouterr().out
    assert re.search(r"ecr_kg medmcqa Acc@1 = \d\.\d{4}", printed)
    info = json.loads((out / "run_info_ecr_kg_medmcqa.json").read_text(encoding="utf-8"))
    assert info["settings"]["method"] == "ecr_kg"
    # generator received only passage texts
    assert all("('" not in m[1]["content"] for m in gen.messages)


def test_build_index_requires_graph_for_every_passage(tmp_path, monkeypatch):
    p = tmp_path / "p.jsonl"
    p.write_text(json.dumps({"passage_id": "1-0", "pmid": "1", "sent_idx": 0, "text": "t"}) + "\n", encoding="utf-8")
    g = tmp_path / "g.jsonl"
    g.write_text("", encoding="utf-8")
    monkeypatch.setattr(cli, "make_store", lambda cfg, path=None: None)
    monkeypatch.setattr(cli, "make_encoder", lambda cfg: None)
    with pytest.raises(SystemExit):
        cli.main(["build-index", "--passages", str(p), "--graphs", str(g)])


def test_argv_redaction():
    assert redact_argv(["run", "--api-key", "abc", "--token=xyz"]) == ["run", "--api-key", REDACTED, f"--token={REDACTED}"]


class _Enc:
    """Adapter giving the fake the DragonEncoder interface."""

    def __init__(self, fake):
        self.fake = fake

    def embed_queries(self, texts):
        return self.fake.encode_fn("query", texts)

    def embed_passages(self, texts):
        return self.fake.encode_fn("passage", texts)

    def embed_terms(self, texts):
        return self.fake.encode_fn("query", texts)

"""Input handling, resumability and retries (engineering; no method change).

Offline: fakes only; no LLM API is called and no model is downloaded.
"""

import json

import pytest
import requests

from ecrkg import cli
from ecrkg.config import DEFAULT_CONFIG_PATH, load_config
from ecrkg.data.benchmarks import MIRAGE_SHA256, MIRAGE_URL
from ecrkg.data.pubmed import iter_medrag_jsonl, read_pmid_list
from ecrkg.evaluate import read_records
from ecrkg.llm.http import post_json
from ecrkg.llm.openai_compat import OpenAICompatChat

from conftest import FakeEncoder, FakeLLM, chromadb_available
from test_cli_smoke import _Enc, make_fake_llm


# -- input encodings ----------------------------------------------------------

def test_pmid_list_with_utf8_bom_and_utf16(tmp_path):
    f = tmp_path / "bom.txt"
    f.write_bytes(b"\xef\xbb\xbf111\n222\n")
    assert read_pmid_list(f) == {"111", "222"}
    g = tmp_path / "u16.txt"
    g.write_bytes("111\r\n222\r\n".encode("utf-16"))
    assert read_pmid_list(g) == {"111", "222"}


def test_medrag_jsonl_with_bom(tmp_path):
    f = tmp_path / "a.jsonl"
    f.write_bytes(b"\xef\xbb\xbf" + json.dumps({"id": "PMID:7", "title": "t", "content": "One. Two."}).encode())
    assert [a.pmid for a in iter_medrag_jsonl([f])] == ["7"]


# -- build-corpus ---------------------------------------------------------------

def _medrag(tmp_path):
    src = tmp_path / "pubmed.jsonl"
    src.write_text("\n".join(json.dumps({"id": f"PMID:{i}", "title": "t", "content": "First. Second."}) for i in (1, 2)),
                   encoding="utf-8")
    return src


def test_build_corpus_reports_missing_pmids(tmp_path, capsys):
    pm = tmp_path / "pmids.txt"
    pm.write_text("1\n99\n", encoding="utf-8")
    out = tmp_path / "p.jsonl"
    assert cli.main(["build-corpus", "--medrag-jsonl", str(_medrag(tmp_path)), "--pmid-list", str(pm), "--out", str(out)]) == 0
    assert "2 PMIDs, 1 not found" in capsys.readouterr().out
    none = tmp_path / "none.txt"
    none.write_text("98\n99\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.main(["build-corpus", "--medrag-jsonl", str(_medrag(tmp_path)), "--pmid-list", str(none), "--out", str(tmp_path / "q.jsonl")])
    assert not (tmp_path / "q.jsonl").exists()


def test_build_corpus_rejects_duplicate_manifest_ids(tmp_path):
    man = tmp_path / "m.jsonl"
    man.write_text("\n".join(json.dumps({"passage_id": pid, "text": "x"}) for pid in ("1-0", "1-1", "1-0")), encoding="utf-8")
    with pytest.raises(SystemExit, match="duplicate passage_id"):
        cli.main(["build-corpus", "--passage-manifest", str(man), "--out", str(tmp_path / "p.jsonl")])
    assert not (tmp_path / "p.jsonl").exists()
    with pytest.raises(SystemExit):
        cli.main(["build-corpus", "--passage-manifest", str(man), "--pmid-list", str(man), "--out", str(tmp_path / "p.jsonl")])


def test_build_index_rejects_duplicate_ids(tmp_path, monkeypatch):
    p = tmp_path / "p.jsonl"
    p.write_text("\n".join(json.dumps({"passage_id": "1-0", "pmid": "1", "text": "t"}) for _ in range(2)), encoding="utf-8")
    g = tmp_path / "g.jsonl"
    g.write_text(json.dumps({"passage_id": "1-0", "kg": "{}"}), encoding="utf-8")
    monkeypatch.setattr(cli, "make_store", lambda cfg, path=None: None)
    monkeypatch.setattr(cli, "make_encoder", lambda cfg: None)
    with pytest.raises(SystemExit, match="duplicate passage_id"):
        cli.main(["build-index", "--passages", str(p), "--graphs", str(g)])


# -- extract-graphs resume after an interrupted write --------------------------

def test_extract_graphs_resumes_after_truncated_last_line(tmp_path, monkeypatch):
    llm = make_fake_llm()
    monkeypatch.setattr(cli, "make_extractor_llm", lambda cfg: llm)
    passages = tmp_path / "p.jsonl"
    passages.write_text("\n".join(json.dumps({"passage_id": f"9-{i}", "pmid": "9", "sent_idx": i, "text": "gout and kidney"})
                                  for i in range(3)), encoding="utf-8")
    out = tmp_path / "g.jsonl"
    out.write_text(json.dumps({"passage_id": "9-0", "kg": "{}"}) + "\n" + '{"passage_id": "9-1", "kg": "{\\"ent', encoding="utf-8")
    assert cli.main(["extract-graphs", "--passages", str(passages), "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["passage_id"] for r in rows] == ["9-0", "9-1", "9-2"]
    # a malformed line that is not the last one is an error
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{oops\n" + json.dumps({"passage_id": "9-0", "kg": "{}"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.main(["extract-graphs", "--passages", str(passages), "--out", str(bad)])


# -- CLI / config validation ----------------------------------------------------

def test_k_and_limit_must_be_positive():
    base = ["run-qa", "--method", "ecr_kg", "--dataset", "medmcqa", "--benchmark", "x", "--output-dir", "o"]
    for bad in (["--k", "0"], ["--k", "1", "-3"], ["--limit", "0"]):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(base + bad)
    assert cli.build_parser().parse_args(base + ["--k", "1", "5"]).k == [1, 5]


def test_timeout_must_be_number_or_null():
    with pytest.raises(TypeError):
        load_config([DEFAULT_CONFIG_PATH], ["generator.timeout_s=abc"])
    with pytest.raises(ValueError):
        load_config([DEFAULT_CONFIG_PATH], ["extractor.timeout_s=0"])
    assert load_config([DEFAULT_CONFIG_PATH], ["generator.timeout_s=30"]).generator.timeout_s == 30.0
    assert load_config([DEFAULT_CONFIG_PATH]).extractor.timeout_s is None


def test_generator_error_points_to_readme():
    with pytest.raises(ValueError, match="does not read .env"):
        OpenAICompatChat("", "", "", 0.0)


def test_mirage_url_is_pinned():
    assert "/3490d7b5b5fcb96288860ec74d18c3e398a56703/benchmark.json" in MIRAGE_URL
    assert MIRAGE_SHA256.startswith("6f7f08c6")


# -- retries -------------------------------------------------------------------

class _Resp:
    def __init__(self, status, payload=None):
        self.status_code = status
        self._payload = payload or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def test_post_json_retries_then_succeeds_with_same_body():
    seq = [requests.ConnectionError("down"), _Resp(429), _Resp(503), _Resp(200, {"ok": 1})]
    bodies, sleeps = [], []

    def post(url, json=None, headers=None, timeout=None):
        bodies.append(json)
        item = seq.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    assert post_json("u", {"a": 1}, max_retries=3, sleep=sleeps.append, post=post) == {"ok": 1}
    assert bodies == [{"a": 1}] * 4 and sleeps == [2.0, 4.0, 8.0]


def test_post_json_gives_up_and_does_not_retry_4xx():
    calls = []

    def post(url, json=None, headers=None, timeout=None):
        calls.append(1)
        return _Resp(429)

    with pytest.raises(requests.HTTPError):
        post_json("u", {}, max_retries=2, sleep=lambda s: None, post=post)
    assert len(calls) == 3
    calls.clear()

    def post400(url, json=None, headers=None, timeout=None):
        calls.append(1)
        return _Resp(400)

    with pytest.raises(requests.HTTPError):
        post_json("u", {}, max_retries=2, sleep=lambda s: None, post=post400)
    assert len(calls) == 1


# -- run-qa: entity cache written immediately, resume, extractor binding -------

@pytest.mark.skipif(not chromadb_available(), reason="chromadb not installed")
def test_run_qa_interrupted_resume_and_cache(tmp_path, monkeypatch):
    enc = FakeEncoder()
    llm = make_fake_llm()
    monkeypatch.setattr(cli, "make_encoder", lambda cfg: _Enc(enc))
    monkeypatch.setattr(cli, "make_extractor_llm", lambda cfg: llm)

    src = tmp_path / "pubmed.jsonl"
    src.write_text("\n".join(json.dumps(r) for r in [
        {"id": "PMID:1", "title": "t", "content": "Allopurinol lowers uric acid in gout. The kidney excretes uric acid."},
        {"id": "PMID:2", "title": "t", "content": "Insulin treats diabetes. Diabetes affects the kidney."},
    ]), encoding="utf-8")
    bench = tmp_path / "benchmark.json"
    bench.write_text(json.dumps({"medmcqa": {
        f"m{i}": {"question": q, "options": {"A": "a", "B": "b", "C": "c", "D": "d"}, "answer": "A"}
        for i, q in enumerate(["Which drug lowers uric acid in gout?", "Which hormone treats diabetes?",
                               "What does the kidney excrete?", "What is gout?"])
    }, "medqa": {}}), encoding="utf-8")
    data, idx, out = tmp_path / "data", tmp_path / "idx", tmp_path / "out"
    assert cli.main(["build-corpus", "--medrag-jsonl", str(src), "--out", str(data / "p.jsonl")]) == 0
    assert cli.main(["extract-graphs", "--passages", str(data / "p.jsonl"), "--out", str(data / "g.jsonl")]) == 0
    assert cli.main(["build-index", "--passages", str(data / "p.jsonl"), "--graphs", str(data / "g.jsonl"), "--index-path", str(idx)]) == 0

    class FailingGen:
        def __init__(self, fail_at):
            self.n, self.fail_at = 0, fail_at

        def chat(self, messages, options=None):
            self.n += 1
            if self.n == self.fail_at:
                raise RuntimeError("HTTP 429")
            return "A"

    run = ["run-qa", "--method", "ecr_kg", "--dataset", "medmcqa", "--benchmark", str(bench),
           "--k", "1", "--output-dir", str(out), "--index-path", str(idx)]
    monkeypatch.setattr(cli, "make_generator", lambda cfg: FailingGen(3))
    with pytest.raises(RuntimeError):
        cli.main(run)
    cache = out / "entity_cache_medmcqa.jsonl"
    cached = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines()]
    assert [c["qid"] for c in cached] == ["m0", "m1", "m2"]          # written as extracted, not at the end
    assert cached[0]["extractor"]["model"] == "llama3.1:8b-instruct-q4_K_M"
    assert len(read_records(out / "records_ecr_kg_medmcqa_k1.jsonl")) == 2

    n_entity_prompts = sum("Below is the text" in p for p in llm.prompts)
    monkeypatch.setattr(cli, "make_generator", lambda cfg: FailingGen(-1))
    assert cli.main(run) == 0                                         # resume
    recs = read_records(out / "records_ecr_kg_medmcqa_k1.jsonl")
    assert [r["qid"] for r in recs] == ["m0", "m1", "m2", "m3"]
    # only m3 needed a new entity extraction
    assert sum("Below is the text" in p for p in llm.prompts) == n_entity_prompts + 1

    # resuming with another configuration is refused
    with pytest.raises(SystemExit):
        cli.main(run + ["--set", "ged.alpha=0.3"])
    # a cache written by another extractor setting is refused
    with pytest.raises(SystemExit):
        cli.main(["run-qa", "--method", "entity_retrieval", "--dataset", "medmcqa", "--benchmark", str(bench),
                  "--k", "1", "--output-dir", str(tmp_path / "o2"), "--index-path", str(idx),
                  "--entity-cache", str(cache), "--set", "extractor.entity_options={seed: 1}"])
    # a cache written with another entity prompt is refused
    assert len(cached[0]["extractor"]["entity_prompt_sha256"]) == 64
    stale = tmp_path / "stale_cache.jsonl"
    stale.write_text("".join(
        json.dumps({**c, "extractor": {**c["extractor"], "entity_prompt_sha256": "0" * 64}}) + "\n" for c in cached
    ), encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.main(["run-qa", "--method", "entity_retrieval", "--dataset", "medmcqa", "--benchmark", str(bench),
                  "--k", "1", "--output-dir", str(tmp_path / "o4"), "--index-path", str(idx),
                  "--entity-cache", str(stale)])
    # a shared cache via --entity-cache gives another method the same V_q without re-extraction
    before = sum("Below is the text" in p for p in llm.prompts)
    assert cli.main(["run-qa", "--method", "entity_retrieval", "--dataset", "medmcqa", "--benchmark", str(bench),
                     "--k", "1", "--output-dir", str(tmp_path / "o3"), "--index-path", str(idx),
                     "--entity-cache", str(cache)]) == 0
    assert sum("Below is the text" in p for p in llm.prompts) == before
    # --fresh discards records
    assert cli.main(run + ["--fresh"]) == 0
    assert len(read_records(out / "records_ecr_kg_medmcqa_k1.jsonl")) == 4

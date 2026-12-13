"""Command-line entry points.

Subcommands::

    ecrkg download-benchmarks  --out data/benchmark.json | --file existing.json
    ecrkg fetch-pubmed         --pmid-list data/demo_pubmed_pmids.txt --out pubmed.jsonl [--verify-source data/demo_pubmed_source.json]
    ecrkg convert-baseline     --baseline-xml pubmed*.xml.gz --pmid-list ... --out pubmed.jsonl [--verify-source ...]
    ecrkg build-corpus         (--medrag-jsonl ... | --baseline-xml ... | --passage-manifest ...) --out data/passages.jsonl
    ecrkg extract-graphs       --passages data/passages.jsonl --out data/passage_graphs.jsonl   (Algorithm 1, lines 3-8)
    ecrkg build-index          --passages ... --graphs ...                                     (Algorithm 1, line 9)
    ecrkg run-qa               --method ecr_kg --dataset medmcqa --k 1 5 10 --output-dir OUT   (Algorithm 2)

Outputs are written only to paths given on the command line (and the index
path of the configuration).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .config import DEFAULT_CONFIG_PATH, Config, load_config

# ---------------------------------------------------------------------------
# Component factories (module-level so tests can substitute fakes).
# ---------------------------------------------------------------------------


def make_encoder(cfg: Config):
    from .encoders.dragon import DragonEncoder

    e = cfg.encoder
    return DragonEncoder(e.query_model, e.passage_model, e.pooling, e.max_length, e.device, e.batch_size)


def make_extractor_llm(cfg: Config):
    x = cfg.extractor
    if x.backend == "ollama":
        from .llm.ollama_backend import OllamaLLM

        return OllamaLLM(x.ollama_model, host=x.ollama_host or None, timeout=x.timeout_s, max_retries=x.max_retries)
    from .llm.hf4bit_backend import HF4BitLLM

    return HF4BitLLM(x.hf_model)


def make_generator(cfg: Config):
    from .llm.openai_compat import OpenAICompatChat

    g = cfg.generator
    return OpenAICompatChat(g.base_url, g.api_key, g.model, g.temperature, g.timeout_s, g.max_retries)


def make_store(cfg: Config, path: Optional[str] = None):
    from .index.chroma_store import ChromaStore

    return ChromaStore(path or cfg.index.path, cfg.index.collection, cfg.index.space)


# ---------------------------------------------------------------------------


def _read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _read_resumable_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read an output JSONL file written by this program, for resuming.

    If the process was interrupted while writing, the last line can be an
    incomplete JSON record. That line is removed from the file (with a
    warning) so the run can continue; a malformed line anywhere else is an
    error.
    """
    raw = path.read_bytes()
    lines = raw.split(b"\n")
    out: List[Dict[str, Any]] = []
    offset = 0
    for i, line in enumerate(lines):
        is_last = all(not rest.strip() for rest in lines[i + 1 :])
        if line.strip():
            try:
                out.append(json.loads(line.decode("utf-8-sig" if i == 0 else "utf-8")))
            except (json.JSONDecodeError, UnicodeDecodeError):
                if not is_last:
                    raise SystemExit(f"{path}: malformed line {i + 1}; fix or remove the file")
                print(f"warning: {path}: incomplete last line removed (interrupted write)", file=sys.stderr)
                with open(path, "r+b") as fh:
                    fh.truncate(offset)
                break
        offset += len(line) + 1
    return out


def _config(args) -> Config:
    if not args.config and not DEFAULT_CONFIG_PATH.exists():
        raise SystemExit("configs/default.yaml not found; pass --config PATH")
    paths = [args.config] if args.config else [DEFAULT_CONFIG_PATH]
    paths += list(args.config_override or [])
    return load_config(paths, args.set or [])


def cmd_download_benchmarks(args) -> int:
    from .data.benchmarks import MIRAGE_URL, verify_benchmark

    if args.file:
        counts = verify_benchmark(args.file)
        print(f"verified {args.file}: {counts}")
        return 0
    import requests

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(args.url or MIRAGE_URL, timeout=120)
    r.raise_for_status()
    tmp = out.with_suffix(out.suffix + ".part")
    tmp.write_bytes(r.content)
    try:
        counts = verify_benchmark(tmp)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out)
    print(f"downloaded and verified {out}: {counts}")
    return 0


def cmd_build_corpus(args) -> int:
    """Algorithm 1, line 2: sentence-level passages from PubMed abstracts."""
    from .data.pubmed import (
        abstracts_to_passages,
        iter_baseline_xml,
        iter_medrag_jsonl,
        iter_passage_manifest,
        read_pmid_list,
    )

    sources = [bool(args.medrag_jsonl), bool(args.baseline_xml), bool(args.passage_manifest)]
    if sum(sources) != 1:
        raise SystemExit("give exactly one of --medrag-jsonl, --baseline-xml, --passage-manifest")
    if args.passage_manifest and args.pmid_list:
        raise SystemExit("--pmid-list cannot be combined with --passage-manifest (a manifest is used as-is)")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pmids = read_pmid_list(args.pmid_list) if args.pmid_list else None
    if args.passage_manifest:
        passages: Iterable[Dict[str, Any]] = iter_passage_manifest(args.passage_manifest)
    else:
        if args.verify_source:
            if not args.medrag_jsonl:
                raise SystemExit("--verify-source applies to --medrag-jsonl input")
            _verify_medrag_input(args.medrag_jsonl, args.verify_source, args.strict)
        abstracts = iter_medrag_jsonl(args.medrag_jsonl) if args.medrag_jsonl else iter_baseline_xml(args.baseline_xml)
        passages = abstracts_to_passages(abstracts, pmids)
    n_pass, pmid_seen, ids_seen = 0, set(), set()
    tmp = out.with_name(out.name + ".part")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            for p in passages:
                if p["passage_id"] in ids_seen:
                    raise SystemExit(f"duplicate passage_id {p['passage_id']!r} in the input; passage IDs must be unique")
                ids_seen.add(p["passage_id"])
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
                n_pass += 1
                pmid_seen.add(p["pmid"])
        if pmids is not None:
            missing = pmids - pmid_seen
            print(f"PMID list: {len(pmids)} PMIDs, {len(missing)} not found in the input (or without abstract text)")
            if pmids and not pmid_seen:
                raise SystemExit("none of the PMIDs in --pmid-list was found in the input")
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"abstracts: {len(pmid_seen)}  passages: {n_pass}  -> {out}")
    return 0


def _check_report(report: Dict[str, Any], strict: bool) -> None:
    from .data.pubmed_sources import format_report

    print(format_report(report))
    if strict and (report["differing"] or report["missing"]):
        raise SystemExit("--strict: some listed records are missing or differ from the recorded digests")


def _load_manifest(path: str) -> Dict[str, Any]:
    """Load a source manifest; a missing, malformed or altered manifest stops with a message."""
    from .data.pubmed_sources import load_source_manifest

    try:
        return load_source_manifest(path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        detail = f"missing field {exc}" if isinstance(exc, KeyError) else str(exc)
        raise SystemExit(f"invalid source manifest {path}: {detail}")


def _verify_medrag_input(paths: List[str], manifest_path: str, strict: bool) -> None:
    """Check MedRAG JSONL input against a source manifest (file and per-record SHA-256)."""
    from .data.pubmed import _expand, iter_medrag_jsonl
    from .data.pubmed_sources import compare_digests, file_sha256

    manifest = _load_manifest(manifest_path)
    want = manifest["source"]["sha256"]
    for f in _expand(paths, ("*.jsonl",)):
        got = file_sha256(f)
        status = "matches" if got == want else "differs from"
        print(f"{f}: sha256 {got} {status} the recorded source file ({manifest['source']['file']})")
    records = ({"id": a.pmid, "content": a.text} for a in iter_medrag_jsonl(paths))
    _check_report(compare_digests(records, manifest["expected"]), strict)


def _pmids_for_fetch(args) -> List[str]:
    from .data.pubmed_sources import read_pmid_sequence

    pmids = list(dict.fromkeys(read_pmid_sequence(args.pmid_list)))
    if args.limit:
        pmids = pmids[: args.limit]
    if not pmids:
        raise SystemExit("the PMID list is empty")
    return pmids


def _finish_records(records: List[Dict[str, Any]], pmids: List[str], args) -> int:
    from .data.pubmed_sources import compare_digests, write_jsonl

    n = write_jsonl(records, args.out)
    print(f"records with abstract text: {n} of {len(pmids)} listed PMIDs -> {args.out}")
    if args.verify_source:
        manifest = _load_manifest(args.verify_source)
        expected = {p: manifest["expected"][p] for p in pmids if p in manifest["expected"]}
        if len(expected) != len(pmids):
            print(f"{len(pmids) - len(expected)} requested PMIDs are not in the source manifest")
        _check_report(compare_digests(records, expected), args.strict)
    return 0


def cmd_fetch_pubmed(args) -> int:
    """Fetch listed PubMed records with NCBI E-utilities efetch (MedRAG JSONL output)."""
    from .data.pubmed_sources import efetch_pubmed_xml, medrag_records_from_xml, ordered_records

    pmids = _pmids_for_fetch(args)
    records: List[Dict[str, Any]] = []
    for xml_text in efetch_pubmed_xml(pmids, batch_size=args.batch_size):
        records.extend(medrag_records_from_xml(xml_text))
    return _finish_records(ordered_records(records, pmids), pmids, args)


def cmd_convert_baseline(args) -> int:
    """Convert NLM baseline XML to MedRAG JSONL, restricted to a PMID list."""
    from .data.pubmed_sources import iter_baseline_medrag, ordered_records

    pmids = _pmids_for_fetch(args)
    records = ordered_records(iter_baseline_medrag(args.baseline_xml, set(pmids)), pmids)
    return _finish_records(records, pmids, args)


def cmd_extract_graphs(args) -> int:
    """Algorithm 1, lines 3-8: three-stage extraction per passage (resumable)."""
    from .extraction.passage_triples import PassageTripleExtractor
    from .graph.passage_graph import serialize_kg

    cfg = _config(args)
    if args.backend:
        cfg.extractor.backend = args.backend
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {r["passage_id"] for r in _read_resumable_jsonl(out)}
    extractor = PassageTripleExtractor(make_extractor_llm(cfg), cfg.extractor.triple_options)
    n_new = 0
    with open(args.passages, "r", encoding="utf-8-sig") as src, open(out, "a", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            p = json.loads(line)
            if p["passage_id"] in done:
                continue
            kg = extractor.extract(p["text"])
            dst.write(json.dumps({"passage_id": p["passage_id"], "kg": serialize_kg(kg.entities, kg.triples)}, ensure_ascii=False) + "\n")
            dst.flush()
            done.add(p["passage_id"])
            n_new += 1
    print(f"extracted {n_new} passages (skipped existing: {len(done) - n_new}); stats: {extractor.stats.as_dict()}")
    return 0


def cmd_build_index(args) -> int:
    """Algorithm 1, line 9: write (p, E(p), Serialize(G_p)) records."""
    cfg = _config(args)
    passages = _read_jsonl(args.passages)
    ids = [p["passage_id"] for p in passages]
    if len(set(ids)) != len(ids):
        from collections import Counter

        dup = next(i for i, c in Counter(ids).items() if c > 1)
        raise SystemExit(f"{args.passages}: duplicate passage_id {dup!r}; passage IDs must be unique")
    graphs = {r["passage_id"]: r["kg"] for r in _read_jsonl(args.graphs)}
    missing = [p["passage_id"] for p in passages if p["passage_id"] not in graphs]
    if missing:
        raise SystemExit(f"{len(missing)} passages have no graph (first: {missing[0]}); run extract-graphs first")
    store = make_store(cfg, args.index_path)
    encoder = make_encoder(cfg)
    bs = args.batch_size
    for s in range(0, len(passages), bs):
        batch = passages[s : s + bs]
        ids = [p["passage_id"] for p in batch]
        have = store.existing_ids(ids)
        batch = [p for p in batch if p["passage_id"] not in have]
        if not batch:
            continue
        vecs = encoder.embed_passages([p["text"] for p in batch])
        store.add(
            [p["passage_id"] for p in batch],
            vecs,
            [p["text"] for p in batch],
            [{"pmid": str(p["pmid"]), "passage_id": p["passage_id"], "kg": graphs[p["passage_id"]]} for p in batch],
        )
    print(f"index records: {store.count()}")
    return 0


class EntityCache(dict):
    """Per-question query entities (V_q), persisted one line per question.

    Every new entry is appended and flushed immediately, so an interrupted
    run keeps what was extracted. Each line records the extractor that
    produced it; a cache written by a different extractor setting is
    rejected, so that all methods compared on one cache share the same V_q.
    """

    def __init__(self, path: Path, extractor: Dict[str, Any]):
        super().__init__()
        self.path = path
        self.extractor = extractor
        if path.exists():
            for r in _read_resumable_jsonl(path):
                if r.get("extractor") != extractor:
                    raise SystemExit(
                        f"{path} was written with extractor {r.get('extractor')!r}, but the current setting is "
                        f"{extractor!r}; use another --entity-cache / --output-dir or the same extractor setting"
                    )
                super().__setitem__(r["qid"], {"entities": r["entities"], "raw": r.get("raw")})

    def __setitem__(self, qid: str, value: Dict[str, Any]) -> None:
        super().__setitem__(qid, value)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"qid": qid, "extractor": self.extractor, **value}, ensure_ascii=False) + "\n")
            fh.flush()


def _extractor_signature(cfg: Config) -> Dict[str, Any]:
    """Settings that determine V_q; a cache written under other settings is refused."""
    import hashlib

    from .prompts import QUERY_ENTITY_PROMPT

    x = cfg.extractor
    model = x.ollama_model if x.backend == "ollama" else x.hf_model
    prompt_sha256 = hashlib.sha256(QUERY_ENTITY_PROMPT.encode("utf-8")).hexdigest()
    return {
        "backend": x.backend,
        "model": model,
        "entity_options": dict(x.entity_options),
        "entity_prompt_sha256": prompt_sha256,
    }


def cmd_run_qa(args) -> int:
    """Algorithm 2 for one method over a dataset, for each k.

    Resumable: questions that already have a record for (method, dataset, k)
    in ``--output-dir`` are skipped, unless ``--fresh`` is given. Resuming
    with a different configuration is refused.
    """
    from .data.benchmarks import load_mirage
    from .evaluate import RecordWriter, accuracy
    from .extraction.query_entities import QueryEntityExtractor
    from .extraction.query_triples import QueryTripleExtractor
    from .graph.ged import ApproxGED
    from .pipeline.methods import ECRKG, GED_METHODS, METHODS, NEEDS_ENTITIES
    from .provenance import provenance, redact

    cfg = _config(args)
    ks = args.k or cfg.eval.k
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = load_mirage(args.benchmark, args.dataset)
    if args.limit:
        samples = samples[: args.limit]
    assert args.method in METHODS

    rec_paths = {k: out_dir / f"records_{args.method}_{args.dataset}_k{k}.jsonl" for k in ks}
    info_path = out_dir / f"run_info_{args.method}_{args.dataset}.json"
    run_key = {"config": cfg.to_dict(), "method": args.method, "dataset": args.dataset}
    if args.fresh:
        for path in rec_paths.values():
            path.unlink(missing_ok=True)
    elif any(path.exists() for path in rec_paths.values()) and info_path.exists():
        old = json.loads(info_path.read_text(encoding="utf-8"))["settings"]
        if {key: old.get(key) for key in run_key} != redact(run_key):
            raise SystemExit(
                f"{out_dir} holds records of a run with a different configuration; "
                "use another --output-dir or --fresh"
            )

    encoder = make_encoder(cfg)
    store = make_store(cfg, args.index_path)
    generator = make_generator(cfg)
    needs_llm = args.method in NEEDS_ENTITIES
    ext_llm = make_extractor_llm(cfg) if needs_llm else None
    entity_fn = QueryEntityExtractor(ext_llm, cfg.extractor.entity_options).extract if ext_llm else None
    triple_fn = QueryTripleExtractor(ext_llm, cfg.extractor.triple_options) if (ext_llm and args.method in GED_METHODS) else None
    ged = ApproxGED(encoder.embed_terms, cfg.ged.node_indel, cfg.ged.edge_indel, cfg.ged.alpha)

    cache_path = Path(args.entity_cache) if args.entity_cache else out_dir / f"entity_cache_{args.dataset}.jsonl"
    cache = EntityCache(cache_path, _extractor_signature(cfg)) if needs_llm else {}

    pipe = ECRKG(encoder, store.search, entity_fn, triple_fn, ged, generator, entity_cache=cache)
    info_path.write_text(
        json.dumps(
            provenance({**run_key, "k": ks, "n_questions": len(samples), "entity_cache": str(cache_path) if needs_llm else None}),
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    for k in ks:
        rec_path = rec_paths[k]
        records = _read_resumable_jsonl(rec_path) if rec_path.exists() else []
        done = {r["qid"] for r in records}
        writer = RecordWriter(rec_path)
        try:
            for s in samples:
                if s.qid in done:
                    continue
                rec = pipe.answer(args.method, s, k)
                writer.write(rec)
                records.append(rec)
        finally:
            writer.close()
        wanted = {s.qid for s in samples}
        m = accuracy(r for r in records if r["qid"] in wanted)
        print(f"{args.method} {args.dataset} Acc@{k} = {m['acc']:.4f} (SE {m['se']:.4f}, N {m['n']}, unparsed {m['unparsed']})")

    if triple_fn is not None and triple_fn.parse_failures:
        print(f"query-graph triple parse failures: {triple_fn.parse_failures}")
    return 0


def _positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}")
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer: {text!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    from .pipeline.methods import METHODS

    p = argparse.ArgumentParser(prog="ecrkg", description="ECR-KG reference implementation")
    sub = p.add_subparsers(dest="command", required=True)

    def add_cfg(sp):
        sp.add_argument("--config", help="base YAML config (default: configs/default.yaml)")
        sp.add_argument("--config-override", action="append", help="extra YAML merged on top (repeatable)")
        sp.add_argument("--set", action="append", metavar="SECTION.KEY=VALUE", help="override one value (repeatable)")

    sp = sub.add_parser("download-benchmarks", help="download and verify MIRAGE benchmark.json")
    g = sp.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", help="destination path for benchmark.json")
    g.add_argument("--file", help="verify an existing local file instead of downloading")
    sp.add_argument("--url", help=argparse.SUPPRESS)
    sp.set_defaults(func=cmd_download_benchmarks)

    sp = sub.add_parser("fetch-pubmed", help="fetch listed PubMed records via NCBI E-utilities (MedRAG JSONL)")
    sp.add_argument("--pmid-list", required=True, help="PMID list, one per line (e.g. data/demo_pubmed_pmids.txt)")
    sp.add_argument("--out", required=True, help="output MedRAG-format JSONL")
    sp.add_argument("--batch-size", type=_positive_int, default=200, help="PMIDs per efetch request")
    sp.add_argument("--limit", type=_positive_int, help="only the first N PMIDs of the list")
    sp.add_argument("--verify-source", help="source manifest with content digests (e.g. data/demo_pubmed_source.json)")
    sp.add_argument("--strict", action="store_true", help="exit with an error if any record is missing or differs")
    sp.set_defaults(func=cmd_fetch_pubmed)

    sp = sub.add_parser("convert-baseline", help="NLM baseline XML -> MedRAG JSONL for listed PMIDs")
    sp.add_argument("--baseline-xml", nargs="+", required=True, help="NLM PubMed baseline XML(.gz) files or directories")
    sp.add_argument("--pmid-list", required=True, help="PMID list, one per line")
    sp.add_argument("--out", required=True, help="output MedRAG-format JSONL")
    sp.add_argument("--limit", type=_positive_int, help="only the first N PMIDs of the list")
    sp.add_argument("--verify-source", help="source manifest with content digests")
    sp.add_argument("--strict", action="store_true", help="exit with an error if any record is missing or differs")
    sp.set_defaults(func=cmd_convert_baseline)

    sp = sub.add_parser("build-corpus", help="Algorithm 1 line 2: sentence-level PubMed passages")
    sp.add_argument("--medrag-jsonl", "--pubmed-jsonl", dest="medrag_jsonl", nargs="+",
                    help="MedRAG PubMed JSONL files or directories")
    sp.add_argument("--baseline-xml", nargs="+", help="NLM PubMed baseline XML(.gz) files or directories")
    sp.add_argument("--passage-manifest", help="existing passage list (passage_id, text) used as-is")
    sp.add_argument("--pmid-list", help="optional PMID list, one per line")
    sp.add_argument("--verify-source", help="check --medrag-jsonl input against a source manifest "
                    "(file SHA-256 and per-record content SHA-256), e.g. data/demo_pubmed_source.json")
    sp.add_argument("--strict", action="store_true", help="with --verify-source: stop if any record is missing or differs")
    sp.add_argument("--out", required=True, help="output passages.jsonl")
    sp.set_defaults(func=cmd_build_corpus)

    sp = sub.add_parser("extract-graphs", help="Algorithm 1 lines 3-8: passage graphs (resumable)")
    add_cfg(sp)
    sp.add_argument("--passages", required=True)
    sp.add_argument("--out", required=True, help="output passage_graphs.jsonl")
    sp.add_argument("--backend", choices=["ollama", "hf4bit"])
    sp.set_defaults(func=cmd_extract_graphs)

    sp = sub.add_parser("build-index", help="Algorithm 1 line 9: vector index with graphs in metadata")
    add_cfg(sp)
    sp.add_argument("--passages", required=True)
    sp.add_argument("--graphs", required=True)
    sp.add_argument("--index-path", help="override index.path")
    sp.add_argument("--batch-size", type=int, default=256)
    sp.set_defaults(func=cmd_build_index)

    sp = sub.add_parser("run-qa", help="Algorithm 2: answer a benchmark with one method")
    add_cfg(sp)
    sp.add_argument("--method", required=True, choices=list(METHODS))
    sp.add_argument("--dataset", required=True, choices=["medmcqa", "medqa"])
    sp.add_argument("--benchmark", required=True, help="path to verified MIRAGE benchmark.json")
    sp.add_argument("--k", type=_positive_int, nargs="+", help="override eval.k (default 1 5 10)")
    sp.add_argument("--output-dir", required=True, help="directory for per-question records")
    sp.add_argument("--index-path", help="override index.path")
    sp.add_argument("--limit", type=_positive_int, help="only the first N questions (debugging)")
    sp.add_argument("--entity-cache", help="entity cache file shared across methods "
                    "(default: OUTPUT_DIR/entity_cache_<dataset>.jsonl)")
    sp.add_argument("--fresh", action="store_true", help="discard existing records of this method/dataset/k instead of resuming")
    sp.set_defaults(func=cmd_run_qa)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())

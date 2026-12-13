# ECR-KG

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25157133.svg)](https://doi.org/10.5281/zenodo.25157133)

Archived on Zenodo: https://doi.org/10.5281/zenodo.25157133 (all versions); version 1.0.0: https://doi.org/10.5281/zenodo.25157134.

Reference implementation of **ECR-KG**, a retrieval-augmented generation method for biomedical multiple-choice question answering. It has three online stages and one offline indexing step:

1. **Entity-centric query rewriting** (paper §3.3; Algorithm 2 lines 1–2). A 4-bit LLaMA-3.1-8B extractor finds the medical entities of the question. Each entity becomes a template sub-query, and the original query (the question stem) is kept, so a question with n entities gives n + 1 sub-queries.
2. **Expanded candidate pool** (§3.3; Algorithm 2 lines 4–8). Each sub-query retrieves its top-k passages with Dragon. The results are merged and deduplicated.
3. **GED re-ranking** (§3.4; Eq. 1–2; Algorithm 2 lines 3, 9–13). A query graph is built from the entities. Each candidate passage's precomputed graph is compared with it by approximate graph edit distance (Riesen–Bunke bipartite matching, as drawn in Fig. 2). The k passages with the smallest distance go to the generator (Algorithm 2 line 14).
4. **Offline indexing** (§3.2; Algorithm 1). PubMed abstracts are split into sentences. Each sentence gets a three-stage triple extraction (entities → relations for each entity pair → evidence check of those triples). Its passage graph is stored as JSON in the vector-store metadata, next to its Dragon vector.

The code follows the method as specified in the paper. Where the paper leaves a detail open, the implementation makes a choice; every such case is listed below under *Items not specified by the paper* and *Points the paper leaves open*.

In this README, "the paper" is the journal manuscript *ECR-KG: Entity-Centric Retrieval with Knowledge-Graph Structural Re-ranking for Biomedical Question Answering* (C.-J. Chang, C.-R. Wei, W.-P. Lee; under review), which extends an earlier conference paper (PACIS 2026; see section 8). Section numbers (§), algorithms, equations, figures and tables refer to the journal manuscript.

This repository contains code and a demo source for the PubMed corpus: a list of PubMed identifiers (PMIDs) with per-record content digests (see section 2). It contains no experimental results, benchmark files, abstract or corpus text, or model weights (see `DATA_LICENSES.md`).

## 1. Installation

```bash
python -m venv .venv && . .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
# optional: transformers + bitsandbytes 4-bit extractor backend
pip install -r requirements-extract.txt
```

The default extractor backend is [Ollama](https://ollama.com):

```bash
ollama pull llama3.1:8b-instruct-q4_K_M
```

Python ≥ 3.10. Tests: `pip install pytest && pytest` (fully offline; fake encoder and fake LLMs are injected).

## 2. Data preparation

**Benchmarks** (MIRAGE `benchmark.json`; not redistributed here):

```bash
ecrkg download-benchmarks --out data/benchmark.json
ecrkg download-benchmarks --file data/benchmark.json     # verify an existing copy
```

The download is checked against a fixed SHA-256, the question counts (MedMCQA 4,183, MedQA 1,273), exactly four options A–D per question, and a gold answer in A–D. Any mismatch is an error. In MIRAGE, `medmcqa` is the MedMCQA official dev (validation) split and `medqa` is the MedQA-USMLE English 4-option test set. Questions are processed in `sorted(key)` order.

**Corpus** (Algorithm 1 line 2: sentence-level passages from PubMed abstracts):

```bash
# MedRAG PubMed JSONL (id/PMID, title, content)
ecrkg build-corpus --medrag-jsonl path/to/pubmed_jsonl_dir --pmid-list pmids.txt --out data/passages.jsonl
# or NLM PubMed baseline XML (https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/)
ecrkg build-corpus --baseline-xml path/to/pubmed*.xml.gz --pmid-list pmids.txt --out data/passages.jsonl
# or an existing passage list used as-is (passage_id, text[, pmid])
ecrkg build-corpus --passage-manifest passages_manifest.jsonl --out data/passages.jsonl
```

Only the abstract body is used, not the title. Passage IDs are `<pmid>-<n>`, where `n` is the 0-based sentence index.

**PubMed corpus (demo source).** Following §3.2 of the paper, the retrieval corpus consists of sentence-level passages from PubMed abstracts. This repository provides a demo source for building such a corpus: the PubMed records of one MedRAG-format chunk file, `pubmed24n0001.jsonl`, i.e. the output of MedRAG's conversion script (https://github.com/Teddy-XiongGZ/MedRAG, `src/data/pubmed.py`) applied to the NLM PubMed 2024 baseline file `pubmed24n0001.xml.gz`. The two files below describe the demo source:

- `data/demo_pubmed_pmids.txt`: the PMIDs of the 15,377 abstracts in that file, one integer per line, in the order of the file;
- `data/demo_pubmed_source.json`: the description of the source, the SHA-256 of the source file, and the SHA-256 of each record's `content` string (UTF-8), in the order of the PMID list, with one check value over the whole digest list.

These files contain identifiers and digests only, no abstract text. Neither `pubmed24n0001.jsonl` nor the 2024 baseline file it is derived from is currently distributed: the MedRAG PubMed collection on Hugging Face (https://huggingface.co/datasets/MedRAG/pubmed) holds chunk files from the 2023 baseline (`pubmed23n*.jsonl`, with a different `id` format), and the NLM baseline directory holds only the current year's files. Route (a) therefore applies only to an existing local copy; in general the abstracts are obtained with (b) or (c). The abstracts can be obtained in three ways; each can be checked against the recorded digests with `--verify-source data/demo_pubmed_source.json` (add `--strict` to stop on any missing or differing record):

```bash
# (a) an existing local copy of pubmed24n0001.jsonl (not publicly available): file SHA-256 and per-record digests are checked
ecrkg build-corpus --pubmed-jsonl path/to/pubmed24n0001.jsonl --pmid-list data/demo_pubmed_pmids.txt \
    --verify-source data/demo_pubmed_source.json --out data/passages.jsonl

# (b) NCBI E-utilities efetch for the listed PMIDs, written in MedRAG JSONL format
ecrkg fetch-pubmed --pmid-list data/demo_pubmed_pmids.txt --out data/pubmed_demo.jsonl \
    --verify-source data/demo_pubmed_source.json
ecrkg build-corpus --pubmed-jsonl data/pubmed_demo.jsonl --pmid-list data/demo_pubmed_pmids.txt --out data/passages.jsonl

# (c) NLM PubMed baseline XML of the current year (e.g. pubmed26n0001.xml.gz), filtered by the PMID list
ecrkg convert-baseline --baseline-xml path/to/pubmed26n0001.xml.gz --pmid-list data/demo_pubmed_pmids.txt \
    --out data/pubmed_demo.jsonl --verify-source data/demo_pubmed_source.json
ecrkg build-corpus --pubmed-jsonl data/pubmed_demo.jsonl --pmid-list data/demo_pubmed_pmids.txt --out data/passages.jsonl
```

For (b) and (c), `content` is built as in MedRAG's conversion script: the raw text of the `AbstractText` elements of `<Article>`, joined by one space, with XML character references kept and `>` characters removed; records without abstract text are skipped (`src/ecrkg/data/pubmed_sources.py`). `fetch-pubmed` sends at most three requests per second with `tool=ecrkg`, and adds `api_key` and `email` only if the environment variables `NCBI_API_KEY` and `NCBI_EMAIL` are set (no default value). The NCBI E-utilities usage guidelines (see `DATA_LICENSES.md`) ask that requests identify the user through the `tool` and `email` parameters, so set `NCBI_EMAIL` before fetching. PubMed records can be revised after the 2024 baseline, and E-utilities output can differ from the baseline file in whitespace, so a rebuilt record may not match its recorded digest; the verification prints how many records match, differ or are missing, and lists the PMIDs that do not match.

*Corpus size:* sentence segmentation of the 15,377 demo abstracts with this repository's splitter gives 102,301 passages; the corpus used in the paper (the paper's corpus A) has 93,228 passages. The two sizes are expected to differ, because the files above are a demo source. Any other passage list can be supplied with `--passage-manifest`.

## 3. Offline indexing (Algorithm 1)

```bash
ecrkg extract-graphs --passages data/passages.jsonl --out data/passage_graphs.jsonl [--backend ollama|hf4bit]
ecrkg build-index    --passages data/passages.jsonl --graphs data/passage_graphs.jsonl
```

`extract-graphs` can be resumed: passages already in the output file are skipped, and an incomplete last line left by an interrupted write is removed (with a warning) before continuing. `build-corpus` and `build-index` stop with an error on duplicate passage IDs; `build-index` also stops if any passage has no graph. A passage with no extracted entities is stored with an empty graph. With `--pmid-list`, `build-corpus` reports how many listed PMIDs were not found in the input and stops if none was found. Input text files may be UTF-8 (with or without BOM) or UTF-16 with BOM.

## 4. Running (Algorithm 2)

```bash
ecrkg run-qa --method ecr_kg       --dataset medmcqa --benchmark data/benchmark.json --k 1 5 10 --output-dir outputs/run1
ecrkg run-qa --method standard_rag --dataset medqa   --benchmark data/benchmark.json --k 1 5 10 --output-dir outputs/run1
```

Each run writes per-question records (`records_<method>_<dataset>_k<k>.jsonl`), a run-information file with secrets redacted, and a per-question entity cache to `--output-dir`. It prints Acc@k, its binomial standard error and the number of unparsable outputs to the terminal. The `scripts/*.py` files are thin wrappers around the same commands.

`run-qa` can be resumed: questions that already have a record for the same method, dataset and k in `--output-dir` are skipped (`--fresh` discards those records instead); resuming with a different configuration is refused. Each newly extracted entity set is written to the entity cache immediately. Network errors, HTTP 429 and 5xx from the extractor or generator endpoint are retried a bounded number of times (`extractor.max_retries`, `generator.max_retries`; per-request timeouts `extractor.timeout_s`, `generator.timeout_s`).

Methods and the rows of the paper's ablation table (Table 3), whose ablation setting is MedMCQA with the mistral-675b generator:

| `--method` | Table 3 row | Query rewriting | Expanded pool | GED re-ranking | Retrieval queries | Depth per query | Final order |
|---|---|---|---|---|---|---|---|
| `standard_rag` | Standard RAG | – | – | – | original query | k | dense distance |
| `deeper_rag` | RAG + deeper retrieval (see section 7) | – | ✓ | – | original query | (n+1)·k | dense distance |
| `entity_retrieval` | Entity-centric retrieval | ✓ | ✓ | – | n templates + original | k | smallest dense distance over sub-queries |
| `ged_only` | GED re-ranking only | – | ✓ | ✓ | original query | (n+1)·k | d(p) |
| `ecr_kg` | Full ECR-KG | ✓ | ✓ | ✓ | n templates + original | k | d(p) |

The original query is the question stem, as in the example of §3.3 (the templated sub-queries "plus the original stem"); the generator receives the stem followed by the four options. n is the number of entities extracted for the question. All methods share the corpus, index, generator, prompt and decoding settings.

The query entities V_q are extracted once per question and stored in the entity cache. **Methods share V_q only if they use the same cache**: run them with the same `--output-dir` (as in the example above) or pass the same `--entity-cache FILE`. The cache records the extractor backend, model, `entity_options` and a SHA-256 hash of the entity prompt; a cache written with a different extractor setting or prompt is refused. The query graph is rebuilt in each `run-qa` process from the cached V_q (triple extraction at temperature 0). Query-side entity extraction uses the backend's default decoding; to make it repeatable, set a seed, e.g. `--set extractor.entity_options="{seed: 0}"`.

## 5. Configuration and environment variables

All settings are in `configs/default.yaml`. You can layer files with `--config-override FILE.yaml` or override single values with `--set section.key=value` (for example `--set extractor.entity_options="{seed: 0}"`). `${VAR}` references are read from the process environment. `configs/generators.example.yaml` shows how to select a generator model.

The code does not read `.env` files: `.env.example` only lists the variable names. Export the variables in your shell (`export ECRKG_GEN_MODEL=...`; Windows: `set ECRKG_GEN_MODEL=...` or `$env:ECRKG_GEN_MODEL="..."`), or pass the values with `--set generator.base_url=... --set generator.model=...`.

| Variable | Purpose |
|---|---|
| `ECRKG_GEN_BASE_URL` | OpenAI-compatible endpoint for the generator (`…/v1`) |
| `ECRKG_GEN_API_KEY` | API key for that endpoint |
| `ECRKG_GEN_MODEL` | generator model id |
| `OLLAMA_HOST` | Ollama host for the extractor (default `http://localhost:11434`) |
| `HF_TOKEN` | Hugging Face token (gated Llama weights, `hf4bit` backend) |

The paper's generators are `mistralai/Mistral-Large-3-675B-Instruct-2512` (mistral-675b), NVIDIA Nemotron 3 Nano Omni 30B-A3B and NVIDIA Nemotron 3 Super 120B-A12B. The paper does not give model ids for the two Nemotron models. All three are called the same way; only the model id differs.

## 6. Paper-to-code map

Code paths are relative to `src/ecrkg/`; the demo source files are in `data/` at the repository root.

| Paper | Code |
|---|---|
| §3.2, Alg. 1 line 2 (SentenceSplit) | `data/sentences.py:split_sentences`, `data/pubmed.py:abstracts_to_passages`, `cli.py:cmd_build_corpus` |
| §3.2 (PubMed corpus, demo source) | repository root: `data/demo_pubmed_pmids.txt`, `data/demo_pubmed_source.json`; code: `data/pubmed_sources.py` (`cli.py:cmd_fetch_pubmed / cmd_convert_baseline`) |
| §3.2, Alg. 1 line 4 (ExtractEntities, six classes) | `extraction/passage_triples.py:PassageTripleExtractor.extract_entities` |
| §3.2, Alg. 1 line 5 (ProbeRelations) | `PassageTripleExtractor.probe_relations` |
| §3.2, Alg. 1 line 6 (ValidateEvidence, discard rules) | `PassageTripleExtractor.validate_evidence` |
| §3.2, Alg. 1 lines 7–8 (directed multigraph G_p) | `graph/passage_graph.py:build_passage_graph` |
| §3.2, Alg. 1 line 9 (index record, JSON in metadata) | `graph/passage_graph.py:serialize_kg`, `index/chroma_store.py:ChromaStore.add`, `cli.py:cmd_build_index` |
| Fig. 1 (Dragon query / passage encoders) | `encoders/dragon.py:DragonEncoder.embed_queries / embed_passages` |
| §3.3, Alg. 2 line 1 (query entities) | `extraction/query_entities.py:QueryEntityExtractor.extract`, `parse_entities` |
| §3.3, Alg. 2 line 2 (n+1 sub-queries, template) | `pipeline/rewrite.py:make_subqueries` |
| §3.3, Alg. 2 line 3 (query graph) | `graph/query_graph.py:build_query_graph`, `extraction/query_triples.py` |
| §3.3, Alg. 2 lines 4–8 (DenseRetrieve, Dedup) | `pipeline/pool.py:build_pool`, `index/chroma_store.py:ChromaStore.search` |
| §3.4, Eq. 1, Fig. 2, Alg. 2 line 10 (approximate GED: node-cost assignment matrix, edge costs from the node assignment) | `graph/ged.py:ApproxGED.assignment / distance` |
| §3.4, c_sub = 1 − sim | `graph/ged.py:ApproxGED.node_sub_cost` |
| §3.4, Eq. 2, Alg. 2 line 11 (reporting score) | `graph/ged.py:score_from_distance` |
| §3.4, Alg. 2 line 13 (k smallest d) | `graph/ged.py:rank_by_distance` |
| Alg. 2 (full) | `pipeline/methods.py:ECRKG._select_ecr_kg`, `ECRKG.answer` |
| §4.2, Alg. 2 line 14 (generator, sampling off) | `generate.py:build_messages / generate_answer`, `llm/openai_compat.py` |
| §4.2 (letter match, Acc@k) | `answer_parsing.py:parse_answer`, `evaluate.py:accuracy` |
| §4.1 (MedMCQA validation, MedQA test) | `data/benchmarks.py:verify_benchmark / load_mirage` |
| §4.2 (Standard RAG) | `pipeline/methods.py:ECRKG.select("standard_rag")` |
| §4.4, Table 3 (ablations) | `pipeline/methods.py:ECRKG.select` (`deeper_rag`, `entity_retrieval`, `ged_only`) |

## 7. Items not specified by the paper

Each item below is marked *[impl]*: the paper does not specify this; this is the implementation's choice.

- Sentence splitter: a rule-based splitter that does not break after common abbreviations (e.g., et al., E. coli). Only the abstract body is used, not the title. *[impl]*
- Extractor model: LLaMA-3.1-8B **Instruct**. The default is Ollama `llama3.1:8b-instruct-q4_K_M` (GGUF Q4_K_M). The optional `hf4bit` backend uses bitsandbytes NF4, a different 4-bit quantisation whose outputs are not guaranteed to be identical. *[impl]*
- Passage-side three-stage prompt texts: the paper does not print them; the texts in `prompts.py` follow the stages described in §3.2. *[impl]*
- Stage 2 (ProbeRelations, "for each entity pair"): all unordered pairs of distinct stage-1 entities are listed in one prompt per passage, rather than one call per pair; a returned triple must connect the two entities of a listed pair, in either direction. A passage with fewer than two entities has no pairs and skips stages 2 and 3. *[impl]*
- Stage 3 (ValidateEvidence, `T ← ValidateEvidence(p, T)`): stage 3 only filters the stage-2 set T. A stage-3 triple is matched to T by exact subject, predicate and object after stripping whitespace; the kept triple has the stage-2 predicate and the stage-3 evidence. Triples returned by stage 3 that are not in T are discarded and counted. *[impl]*
- Passage extraction decoding: temperature 0. *[impl]*
- Discard rules: (a) subject and object must exactly match a stage-1 entity name, after stripping surrounding whitespace; (b) the evidence must be non-null and must be a substring of the passage after whitespace normalisation. Entities outside the six classes are dropped; the class check is case-insensitive. A passage with no triples from stage 2 skips stage 3. A JSON parse failure is counted and not retried: at stage 1 the passage gets an empty graph; at stage 2 or 3 the stage-1 entities are kept as isolated nodes with no edges (Algorithm 1 line 8, G_p ← (V_p, E_p)). *[impl]*
- Graph serialisation: JSON in the metadata field `kg` (entities and triples, with evidence); no pickle. *[impl]*
- Vector store: ChromaDB, HNSW, squared-L2 distance. HNSW is approximate nearest-neighbour search. *[impl]*
- Dragon checkpoints: `facebook/dragon-plus-query-encoder` / `facebook/dragon-plus-context-encoder`. Mean pooling (masked mean when batching), no L2 normalisation, max length 512 with truncation. *[impl]*
- Entity names and predicates in GED costs are encoded with the query encoder. *[impl]*
- Query-side entity extraction: the backend's default decoding is used (a seed may be set); output is parsed with `\*\*(.*?)\*\*`. *[impl]* The input is the question stem only, as in the example of §3.3, and the prompt content follows §3.3; see "Points the paper leaves open" below.
- Sub-query template quoting: single quotes (`Explain 'X' in terms …`). Order: template sub-queries first, original query (the stem, §3.3) last. The query graph uses the stem. *[impl]*
- Pool ordering: query order, then rank within each query; duplicates keep their first position. *[impl]*
- Query-graph predicate edges: a triple-extraction system prompt (`prompts.py`, temperature 0) is applied to the stem and to each template sub-query. Only triples whose subject and object are both V_q strings are kept. *[impl]*
- Query-graph co-occurrence edges: a case-insensitive substring match within the same text; edges are directed by order of first occurrence and labelled `co-occurs with`; each pair gets at most one such edge. *[impl]*
- Edge costs: insertion and deletion cost 1; substitution costs 1 − cos(Dragon(predicate)), which is 0 for identical predicates. Costs are not clipped. *[impl]*
- Assignment solver: `scipy.optimize.linear_sum_assignment`, which reaches the same optimum as the Hungarian algorithm; among equal-cost assignments, which one is returned depends on the solver. *[impl]*
- Edge edit costs under the node assignment: for each ordered node pair, the parallel edges of G_q and of G_p between the mapped nodes are matched by a minimum-cost assignment; edges whose end node is deleted or inserted are deleted or inserted. *[impl]*
- Empty query graph (no entities extracted, n = 0): only the original query is retrieved, and d(p) = |V_p| + |E_p| by Eq. 1, so passages with smaller graphs rank first. No special case is added. *[impl]*
- Eq. 2 score clamped to [0, 1]. *[impl]*
- Ties in d(p) keep the pool order. *[impl]*
- Generator chat format: one system message and one user message (`prompts.py`); evidence is numbered as `1. …\n2. …`; `max_tokens` is not set; there is no extra system prompt. The paper's generators are called through an OpenAI-compatible chat-completions endpoint. *[impl]*
- Answer parsing: the generator is asked to output only the option letter. Its output is stripped and four rules are tried in order: (1) the whole output is one letter A–D (either case), optionally in parentheses or brackets and followed by `.` or `:`; (2) the output starts with an option label, i.e. an upper-case A–D in parentheses or brackets or directly followed by `.`, `)`, `]` or `:`, and then whitespace or the end (`B. Aspirin`, `(B) Aspirin`; not `A patient ...`, `A vs B`, `A-B`); (3) an explicit answer phrase (`answer is X`, `answer is: X`, `answer: X`, `answer would be X`, `answer will be X`, `answer should be X`, optionally with `option` before the letter, and `option X`; phrase words in any case, letter upper case) names a single letter; (4) exactly one distinct upper-case A–D occurs as a standalone token, not counting a sentence-initial article `A` followed by a lower-case word. An output that starts with a list of letters (`A or B`, `A vs B`, `A/B`), a phrase letter that starts a list (`answer: B or C`), an option label that disagrees with an answer phrase, and any output with conflicting letters yield no answer. Lower-case letters after a phrase (`The answer is c`) and full-width letters are not accepted. An unparsable output counts as incorrect and is counted (`answer_parsing.py`). *[impl]*
- MedQA source file: MIRAGE `benchmark.json`, `medqa` entry. *[impl]*
- Depth of `deeper_rag` and `ged_only`: (n+1)·k per question, i.e. the pool size of the full pipeline before deduplication. *[impl]*
- Ordering of `entity_retrieval` (no re-ranking): by dense distance, using the smallest distance across sub-queries, with ties kept in pool order. *[impl]*

### Points the paper leaves open

The points below are not small unspecified details: the paper either does not print the text the method depends on, or does not fully define a step. For each, the implementation's behaviour is stated.

- **Query-side entity prompt.** §3.3 and Algorithm 2 line 1 describe what the prompt does: it asks for entities in classes such as diseases, symptoms, drugs, genes, anatomical structures and clinical procedures, and filters out generic terms such as "patient" or "children" as noise. The paper does not print the prompt text. `QUERY_ENTITY_PROMPT` in `prompts.py` follows this description: it asks for entities in classes *such as* these six (an open list, as in the paper), tells the model to filter out generic terms such as 'patient' or 'children', and gives one example whose output contains no generic term. Filtering is done by the prompt only; no post-processing list is applied, as the paper describes the filter as part of the prompt.
- **Query-graph triple prompt.** §3.3 (Algorithm 2 line 3) says the query graph uses explicit predicates extracted from the sub-queries, but the paper does not print the prompt used for this. `QUERY_TRIPLE_SYSTEM_PROMPT` in `prompts.py` is the implementation's choice.
- **Passage-side three-stage prompts.** §3.2 describes the three stages (entities → relations for each entity pair → evidence check) and the discard rules, but does not print the prompt texts. The texts in `prompts.py` follow §3.2.
- **Bipartite cost matrix.** The paper cites Riesen and Bunke [23], whose formulation adds an estimate of each node's local edge-assignment cost to the matrix. Fig. 2 draws the matrix with node costs only (1 − sim; unit cost in the ε row and column) and states that edge costs follow the node assignment. The implementation follows Fig. 2.
- **`deeper_rag` (Table 3, row 2).** §4.4 says this row retrieves more deeply for the original query to keep the pool size comparable, but does not say how the deeper pool is cut to the k passages given to the generator. The implementation orders the deeper pool by dense distance and keeps the top k.
- **PubMed corpus.** §3.2 describes the corpus as sentence-level passages from PubMed abstracts (the paper's corpus A, 93,228 passages) but does not list its records or name the sentence splitter. This repository provides an executable path through a demo source: the abstracts of one MedRAG-format PubMed chunk file, listed in `data/demo_pubmed_pmids.txt` with per-record digests in `data/demo_pubmed_source.json`, ways to obtain them in section 2, and the splitter of `src/ecrkg/data/sentences.py`.

## 8. License and citation

If you use this code, please cite:

C.-J. Chang, C.-R. Wei, and W.-P. Lee, "ECR-KG: Entity-Centric Retrieval with Knowledge-Graph Structural Re-ranking for Biomedical Question Answering," manuscript under review, 2026. The citation will be updated when the article is published.

```bibtex
@unpublished{chang2026ecrkg,
  author = {Chang, Che-Jui and Wei, Cheng-Ru and Lee, Wei-Po},
  title  = {ECR-KG: Entity-Centric Retrieval with Knowledge-Graph Structural Re-ranking for Biomedical Question Answering},
  note   = {Manuscript under review},
  year   = {2026}
}
```

The method extends an earlier conference paper:

C.-J. Chang, C.-R. Wei, and W.-P. Lee, "Entity-Centric Retrieval-Augmented Generation with Knowledge-Graph Re-ranking for Biomedical Question Answering," in *Proceedings of the Pacific Asia Conference on Information Systems (PACIS 2026)*, 2026.

```bibtex
@inproceedings{chang2026ecrkgpacis,
  author    = {Chang, Che-Jui and Wei, Cheng-Ru and Lee, Wei-Po},
  title     = {Entity-Centric Retrieval-Augmented Generation with Knowledge-Graph Re-ranking for Biomedical Question Answering},
  booktitle = {Proceedings of the Pacific Asia Conference on Information Systems (PACIS 2026)},
  year      = {2026}
}
```

Code: MIT (see `LICENSE`). Data and models have their own licenses (see `DATA_LICENSES.md`). Citation metadata: `CITATION.cff`.

The benchmark file comes from MIRAGE, and the demo PubMed source abstracts are identified by a MedRAG-format PubMed chunk file. MIRAGE and MedRAG ask to be cited: G. Xiong, Q. Jin, Z. Lu, A. Zhang, "Benchmarking Retrieval-Augmented Generation for Medicine," Findings of ACL 2024.

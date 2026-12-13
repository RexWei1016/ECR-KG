import json

from ecrkg.extraction.json_utils import extract_json
from ecrkg.extraction.passage_triples import PassageTripleExtractor
from ecrkg.extraction.query_entities import QueryEntityExtractor, build_entity_prompt, parse_entities
from ecrkg.extraction.query_triples import QueryTripleExtractor
from ecrkg.prompts import QUERY_ENTITY_PROMPT, QUERY_TRIPLE_SYSTEM_PROMPT

from conftest import FakeLLM

# Golden copy of the query-side entity prompt (Paper §3.3; Algorithm 2 line 1).
GOLDEN_ENTITY_PROMPT = (
    "System:\n"
    "Extract the relevant medical entities from the text below. Extract entities in classes such as "
    "diseases, symptoms, drugs, genes, anatomical structures and clinical procedures. Filter out "
    "generic terms such as 'patient' or 'children' as noise; do not extract them. The extracted "
    "entities should be specific and useful for understanding the medical context. Mark each entity "
    "in bold, as in the example.\n"
    "\n"
    "Example Input: 'Children with cystic fibrosis carry mutations in the CFTR gene and often present "
    "with chronic cough. In such a patient, is dornase alfa given by nebulizer before or after chest "
    "physiotherapy to clear the airways?'\n"
    "\n"
    "Expected Output: **Cystic fibrosis**, **CFTR**, **Chronic cough**, **Dornase alfa**, "
    "**Nebulizer**, **Chest physiotherapy**, **Airways**\n"
    "\n"
    "User:\n"
    "Below is the text:\n"
    "{question}\n"
    "\n"
    "Answer:"
)


def test_entity_prompt_golden():
    assert QUERY_ENTITY_PROMPT == GOLDEN_ENTITY_PROMPT
    p = build_entity_prompt("Which drug treats gout?")
    assert "Below is the text:\nWhich drug treats gout?\n" in p
    assert "{question}" not in p


def test_entity_prompt_follows_paper_section_3_3():
    # Paper §3.3: classes such as diseases, symptoms, drugs, genes, anatomical
    # structures and clinical procedures (an open list); generic terms such as
    # "patient" or "children" are filtered out by the prompt.
    head = QUERY_ENTITY_PROMPT.split("Example Input:", 1)[0]
    assert "classes such as" in head
    for cls in ("diseases", "symptoms", "drugs", "genes", "anatomical structures", "clinical procedures"):
        assert cls in head
    assert "'patient'" in head and "'children'" in head
    # the few-shot output names no generic term and parses with the bold regex
    example_out = QUERY_ENTITY_PROMPT.split("Expected Output:", 1)[1].split("\n", 1)[0]
    names = [n.lower() for n in parse_entities(example_out)]
    assert names == [
        "cystic fibrosis", "cftr", "chronic cough", "dornase alfa", "nebulizer", "chest physiotherapy", "airways"
    ]
    assert "patient" not in names and "children" not in names


def test_triple_system_prompt_parts():
    s = QUERY_TRIPLE_SYSTEM_PROMPT
    assert s.startswith("Extract all proper nouns relevant to the medical domain and the relations between them")
    assert s == s.strip() and "\n " not in s.split("Correct:", 1)[0]  # no stray indentation
    assert 'Human: "Is dornase alfa given before chest physiotherapy in cystic fibrosis?"' in s
    assert "Correct:\n{\n  \"triples\": [" in s
    assert "Wrong:" in s and "None mentioned in the question" in s


def test_parse_entities_dedup_and_order():
    assert parse_entities("**Ventilator**, **Endotracheal tube**, ** Ventilator **, **Ventilator**") == [
        "Ventilator",
        "Endotracheal tube",
    ]
    assert parse_entities("no entities here") == []
    assert parse_entities("****") == []


def test_query_entity_extractor_options_default_none():
    llm = FakeLLM([("Below is the text", "**Gout**, **Allopurinol**")])
    out = QueryEntityExtractor(llm, {}).extract("stem")
    assert out["entities"] == ["Gout", "Allopurinol"]
    assert llm.options == [None]


def test_extract_json():
    assert extract_json('noise {"a": {"b": 1}} tail') == {"a": {"b": 1}}
    assert extract_json("no json") is None
    assert extract_json("{bad json}") is None


PASSAGE = "Allopurinol   reduces serum urate in patients with gout. Colchicine is used for flares."


def _stage_llm(stage1, stage2, stage3):
    return FakeLLM(
        [
            ("Extract the biomedical entities", stage1),
            ("Entity pairs: [", stage2),
            ("copy the exact span", stage3),
        ]
    )


def test_passage_three_stage_filters():
    s1 = json.dumps({"entities": [
        {"name": "Allopurinol", "class": "Drug or Treatment"},
        {"name": "gout", "class": "disease"},
        {"name": "serum urate", "class": "Test or Procedure"},
        {"name": "patients", "class": "Person"},
        {"name": "Colchicine", "class": "Drug or Treatment"},
    ]})
    s2 = json.dumps({"triples": [
        {"subject": "Allopurinol", "predicate": "reduces", "object": "serum urate"},
        {"subject": "Allopurinol", "predicate": "treats", "object": "gout"},
        {"subject": "Colchicine", "predicate": "treats", "object": "gout"},
        {"subject": "Colchicine", "predicate": "affects", "object": "patients"},   # endpoint not in V_p: dropped
        {"subject": "gout", "predicate": "is", "object": "gout"},                  # not a pair of distinct entities
    ]})
    s3 = json.dumps({"triples": [
        {"subject": "Allopurinol", "predicate": "reduces", "object": "serum urate",
         "evidence": "Allopurinol reduces serum urate"},                       # whitespace-only difference: kept
        {"subject": "Allopurinol", "predicate": "treats", "object": "gout", "evidence": None},  # null: dropped
        {"subject": "Colchicine", "predicate": "treats", "object": "gout",
         "evidence": "Colchicine treats gout"},                                  # not a substring: dropped
    ]})
    ex = PassageTripleExtractor(_stage_llm(s1, s2, s3))
    kg = ex.extract(PASSAGE)
    names = [e["name"] for e in kg.entities]
    assert names == ["Allopurinol", "gout", "serum urate", "Colchicine"]  # 'Person' class dropped
    assert kg.entities[1]["class"] == "Disease"
    assert len(kg.triples) == 1 and kg.triples[0]["predicate"] == "reduces"
    assert kg.triples[0]["evidence"] == "Allopurinol reduces serum urate"
    assert ex.stats.entities_dropped_class == 1
    assert ex.stats.triples_dropped_evidence == 2
    assert ex.stats.triples_dropped_endpoint == 2
    assert ex.llm.options[0] == {"temperature": 0}


def test_stage2_prompt_lists_every_entity_pair():
    s1 = json.dumps({"entities": [{"name": n, "class": "Disease"} for n in ("a", "b", "c")]})
    llm = _stage_llm(s1, json.dumps({"triples": []}), "")
    PassageTripleExtractor(llm).extract("a b c")
    stage2 = llm.prompts[1]
    pairs = json.loads(stage2.split("Entity pairs: ", 1)[1].split("\nPassage:", 1)[0])
    assert pairs == [["a", "b"], ["a", "c"], ["b", "c"]]
    # either direction of a listed pair is accepted
    ex = PassageTripleExtractor(_stage_llm(
        s1,
        json.dumps({"triples": [{"subject": "c", "predicate": "causes", "object": "a"}]}),
        json.dumps({"triples": [{"subject": "c", "predicate": "causes", "object": "a", "evidence": "a b c"}]}),
    ))
    assert ex.extract("a b c").triples == [{"subject": "c", "predicate": "causes", "object": "a", "evidence": "a b c"}]


def test_single_entity_has_no_pairs_and_skips_stage_2():
    llm = _stage_llm(json.dumps({"entities": [{"name": "gout", "class": "Disease"}]}), "x", "y")
    kg = PassageTripleExtractor(llm).extract(PASSAGE)
    assert [e["name"] for e in kg.entities] == ["gout"] and kg.triples == []
    assert len(llm.prompts) == 1


def test_stage3_only_validates_stage2_triples():
    # Algorithm 1 line 6: T <- ValidateEvidence(p, T). Stage 3 cannot add a
    # triple or change a stage-2 predicate.
    passage = "Aspirin inhibits COX-1 and may cause gastric ulcer."
    s1 = json.dumps({"entities": [
        {"name": "Aspirin", "class": "Drug or Treatment"},
        {"name": "COX-1", "class": "Gene or Protein"},
        {"name": "gastric ulcer", "class": "Disease"},
    ]})
    s2 = json.dumps({"triples": [{"subject": "Aspirin", "predicate": "inhibits", "object": "COX-1"}]})
    s3 = json.dumps({"triples": [
        {"subject": "Aspirin", "predicate": "activates", "object": "COX-1", "evidence": "Aspirin inhibits COX-1"},
        {"subject": "Aspirin", "predicate": "causes", "object": "gastric ulcer", "evidence": "may cause gastric ulcer"},
    ]})
    ex = PassageTripleExtractor(_stage_llm(s1, s2, s3))
    kg = ex.extract(passage)
    assert kg.triples == []                      # 'inhibits' got no evidence; the two others are not in T
    assert ex.stats.triples_dropped_not_in_stage2 == 2
    assert ex.stats.triples_dropped_evidence == 1
    s3_ok = json.dumps({"triples": [
        {"subject": " Aspirin", "predicate": "inhibits ", "object": "COX-1", "evidence": "Aspirin inhibits COX-1"},
        {"subject": "Aspirin", "predicate": "causes", "object": "gastric ulcer", "evidence": "may cause gastric ulcer"},
    ]})
    ex2 = PassageTripleExtractor(_stage_llm(s1, s2, s3_ok))
    assert ex2.extract(passage).triples == [
        {"subject": "Aspirin", "predicate": "inhibits", "object": "COX-1", "evidence": "Aspirin inhibits COX-1"}
    ]


def test_passage_parse_failure_counted():
    # stage 1 failure: empty graph
    ex = PassageTripleExtractor(_stage_llm("not json", "", ""))
    kg = ex.extract(PASSAGE)
    assert kg.entities == [] and kg.triples == []
    assert ex.stats.errors == 1
    two = json.dumps({"entities": [{"name": "gout", "class": "Disease"}, {"name": "Colchicine", "class": "Drug or Treatment"}]})
    # stage 2 failure: V_p kept as isolated nodes, no edges (Algorithm 1 line 8)
    ex2 = PassageTripleExtractor(_stage_llm(two, "garbage", ""))
    kg2 = ex2.extract(PASSAGE)
    assert [e["name"] for e in kg2.entities] == ["gout", "Colchicine"] and kg2.triples == [] and ex2.stats.errors == 1
    # stage 3 failure: same
    s2 = json.dumps({"triples": [{"subject": "Colchicine", "predicate": "treats", "object": "gout"}]})
    ex3 = PassageTripleExtractor(_stage_llm(two, s2, "garbage"))
    kg3 = ex3.extract(PASSAGE)
    assert len(kg3.entities) == 2 and kg3.triples == [] and ex3.stats.errors == 1


def test_passage_no_entities_skips_later_stages():
    llm = _stage_llm(json.dumps({"entities": []}), "x", "y")
    kg = PassageTripleExtractor(llm).extract(PASSAGE)
    assert kg.entities == [] and len(llm.prompts) == 1


def test_query_triple_extractor_chat_format():
    llm = FakeLLM([("Extract all proper nouns", '{"triples": [{"subject": "A", "predicate": "treats", "object": "B"}]}')])
    qt = QueryTripleExtractor(llm)
    assert qt("text") == [{"subject": "A", "predicate": "treats", "object": "B"}]
    assert llm.messages[0][0] == {"role": "system", "content": QUERY_TRIPLE_SYSTEM_PROMPT}
    assert llm.messages[0][1] == {"role": "user", "content": "text"}
    assert llm.options == [{"temperature": 0}]
    bad = QueryTripleExtractor(FakeLLM(default="nope"))
    assert bad("t") == [] and bad.parse_failures == 1

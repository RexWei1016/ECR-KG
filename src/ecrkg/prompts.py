"""All prompt texts used by ECR-KG.

* QUERY_ENTITY_PROMPT -- query-side entity extraction (Paper §3.3; Algorithm 2
  line 1). Following §3.3, the prompt asks for entities in classes such as
  diseases, symptoms, drugs, genes, anatomical structures and clinical
  procedures, and tells the model to filter out generic terms such as
  "patient" or "children" as noise. The filtering is done by the prompt only;
  no post-processing list is applied. Entities are returned in bold
  (``**X**``) and parsed with ``\\*\\*(.*?)\\*\\*``.
* QUERY_TRIPLE_SYSTEM_PROMPT -- system prompt for the explicit predicates of
  the query graph (Paper §3.3, Algorithm 2 line 3). The paper does not print
  this prompt; its text is the implementation's choice.
* STAGE1_ENTITIES / STAGE2_RELATIONS / STAGE3_EVIDENCE -- the three-stage
  passage-side extraction prompts (Paper §3.2, Algorithm 1 lines 4-6). They
  follow the three stages described in §3.2 (stage 2 lists the entity pairs
  to be probed; stage 3 returns the stage-2 triples with evidence).
* GENERATOR_SYSTEM / GENERATOR_USER -- the answer-generation chat format
  (Paper §4.2: one shared prompt, option letter only). The exact wording is
  the implementation's choice.

Placeholders are filled with ``str.replace`` (not ``str.format``) because the
prompts contain literal JSON braces.
"""

from __future__ import annotations

import re


# --------------------------------------------------------------------------
# Query-side entity extraction (Paper §3.3; Algorithm 2 line 1).
# Entity classes and the generic-term filter follow §3.3.
# --------------------------------------------------------------------------
QUERY_ENTITY_PROMPT = (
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

# Sub-query template (Paper §3.3; Algorithm 2 line 2). Quoting the entity with
# single quotes is not specified by the paper (implementation choice).
SUBQUERY_TEMPLATE = "Explain '{entity}' in terms of application in biomedical domain."


# --------------------------------------------------------------------------
# Query-graph predicate extraction (Paper §3.3; Algorithm 2 line 3).
# The paper does not print this prompt (implementation choice).
# --------------------------------------------------------------------------
QUERY_TRIPLE_SYSTEM_PROMPT = (
    "Extract all proper nouns relevant to the medical domain and the relations between them "
    "from the human text. Use only entities that appear in the text; do not add entities that "
    "the text does not mention.\n"
    "Return the results in JSON format with the following structure and no additional information.\n"
    'The JSON answer must be completely enclosed within a single pair of curly braces ("{" and "}").\n'
    "Example:\n"
    'Human: "Is dornase alfa given before chest physiotherapy in cystic fibrosis?"\n'
    "Correct:\n"
    "{\n"
    '  "triples": [\n'
    "    {\n"
    '      "subject": "Dornase Alfa",\n'
    '      "predicate": "is given before",\n'
    '      "object": "Chest Physiotherapy"\n'
    "    }\n"
    "  ]\n"
    "}\n"
    "Wrong:\n"
    "{\n"
    '  "triples": [\n'
    "    {\n"
    '      "subject": "Lung Transplantation",\n'
    '      "predicate": "is related to",\n'
    '      "object": "None mentioned in the question"\n'
    "    }\n"
    "  ]\n"
    "}"
)

# --------------------------------------------------------------------------
# Passage-side three-stage extraction (Paper §3.2; Algorithm 1 lines 4-6).
# The stages follow §3.2; the paper does not print the prompt texts.
# --------------------------------------------------------------------------
ENTITY_CLASSES = (
    "Disease",
    "Symptom or Sign",
    "Drug or Treatment",
    "Gene or Protein",
    "Anatomical Structure",
    "Test or Procedure",
)

STAGE1_ENTITIES = (
    "Extract the biomedical entities mentioned in the passage below. Extract only "
    "entities of these six classes: Disease; Symptom or Sign; Drug or Treatment; "
    "Gene or Protein; Anatomical Structure; Test or Procedure. Do not extract people, "
    "times, quantities or other terms that are not biomedical entities. Copy each "
    "entity exactly as it is written in the passage. Return JSON only, completely "
    'enclosed within a single pair of curly braces: {"entities": [{"name": "...", '
    '"class": "..."}]}\nPassage:\n{passage}'
)

STAGE2_RELATIONS = (
    "Extract the relations between the medical entities of each entity pair "
    "listed below, only as stated in the passage text. "
    "For each pair, give the predicate that the passage states between the two "
    "entities, with subject and object in the direction stated in the passage. Use "
    "the verb phrase of the passage as the predicate (for example 'treats', 'causes', "
    "'is associated with', 'inhibits', 'is a risk factor for'). Use only the two "
    "entities of a listed pair as subject and object. If the passage states no "
    "relation for a pair, give no triple for that pair. Return the results in JSON "
    "format with the following structure without any additional information. The "
    "JSON answer must be completely enclosed within a single pair of curly braces "
    '("{" and "}"). '
    '{"triples": [{"subject": "...", "predicate": "...", "object": "..."}]}\n'
    "Entity pairs: {pair_list}\nPassage:\n{passage}"
)

STAGE3_EVIDENCE = (
    "For each triple below, copy the exact span of the passage that states this "
    "relation. If the passage does not state the relation, set evidence to null. "
    "Return every triple with its subject, predicate and object unchanged. "
    "Return JSON only, completely enclosed within a single pair of curly braces: "
    '{"triples": [{"subject": "...", "predicate": "...", "object": "...", '
    '"evidence": "..."}]}\nTriples: {triples_json}\nPassage:\n{passage}'
)


# --------------------------------------------------------------------------
# Answer generation (Paper §4.2; Algorithm 2 line 14).
# Exact wording not specified by the paper (implementation choice).
# --------------------------------------------------------------------------
GENERATOR_SYSTEM = "Output only the option letter of the answer to the question below.\nExample: A"

GENERATOR_USER = (
    "Here is the question: {question_with_options}\n"
    "Below are the paragraphs for reference:\n\n"
    "{numbered_passages}\n"
)


def fill(template: str, **values: str) -> str:
    """Fill ``{name}`` placeholders in one pass; other braces are left alone.

    A single regex pass is used so that text inserted for one placeholder is
    never re-scanned for another placeholder.
    """
    pattern = re.compile(r"\{(" + "|".join(re.escape(k) for k in values) + r")\}")
    return pattern.sub(lambda m: values[m.group(1)], template)

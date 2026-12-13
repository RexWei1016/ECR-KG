import math

import pytest

from ecrkg.answer_parsing import parse_answer, parse_answer_with_rule
from ecrkg.evaluate import accuracy, is_correct
from ecrkg.generate import build_messages
from ecrkg.llm.openai_compat import OpenAICompatChat


def test_messages_golden():
    msgs = build_messages("Q?\n(A) a (B) b (C) c (D) d", ["first passage", "second passage"])
    assert msgs == [
        {"role": "system", "content": "Output only the option letter of the answer to the question below.\nExample: A"},
        {
            "role": "user",
            "content": "Here is the question: Q?\n(A) a (B) b (C) c (D) d\n"
            "Below are the paragraphs for reference:\n\n"
            "1. first passage\n2. second passage\n",
        },
    ]


def test_evidence_has_no_scores_or_tuples():
    user = build_messages("Q", ["alpha", "beta"])[1]["content"]
    assert "('" not in user and "0.9" not in user and "Document(" not in user


def test_generators_differ_only_by_model():
    bodies = []
    for model in ("m1", "m2", "m3"):
        c = OpenAICompatChat("http://example.invalid/v1", "", model, 0.0)
        bodies.append(c.request_body(build_messages("Q", ["p"])))
    assert all(b["temperature"] == 0.0 for b in bodies)
    stripped = [{k: v for k, v in b.items() if k != "model"} for b in bodies]
    assert stripped[0] == stripped[1] == stripped[2]
    assert "max_tokens" not in bodies[0]
    with pytest.raises(ValueError):
        OpenAICompatChat("", "", "", 0.0)


@pytest.mark.parametrize(
    "text,expected,rule",
    [
        # 1. whole output is one letter (brackets, period, colon allowed)
        ("B", "B", "whole"),
        ("  b  ", "B", "whole"),
        ("(C)", "C", "whole"),
        ("[D].", "D", "whole"),
        ("A:", "A", "whole"),
        # 2. leading option label: bracketed, or followed by . ) ] : and whitespace/end
        ("B. Aspirin", "B", "leading"),
        ("[B] Aspirin", "B", "leading"),
        ("B. The answer is B", "B", "leading"),
        ("(C) because of X", "C", "leading"),
        ("D) Heparin", "D", "leading"),
        ("A: 42", "A", "leading"),
        # 3. explicit answer phrase
        ("The answer is B.", "B", "phrase"),
        ("Answer: C", "C", "phrase"),
        ("I think the correct answer would be (D)", "D", "phrase"),
        ("The answer is: A", "A", "phrase"),
        ("I pick option C now", "C", "phrase"),
        ("The answer is B; option B fits best", "B", "phrase"),
        ("The answer should be C", "C", "phrase"),
        ("The answer will be A", "A", "phrase"),
        ("answer is:B", "B", "phrase"),
        ("The answer is option D", "D", "phrase"),
        ("A diagnosis of gout is probable; answer: C", "C", "phrase"),
        ("D is wrong; the answer is A", "A", "phrase"),
        # 4. unique standalone letter
        ("I would go with C here", "C", "unique"),
        ("so it must be D!", "D", "unique"),
        ("B - Aspirin", "B", "unique"),
        ("A patient with gout. I pick C", "C", "unique"),
    ],
)
def test_parsing_rules_positive(text, expected, rule):
    assert parse_answer_with_rule(text) == (expected, rule)
    assert parse_answer(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",                                   # empty
        "no idea",                            # no letter at all
        "5",                                  # digits are not mapped
        "E",                                  # rule 1: letter outside A-D
        "BB",                                 # rule 1/2: letter followed by a letter
        "A or B",                             # leading list of letters
        "B and C",
        "A/B",
        "C, D",
        "the answer is a drug",               # rule 3: lower-case 'a' is not an option letter
        "The answer is B, but option C is also possible",  # rule 3: conflicting letters
        "Either A is right or C is right",    # rule 4: two distinct letters
        "Both B and D seem plausible",
        "Biotin deficiency",                  # letters inside words do not count
        "A vs B",                             # rule 2: a letter followed by a space is not a label
        "A-B",
        "A)B",
        "A patient with gout",                # rule 4: sentence-initial article "A" is not counted
        "A. The answer is C",                 # rule 2 label conflicts with an answer phrase
        "Answer: B or C",                     # rule 3: phrase letter starts a list
        "The answer is c",                    # rule 3: lower-case letter after a phrase
        "Option b",
        "\uff21",                             # full-width letters are not option letters
    ],
)
def test_parsing_rules_negative(text):
    assert parse_answer(text) is None
    assert parse_answer_with_rule(text) == (None, None)


def test_rule_order():
    # rule 1 beats everything; rule 2 applies when no answer phrase names another letter
    assert parse_answer_with_rule("(B)") == ("B", "whole")
    assert parse_answer_with_rule("C. The answer is not D") == ("C", "leading")
    # a sentence starting with the article "A" does not hide a later answer phrase
    assert parse_answer_with_rule("A diagnosis of gout; the answer is C") == ("C", "phrase")
    assert parse_answer("I think D is wrong, the answer is A") == parse_answer("D is wrong; the answer is A") == "A"
    # rule 3 beats rule 4 when other letters are mentioned
    assert parse_answer_with_rule("Not A; the answer is C") == ("C", "phrase")
    # rule 2 needs an upper-case letter ("a" is the English article)
    assert parse_answer_with_rule("a drug of choice is B") == ("B", "unique")


def test_unparsable_is_none_and_wrong():
    assert parse_answer(None) is None
    assert is_correct(None, "A") is False
    assert is_correct(parse_answer("The answer is B."), "B") is True


def test_accuracy_and_standard_error():
    recs = [
        {"correct": True, "pred": "A"},
        {"correct": False, "pred": "B"},
        {"correct": False, "pred": None},
        {"correct": True, "pred": "C"},
    ]
    m = accuracy(recs)
    assert m["n"] == 4 and m["correct"] == 2 and m["unparsed"] == 1
    assert m["acc"] == 0.5
    assert m["se"] == pytest.approx(math.sqrt(0.5 * 0.5 / 4))
    assert accuracy([])["acc"] == 0.0

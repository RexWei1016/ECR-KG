"""Answer generation (Paper §4.2; Algorithm 2, line 14).

All methods and all three generators use the same chat format (Paper §4.2:
one shared prompt; exact wording is an implementation choice) and the same
decoding setting (temperature 0, i.e.
sampling off). The evidence block contains passage texts only.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from .llm.base import ChatLLM
from .prompts import GENERATOR_SYSTEM, GENERATOR_USER, fill


def number_passages(passages: Sequence[str]) -> str:
    """``"1. passage\\n2. passage"`` (evidence format; implementation choice)."""
    return "\n".join(f"{i + 1}. {p}" for i, p in enumerate(passages))


def build_messages(question_with_options: str, passages: Sequence[str]) -> List[Dict[str, str]]:
    """Generator input: question stem, four options and top-k evidence."""
    user = fill(
        GENERATOR_USER,
        question_with_options=question_with_options,
        numbered_passages=number_passages(passages),
    )
    return [{"role": "system", "content": GENERATOR_SYSTEM}, {"role": "user", "content": user}]


def generate_answer(generator: ChatLLM, question_with_options: str, passages: Sequence[str]) -> str:
    """``a <- M_gen.Answer(q, Topk)`` -- Algorithm 2, line 14 (raw output)."""
    return generator.chat(build_messages(question_with_options, passages))

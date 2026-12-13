"""JSON extraction from LLM output (not specified by the paper; implementation choice)."""

from __future__ import annotations

import json
from typing import Any, Optional


def extract_json(raw: str) -> Optional[Any]:
    """Parse the text between the first ``{`` and the last ``}``.

    Returns ``None`` if there is no such span or it is not valid JSON.
    """
    if not isinstance(raw, str):
        return None
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        return json.loads(raw[start : end + 1])
    except (json.JSONDecodeError, ValueError):
        return None

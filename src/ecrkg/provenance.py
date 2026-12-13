"""Run provenance (git commit, time, settings) with secret redaction."""

from __future__ import annotations

import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

REDACTED = "***REDACTED***"

_SECRET_KEY_HINTS = ("key", "token", "secret", "password", "authorization")
_PATTERNS = [
    re.compile(r"(--(?:api[-_]key|token|secret)[= ])\S+", re.IGNORECASE),
    re.compile(r"(Bearer\s+)\S+", re.IGNORECASE),
    re.compile(r"()\bsk-[A-Za-z0-9_\-]{4,}"),
    re.compile(r"()\bhf_[A-Za-z0-9]{4,}"),
]


def redact_text(text: str) -> str:
    for pat in _PATTERNS:
        text = pat.sub(lambda m: m.group(1) + REDACTED, text)
    return text


def redact(obj: Any) -> Any:
    """Redact secrets in strings and values of secret-looking keys, recursively."""
    if isinstance(obj, Mapping):
        out = {}
        for k, v in obj.items():
            if any(h in str(k).lower() for h in _SECRET_KEY_HINTS) and v not in (None, ""):
                out[k] = REDACTED
            else:
                out[k] = redact(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [redact(v) for v in obj]
    if isinstance(obj, str):
        return redact_text(obj)
    return obj


def git_commit(repo_dir: Optional[Path] = None) -> str:
    repo_dir = repo_dir or Path(__file__).resolve().parents[2]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


_SECRET_FLAGS = ("--api-key", "--api_key", "--token", "--secret")


def redact_argv(argv: list) -> list:
    """Redact values of secret flags given as separate tokens or as ``--flag=value``."""
    out = []
    hide_next = False
    for a in (str(x) for x in argv):
        if hide_next:
            out.append(REDACTED)
            hide_next = False
            continue
        if a.lower() in _SECRET_FLAGS:
            hide_next = True
        out.append(redact_text(a))
    return out


def provenance(settings: Mapping[str, Any], argv: Optional[list] = None) -> Dict[str, Any]:
    return {
        "git_commit": git_commit(),
        "time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": sys.version.split()[0],
        "argv": redact_argv(list(argv if argv is not None else sys.argv)),
        "settings": redact(dict(settings)),
    }

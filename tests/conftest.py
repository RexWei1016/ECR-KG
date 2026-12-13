"""Offline fakes: no test calls an LLM API or loads model weights."""

from __future__ import annotations

import hashlib
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pytest


class FakeEncoder:
    """Fixed string -> vector map; unknown strings get a deterministic hash vector."""

    def __init__(self, table: Optional[Dict[str, Sequence[float]]] = None, dim: int = 8):
        self.table = {k: np.asarray(v, dtype=np.float64) for k, v in (table or {}).items()}
        self.dim = len(next(iter(self.table.values()))) if self.table else dim
        self.calls: List[tuple] = []

    def vec(self, text: str) -> np.ndarray:
        if text in self.table:
            return self.table[text]
        h = hashlib.sha256(text.encode("utf-8")).digest()
        return np.frombuffer(h[: self.dim * 4], dtype=np.uint32).astype(np.float64) / 2**32 + 0.01

    def encode_fn(self, model_name: str, texts: Sequence[str]) -> np.ndarray:
        self.calls.append((model_name, list(texts)))
        return np.stack([self.vec(t) for t in texts]) if texts else np.zeros((0, self.dim))

    def embed_queries(self, texts):
        return self.encode_fn("query", texts)

    def embed_passages(self, texts):
        return self.encode_fn("passage", texts)

    def embed_terms(self, texts):
        return self.encode_fn("query", texts)


class FakeLLM:
    """Returns canned strings chosen by prompt prefix / substring; records prompts."""

    def __init__(self, rules: Optional[List[tuple]] = None, default: str = ""):
        self.rules = rules or []
        self.default = default
        self.prompts: List[str] = []
        self.messages: List[list] = []
        self.options: List[Optional[dict]] = []

    def _answer(self, text: str) -> str:
        for key, resp in self.rules:
            if key in text:
                return resp(text) if callable(resp) else resp
        return self.default

    def complete(self, prompt: str, options=None) -> str:
        self.prompts.append(prompt)
        self.options.append(options)
        return self._answer(prompt)

    def chat(self, messages, options=None) -> str:
        self.messages.append(messages)
        self.options.append(options)
        return self._answer("\n".join(m["content"] for m in messages))


@pytest.fixture
def fake_encoder():
    return FakeEncoder()


def chromadb_available() -> bool:
    try:
        import chromadb  # noqa: F401

        return True
    except Exception:
        return False

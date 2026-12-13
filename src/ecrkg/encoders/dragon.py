"""Dragon dense encoder (Paper §3.3, Fig. 1; shared by Algorithms 1 and 2).

Queries and sub-queries are encoded with the Dragon query encoder, passages
with the Dragon passage (context) encoder (Fig. 1). Entity names and
predicates used inside the GED costs are encoded with the query encoder
(not specified by the paper; implementation choice).

Pooling is the mean over token states (masked mean when batching; not
specified by the paper, implementation choice); vectors are not L2-normalised; inputs are truncated
to ``max_length`` tokens.

``encode_fn(model_name, texts) -> np.ndarray`` can be injected so that tests
never need torch or model weights.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

EncodeFn = Callable[[str, Sequence[str]], np.ndarray]


def masked_mean(last_hidden_state, attention_mask):
    """Mean over the non-padding tokens of each sequence.

    Equal to the unpadded per-sentence mean.
    Works for numpy arrays and torch tensors.
    """
    mask = attention_mask[..., None].astype(last_hidden_state.dtype) if isinstance(
        last_hidden_state, np.ndarray
    ) else attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(1)
    counts = mask.sum(1)
    if isinstance(counts, np.ndarray):
        counts = np.clip(counts, 1e-9, None)
    else:
        counts = counts.clamp(min=1e-9)
    return summed / counts


class _HFEncoder:
    """Lazy transformers encoder with masked mean pooling."""

    def __init__(self, model_name: str, max_length: int, device: Optional[str], batch_size: int):
        import torch  # noqa: F401  (lazy import)
        from transformers import AutoModel, AutoTokenizer

        self.torch = __import__("torch")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).eval()
        if device is None:
            device = "cuda" if self.torch.cuda.is_available() else "cpu"
        self.device = device
        self.model.to(device)
        self.max_length = max_length
        self.batch_size = batch_size

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        torch = self.torch
        outs = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            enc = self.tokenizer(
                batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
            ).to(self.device)
            with torch.no_grad():
                hidden = self.model(**enc).last_hidden_state
            pooled = masked_mean(hidden, enc["attention_mask"])
            outs.append(pooled.float().cpu().numpy())
        if not outs:
            return np.zeros((0, 0), dtype=np.float32)
        return np.concatenate(outs, axis=0)


class DragonEncoder:
    """Two-tower Dragon encoder with a cached term encoder for GED costs."""

    def __init__(
        self,
        query_model: str = "facebook/dragon-plus-query-encoder",
        passage_model: str = "facebook/dragon-plus-context-encoder",
        pooling: str = "mean",
        max_length: int = 512,
        device: Optional[str] = None,
        batch_size: int = 32,
        encode_fn: Optional[EncodeFn] = None,
    ):
        if pooling != "mean":
            raise ValueError("only mean pooling is supported")
        self.query_model = query_model
        self.passage_model = passage_model
        self.max_length = max_length
        self.device = device
        self.batch_size = batch_size
        self._encode_fn = encode_fn
        self._models: Dict[str, _HFEncoder] = {}
        self._term_cache: Dict[str, np.ndarray] = {}

    def _encode(self, model_name: str, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        if self._encode_fn is not None:
            return np.asarray(self._encode_fn(model_name, texts), dtype=np.float64)
        if model_name not in self._models:
            self._models[model_name] = _HFEncoder(model_name, self.max_length, self.device, self.batch_size)
        return np.asarray(self._models[model_name](texts), dtype=np.float64)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        """E(q') for (sub-)queries -- Algorithm 2, line 6."""
        return self._encode(self.query_model, texts)

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        """E(p) for passages -- Algorithm 1, line 9."""
        return self._encode(self.passage_model, texts)

    def embed_terms(self, texts: Sequence[str]) -> np.ndarray:
        """Vectors of entity names / predicates for GED costs (cached).

        Paper §3.4: sim is the cosine of Dragon encodings of entity names.
        """
        missing = [t for t in dict.fromkeys(texts) if t not in self._term_cache]
        if missing:
            vecs = self._encode(self.query_model, missing)
            for t, v in zip(missing, vecs):
                self._term_cache[t] = np.asarray(v, dtype=np.float64)
        if not texts:
            return np.zeros((0, 0))
        return np.stack([self._term_cache[t] for t in texts])

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

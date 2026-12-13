"""Ollama backend for the extractor M_ext (Paper §3.2-3.3: 4-bit LLaMA-3.1-8B).

The default model tag ``llama3.1:8b-instruct-q4_K_M`` is the 4-bit (GGUF
Q4_K_M) build of LLaMA-3.1-8B-Instruct, i.e. the model behind Ollama's default
``llama3.1`` tag. The host is read from
``OLLAMA_HOST`` (default ``http://localhost:11434``). Network errors, HTTP 429
and 5xx are retried a bounded number of times (``llm/http.py``).
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

from .base import Message
from .http import post_json


def _host(host: Optional[str]) -> str:
    h = host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
    if not h.startswith("http"):
        h = "http://" + h
    return h.rstrip("/")


class OllamaLLM:
    def __init__(self, model: str, host: Optional[str] = None, timeout: Optional[float] = None, max_retries: int = 3):
        self.model = model
        self.host = _host(host)
        self.timeout = timeout
        self.max_retries = max_retries

    def complete(self, prompt: str, options: Dict | None = None) -> str:
        """``/api/generate`` (non-streaming); ``options`` empty = model defaults."""
        payload = {"model": self.model, "prompt": prompt, "stream": False}
        if options:
            payload["options"] = dict(options)
        data = post_json(f"{self.host}/api/generate", payload, timeout=self.timeout, max_retries=self.max_retries)
        return data.get("response", "")

    def chat(self, messages: List[Message], options: Dict | None = None) -> str:
        """``/api/chat`` (non-streaming)."""
        payload = {"model": self.model, "messages": list(messages), "stream": False}
        if options:
            payload["options"] = dict(options)
        data = post_json(f"{self.host}/api/chat", payload, timeout=self.timeout, max_retries=self.max_retries)
        return (data.get("message") or {}).get("content", "")

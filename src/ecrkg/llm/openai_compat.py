"""OpenAI-compatible chat-completions client for the generator M_gen (Paper §4.2).

All three generators go through the same client; only the model id differs.
``base_url``, ``api_key`` and ``model`` come from the configuration, which
reads them from ``ECRKG_GEN_BASE_URL``, ``ECRKG_GEN_API_KEY`` and
``ECRKG_GEN_MODEL``. ``max_tokens`` is not set (endpoint default). Network
errors, HTTP 429 and 5xx are retried a bounded number of times
(``llm/http.py``); the request body is the same on every attempt.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .base import Message
from .http import post_json


class OpenAICompatChat:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        timeout: Optional[float] = None,
        max_retries: int = 3,
    ):
        if not base_url or not model:
            raise ValueError(
                "generator base_url and model must be set: export ECRKG_GEN_BASE_URL and ECRKG_GEN_MODEL "
                "(the code does not read .env files) or pass --set generator.base_url=... --set generator.model=... "
                "(see README, section 5)"
            )
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries

    def request_body(self, messages: List[Message]) -> Dict:
        """The exact JSON body sent to ``/chat/completions``."""
        return {"model": self.model, "messages": list(messages), "temperature": self.temperature}

    def chat(self, messages: List[Message], options: Dict | None = None) -> str:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = post_json(
            f"{self.base_url}/chat/completions",
            self.request_body(messages),
            headers=headers,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        return data["choices"][0]["message"]["content"] or ""

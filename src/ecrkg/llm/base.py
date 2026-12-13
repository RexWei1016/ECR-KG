"""Minimal LLM interfaces used by the extractor and the generator."""

from __future__ import annotations

from typing import Dict, List, Protocol, runtime_checkable

Message = Dict[str, str]


@runtime_checkable
class TextLLM(Protocol):
    """Single-prompt completion (used for entity / triple extraction)."""

    def complete(self, prompt: str, options: Dict | None = None) -> str: ...


@runtime_checkable
class ChatLLM(Protocol):
    """Chat completion over a list of ``{"role", "content"}`` messages."""

    def chat(self, messages: List[Message], options: Dict | None = None) -> str: ...

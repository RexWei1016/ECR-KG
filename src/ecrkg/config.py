"""Configuration loading.

One YAML file (``configs/default.yaml``) holds the paper's settings. A run may
override values with further YAML files and/or ``--set section.key=value``
pairs. ``${VAR}`` references are expanded from environment variables; nothing
in the code base hard-codes hosts, keys or paths.
"""

from __future__ import annotations

import copy
import os
import re
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import yaml

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass
class EncoderConfig:
    query_model: str = "facebook/dragon-plus-query-encoder"
    passage_model: str = "facebook/dragon-plus-context-encoder"
    pooling: str = "mean"
    max_length: int = 512
    device: Optional[str] = None
    batch_size: int = 32


@dataclass
class ExtractorConfig:
    backend: str = "ollama"
    ollama_model: str = "llama3.1:8b-instruct-q4_K_M"
    ollama_host: str = ""
    hf_model: str = "meta-llama/Llama-3.1-8B-Instruct"
    entity_options: Dict[str, Any] = field(default_factory=dict)
    triple_options: Dict[str, Any] = field(default_factory=lambda: {"temperature": 0})
    timeout_s: Optional[float] = None
    max_retries: int = 3


@dataclass
class IndexConfig:
    path: str = "indexes/chroma"
    collection: str = "ecrkg_corpus"
    space: str = "l2"


@dataclass
class GEDConfig:
    alpha: float = 0.2
    node_indel: float = 1.0
    edge_indel: float = 1.0


@dataclass
class GeneratorConfig:
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    temperature: float = 0.0
    timeout_s: Optional[float] = None
    max_retries: int = 3


@dataclass
class EvalConfig:
    k: List[int] = field(default_factory=lambda: [1, 5, 10])


@dataclass
class Config:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    extractor: ExtractorConfig = field(default_factory=ExtractorConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    ged: GEDConfig = field(default_factory=GEDConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> Dict[str, Any]:
        return _to_dict(self)


def _to_dict(obj: Any) -> Any:
    if is_dataclass(obj):
        return {f.name: _to_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return {k: _to_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_dict(v) for v in obj]
    return obj


def expand_env(value: Any, env: Optional[Mapping[str, str]] = None) -> Any:
    """Recursively replace ``${VAR}`` with the environment value ('' if unset)."""
    env = os.environ if env is None else env
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda m: env.get(m.group(1), ""), value)
    if isinstance(value, dict):
        return {k: expand_env(v, env) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_env(v, env) for v in value]
    return value


def deep_merge(base: Dict[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def parse_set_overrides(pairs: Iterable[str]) -> Dict[str, Any]:
    """Turn ``["ged.alpha=0.3", "eval.k=[1,5]"]`` into a nested dict.

    Values are parsed as YAML scalars/lists, so numbers and lists keep types.
    """
    out: Dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"override must look like section.key=value: {pair!r}")
        dotted, raw = pair.split("=", 1)
        value = yaml.safe_load(raw) if raw != "" else ""
        node = out
        parts = dotted.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return out


# Fields whose default is None: accepted types when a value is given.
_OPTIONAL_TYPES = {"device": (str, "a string"), "timeout_s": ((int, float), "a number")}


def _build(cls: Any, data: Mapping[str, Any], where: str) -> Any:
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"unknown config keys in {where}: {sorted(unknown)}")
    defaults = cls()
    kwargs = {}
    for name in known:
        if name not in data:
            continue
        value = data[name]
        default = getattr(defaults, name)
        if is_dataclass(default):
            if value is None:
                value = {}
            if not isinstance(value, Mapping):
                raise TypeError(f"{where}.{name} must be a mapping")
            value = _build(type(default), value, f"{where}.{name}")
        elif default is not None and value is not None:
            value = _coerce(value, default, f"{where}.{name}")
        elif value is not None and name in _OPTIONAL_TYPES:
            expected, label = _OPTIONAL_TYPES[name]
            if isinstance(value, bool) or not isinstance(value, expected):
                raise TypeError(f"{where}.{name} must be {label} or null, got {value!r}")
            if name == "timeout_s":
                if value <= 0:
                    raise ValueError(f"{where}.{name} must be positive or null, got {value!r}")
                value = float(value)
        kwargs[name] = value
    return cls(**kwargs)


def _coerce(value: Any, default: Any, where: str) -> Any:
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise TypeError(f"{where} must be a bool, got {value!r}")
        return value
    if isinstance(default, float) and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if isinstance(default, int) and isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(default, str):
        if not isinstance(value, str):
            raise TypeError(f"{where} must be a string, got {value!r}")
        return value
    if isinstance(default, list):
        if not isinstance(value, list):
            raise TypeError(f"{where} must be a list, got {value!r}")
        return value
    if isinstance(default, dict):
        if not isinstance(value, dict):
            raise TypeError(f"{where} must be a mapping, got {value!r}")
        return value
    raise TypeError(f"{where} has unexpected type: {value!r}")


def load_config(
    paths: Sequence[str | Path] = (),
    overrides: Sequence[str] = (),
    env: Optional[Mapping[str, str]] = None,
) -> Config:
    """Load and merge YAML files left to right, apply ``--set`` overrides,
    expand ``${VAR}`` and type-check into a :class:`Config`."""
    merged: Dict[str, Any] = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ValueError(f"config file {path} must contain a mapping")
        merged = deep_merge(merged, data)
    merged = deep_merge(merged, parse_set_overrides(overrides))
    merged = expand_env(merged, env)
    cfg = _build(Config, merged, "config")
    if cfg.encoder.pooling != "mean":
        raise ValueError("encoder.pooling: only 'mean' is supported")
    if cfg.index.space != "l2":
        raise ValueError("index.space: only 'l2' is supported")
    if cfg.extractor.backend not in ("ollama", "hf4bit"):
        raise ValueError("extractor.backend must be 'ollama' or 'hf4bit'")
    if not cfg.eval.k or any((not isinstance(k, int)) or isinstance(k, bool) or k < 1 for k in cfg.eval.k):
        raise ValueError("eval.k must be a non-empty list of positive integers")
    for where, n in (("extractor.max_retries", cfg.extractor.max_retries), ("generator.max_retries", cfg.generator.max_retries)):
        if n < 0:
            raise ValueError(f"{where} must be >= 0")
    return cfg


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"

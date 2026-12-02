"""Optional refinement stages (``privyscope.stages`` entry-point group).

A stage is any object with ``refine(text, spans, regex_spans) -> list[Span]``. It runs after the
regex/NER merge and may drop, re-label or add spans (``privyscope-llm-local``, ``privyscope-llm-api``).
A stage that raises is skipped and the incoming spans are kept, so a stage can never remove
detections by failing.

User config for the known stages lives in ``<config dir>/stages/<name>.yaml`` (written by
``privyscope stages configure``). It is handed to the stage through that stage's own
config-file environment variable, and an explicitly set variable always wins.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .bioes import Span

log = logging.getLogger(__name__)

GROUP = "privyscope.stages"


@dataclass(frozen=True)
class KnownStage:
    name: str            # CLI name and entry-point name suffix
    package: str         # pip distribution
    config_env: str      # env var the stage reads for its YAML config path
    url: str             # source repository (``privyscope stages install --source``)
    extras: str = ""     # pip extras, e.g. "[torch]"
    description: str = ""
    key_module: str = ""  # python module with a ``key`` command, for stages that hold API keys


KNOWN_STAGES: Dict[str, KnownStage] = {
    "llm-local": KnownStage(
        "llm-local", "privyscope-llm-local", "PRIVYSCOPE_LOCAL_LLM_CONFIG",
        "https://github.com/zafrem/privyscope-llm-local",
        description="verify detections with a local LLM (Ollama, vLLM, LM Studio, llama.cpp)",
    ),
    "llm-api": KnownStage(
        "llm-api", "privyscope-llm-api", "PRIVYSCOPE_LLM_API_CONFIG",
        "https://github.com/zafrem/privyscope-llm-api",
        description="verify detections with an online LLM API (OpenAI, Gemini, Claude); keys stored encrypted",
        key_module="privyscope_llm_api",
    ),
}

# entry-point names registered by the stage packages -> CLI name
_EP_ALIASES = {"llm_local": "llm-local", "llm_api": "llm-api"}


def config_dir() -> Path:
    """``$PRIVYSCOPE_HOME`` if set, else the platform user config directory."""
    env = os.environ.get("PRIVYSCOPE_HOME")
    if env:
        return Path(env)
    xdg = os.environ.get("XDG_CONFIG_HOME")
    return (Path(xdg) if xdg else Path.home() / ".config") / "privyscope"


def stage_config_path(name: str) -> Path:
    return config_dir() / "stages" / f"{name}.yaml"


def known(name: str) -> KnownStage:
    try:
        return KNOWN_STAGES[name]
    except KeyError:
        raise ValueError(
            f"unknown stage {name!r}; known stages: {', '.join(sorted(KNOWN_STAGES))}"
        ) from None


def read_user_config(name: str) -> Dict[str, Any]:
    import yaml

    path = stage_config_path(name)
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping of option names to values")
    return data


def write_user_config(name: str, data: Dict[str, Any]) -> Path:
    import yaml

    path = stage_config_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False)
    return path


def config_source(name: str) -> str:
    """Where a known stage will read its config from, for display."""
    ks = known(name)
    path = stage_config_path(name)
    explicit = os.environ.get(ks.config_env)
    if explicit and explicit != str(path):  # set by the user, not by apply_user_config
        return f"env {ks.config_env}={explicit}"
    return f"file {path}" if path.is_file() else "none (stage stays off until configured)"


def apply_user_config() -> None:
    """Point each known stage at its user config file unless its env var is already set."""
    for ks in KNOWN_STAGES.values():
        path = stage_config_path(ks.name)
        if path.is_file():
            os.environ.setdefault(ks.config_env, str(path))


@lru_cache(maxsize=1)
def installed_stages() -> Dict[str, Any]:
    """Every installed stage, keyed by CLI name (cached). Loading applies the user config."""
    from importlib.metadata import entry_points

    apply_user_config()
    try:
        eps = entry_points(group=GROUP)
    except TypeError:  # pragma: no cover - Python 3.9 fallback
        eps = entry_points().get(GROUP, [])
    found: Dict[str, Any] = {}
    for ep in eps:
        try:
            stage = ep.load()
        except Exception as exc:  # noqa: BLE001 - a broken stage must not break the engine
            log.warning("privyscope stage %r failed to load and is skipped: %s", ep.name, exc)
            continue
        found[_EP_ALIASES.get(ep.name, ep.name)] = stage
    return found


def resolve_stages(stages: Optional[Sequence[Any]]) -> tuple:
    """``None`` -> every installed stage; an explicit sequence (even empty) is used as given."""
    if stages is None:
        return tuple(installed_stages().values())
    return tuple(stages)


def apply_stages(
    stages: Sequence[Any], text: str, spans: List[Span], regex_spans: Sequence[Span]
) -> List[Span]:
    """Run each stage in turn; a failing stage is skipped and its input spans kept."""
    out = list(spans)
    for stage in stages:
        try:
            out = list(stage.refine(text, out, regex_spans))
        except Exception as exc:  # noqa: BLE001 - never lose detections to a stage failure
            log.warning("privyscope stage %s failed and is skipped: %s", type(stage).__name__, exc)
    return out

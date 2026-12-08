"""Optional refinement stages (``privyscope.stages`` entry-point group).

A stage is any object with ``refine(text, spans, regex_spans) -> list[Span]``. It runs after the
regex/NER merge and may drop, re-label or add spans (``privyscope-llm-local``, ``privyscope-llm-api``).
A stage that raises is skipped and the incoming spans are kept, so a stage can never remove
detections by failing.

Stages combine in one of two modes (``stage_mode=`` / ``--stage-mode`` / ``PRIVYSCOPE_STAGE_MODE``):
``serial`` (default) feeds each stage the previous one's output, so a span goes if *any* stage rejects
it; ``parallel`` gives every stage the same spans at once, and a span goes only if *all* reject it.

User config for the known stages lives in ``<config dir>/stages/<name>.yaml`` (written by
``privyscope stages configure``). It is handed to the stage through that stage's own
config-file environment variable, and an explicitly set variable always wins.
"""
from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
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
    url_env: str = ""     # another env var that turns the stage on without a config file


KNOWN_STAGES: Dict[str, KnownStage] = {
    "llm-local": KnownStage(
        "llm-local", "privyscope-llm-local", "PRIVYSCOPE_LOCAL_LLM_CONFIG",
        "https://github.com/zafrem/privyscope-llm-local",
        description="verify detections with a local LLM (Ollama, vLLM, LM Studio, llama.cpp)",
        url_env="PRIVYSCOPE_LOCAL_LLM_URL",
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


STAGE_MODES = ("serial", "parallel")


def resolve_mode(mode: Optional[str]) -> str:
    """Explicit value, else ``$PRIVYSCOPE_STAGE_MODE``, else ``serial``."""
    mode = mode or os.environ.get("PRIVYSCOPE_STAGE_MODE") or "serial"
    if mode not in STAGE_MODES:
        raise ValueError(f"stage mode must be one of {STAGE_MODES}, got {mode!r}")
    return mode


def is_configured(name: str) -> bool:
    """False for a known stage with nothing to turn it on. Third-party stages count as configured."""
    ks = KNOWN_STAGES.get(name)
    if ks is None:
        return True
    return bool(
        os.environ.get(ks.config_env)
        or (ks.url_env and os.environ.get(ks.url_env))
        or stage_config_path(name).is_file()
    )


def resolve_stages(stages: Optional[Sequence[Any]], mode: str = "serial") -> tuple:
    """``None`` -> every installed stage; an explicit sequence (even empty) is used as given.

    In parallel mode an unconfigured installed stage is left out: it keeps every span, which would
    veto each removal the other stages make.
    """
    if stages is not None:
        return tuple(stages)
    found = installed_stages()
    return tuple(s for n, s in found.items() if mode != "parallel" or is_configured(n))


def _run_stage(stage: Any, text: str, spans: List[Span], regex_spans: Sequence[Span]) -> List[Span]:
    try:
        return list(stage.refine(text, list(spans), regex_spans))
    except Exception as exc:  # noqa: BLE001 - never lose detections to a stage failure
        log.warning("privyscope stage %s failed and is skipped: %s", type(stage).__name__, exc)
        return list(spans)


def _combine(spans: Sequence[Span], results: Sequence[Sequence[Span]]) -> List[Span]:
    """Merge parallel answers: keep a span if any stage kept it; keep its label if any stage did."""
    out: List[Span] = []
    for s in spans:
        kept = [x for r in results for x in r if (x.start, x.end) == (s.start, s.end)]
        if kept:
            out.append(s if s in kept else kept[0])
    known_places = {(s.start, s.end) for s in spans}
    for r in results:  # spans a stage added (llm-local ``extend``)
        for x in r:
            if (x.start, x.end) not in known_places and all(x.end <= o.start or x.start >= o.end for o in out):
                out.append(x)
    return sorted(out, key=lambda x: (x.start, x.end))


def apply_stages(
    stages: Sequence[Any],
    text: str,
    spans: List[Span],
    regex_spans: Sequence[Span],
    mode: str = "serial",
) -> List[Span]:
    """Run the stages (see the module docstring for the two modes). A failing stage removes nothing.

    In parallel mode every stage gets the full span list, so a stage that masks the other detections
    before sending text out (llm-api) still masks all of them.
    """
    if mode == "parallel" and len(stages) > 1:
        with ThreadPoolExecutor(max_workers=len(stages)) as pool:
            results = list(pool.map(lambda st: _run_stage(st, text, spans, regex_spans), stages))
        return _combine(spans, results)
    out = list(spans)
    for stage in stages:
        out = _run_stage(stage, text, out, regex_spans)
    return out

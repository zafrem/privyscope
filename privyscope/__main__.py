"""Unified CLI entrypoint: ``privyscope redact | eval | train | stages`` (SRS FR-2.1)."""
from __future__ import annotations

import sys
from typing import List, Optional, Sequence

from ._api import AutoPrivyscope, Privyscope
from ._cli.args import build_parser
from ._cli.render import print_result, supports_color
from ._core.plugins import PluginError, installed_languages, resolve_plugin

_PROVIDERS = {
    "cpu": ["CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
}


def _parse_operating_point(value: str):
    """A preset name, or comma-separated raw transition biases (FR-2.5)."""
    if value and "," in value:
        return [float(x) for x in value.split(",")]
    return value


def _read_input(args) -> Optional[str]:
    """Resolve redact input from arg / file / stdin; None triggers interactive mode."""
    if args.text is not None:
        return args.text
    if args.file:
        with open(args.file, "r", encoding="utf-8") as fh:
            return fh.read().rstrip("\n")
    if not sys.stdin.isatty():
        data = sys.stdin.read()
        return data.rstrip("\n") if data else None
    return None


def _parse_label_map(value: Optional[str]):
    """Parse ``--ner-label-map`` from a JSON string or a JSON file path."""
    if not value:
        return None
    import json
    from pathlib import Path

    path = Path(value)
    raw = path.read_text(encoding="utf-8") if path.is_file() else value
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("--ner-label-map must be a JSON object mapping external labels to privyscope labels")
    return data


def _build_ner_arg(args):
    """Build a pluggable NER backend when ``--ner-model`` is given, else None (built-in ONNX)."""
    model = getattr(args, "ner_model", None)
    if not model:
        return None
    from ._core.ner import HuggingFaceNerBackend

    label_map = _parse_label_map(getattr(args, "ner_label_map", None))
    device = getattr(args, "device", "cpu")
    torch_device = "cuda" if device == "cuda" else "cpu"
    return HuggingFaceNerBackend(model, label_map=label_map, device=torch_device)


def _build_engine(args):
    """Build the inference engine for redact/eval.

    ``--lang X`` → that language. No ``--lang`` with one plugin installed → that
    plugin. No ``--lang`` with several installed → an auto-routing dispatcher.
    Returns an ``Privyscope`` or an ``AutoPrivyscope`` (same redact surface).
    """
    operating_point = _parse_operating_point(getattr(args, "operating_point", None))
    cache_dir = getattr(args, "cache_dir", None)
    regex_only = getattr(args, "regex_only", False)
    providers = _PROVIDERS.get(getattr(args, "device", "cpu"), None)
    lang = getattr(args, "lang", None)
    ner = _build_ner_arg(args)
    stages = [] if getattr(args, "no_stages", False) else None
    stage_mode = getattr(args, "stage_mode", None)

    if lang is None and len(installed_languages()) > 1:
        return AutoPrivyscope(
            operating_point=operating_point,
            cache_dir=cache_dir,
            providers=providers,
            regex_only=regex_only,
            ner=ner,
            stages=stages,
            stage_mode=stage_mode,
        )
    return Privyscope.from_pretrained(
        operating_point=operating_point,
        lang=lang,
        cache_dir=cache_dir,
        revision=getattr(args, "revision", None),
        regex_only=regex_only,
        providers=providers,
        ner=ner,
        stages=stages,
        stage_mode=stage_mode,
    )


def _cmd_redact(args) -> int:
    engine = _build_engine(args)
    entity_types = args.entity_types.split(",") if args.entity_types else None
    text = _read_input(args)
    as_json = args.json or not supports_color()

    if text is None:  # interactive mode (FR-2.1)
        print("privyscope interactive redact — enter text (Ctrl-D to exit)", file=sys.stderr)
        for line in sys.stdin:
            line = line.rstrip("\n")
            if not line:
                continue
            print_result(engine.redact(line, entity_types, args.output_mode), as_json)
        return 0

    print_result(engine.redact(text, entity_types, args.output_mode), as_json)
    return 0


def _cmd_eval(args) -> int:
    from ._eval.runner import run_eval

    engine = _build_engine(args)
    report = run_eval(engine, args.dataset, eval_mode=args.eval_mode, limit=args.limit)
    import json

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_train(args) -> int:
    try:
        from ._train.runner import run_train
    except ImportError as exc:
        print(
            f"training requires the optional extra: pip install 'privyscope[train]' ({exc})",
            file=sys.stderr,
        )
        return 2
    # Default the base checkpoint from the selected language plugin (FR-2.6).
    if not getattr(args, "base_model", None):
        plugin = resolve_plugin(getattr(args, "lang", None))
        if plugin.default_base_model:
            args.base_model = plugin.default_base_model
    summary = run_train(args)
    import json

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_stages(args) -> int:
    from ._cli.stages import run

    return run(args)


def _cmd_packs(args) -> int:
    from ._cli.packs import run

    return run(args)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    command = {
        "redact": _cmd_redact,
        "eval": _cmd_eval,
        "train": _cmd_train,
        "stages": _cmd_stages,
        "install": _cmd_packs,
        "uninstall": _cmd_packs,
        "languages": _cmd_packs,
    }[args.command]
    try:
        return command(args)
    except PluginError as exc:  # a usage problem, not a crash: no traceback
        print(f"privyscope: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""CLI argument parsing (SRS FR-2.1)."""
from __future__ import annotations

import argparse

from .. import __version__


def _version_string() -> str:
    """Core version plus the language plugins discovered at runtime."""
    from .._core.plugins import installed_languages

    langs = installed_languages()
    if langs:
        detail = ", ".join(f"{c} ({p.display_name})" for c, p in sorted(langs.items()))
    else:
        detail = "none — add one, e.g. privyscope install ko"
    return f"privyscope {__version__} (languages: {detail})"


def _add_lang(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--lang",
        help="language code (e.g. ko, en); omit to auto-detect per text when "
        "several are installed, or use the sole installed language",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="privyscope",
        description="privyscope — multilingual PII detection & masking (redact / eval / train / stages)",
        epilog=(
            "Each command has its own options — see `privyscope <command> -h`.\n"
            "Common redact options:\n"
            "  --lang CODE        force a language (e.g. ko, en, zh-Hans); omit to auto-detect\n"
            "  --regex-only       structural PII only, no model download / no network\n"
            "  --cache-dir DIR    use a local weight bundle (offline / air-gapped)\n"
            "\n"
            "Examples:\n"
            "  privyscope redact --lang ko \"홍길동 010-1234-5678\"\n"
            "  privyscope redact --regex-only \"email me at a@b.com\"\n"
            "  privyscope redact --lang ko --cache-dir ./ko-bundle \"...\"   # offline\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=_version_string())
    sub = p.add_subparsers(dest="command", required=True)

    # -- redact -------------------------------------------------------------
    r = sub.add_parser("redact", help="detect and mask PII in text")
    r.add_argument("text", nargs="?", help="text to redact; omit to read stdin / interactive")
    r.add_argument("-f", "--file", help="read input from a file")
    _add_lang(r)
    r.add_argument("--device", choices=["cpu", "cuda", "coreml"], default="cpu")
    r.add_argument(
        "--operating-point", default=None,
        help="high_recall | balanced | high_precision, or comma-separated raw biases "
             "(default: the language pack's preset, else balanced)",
    )
    r.add_argument("--output-mode", choices=["typed", "redacted"], default="typed")
    r.add_argument("--entity-types", help="comma-separated subset, e.g. PER,PHONE")
    r.add_argument("--regex-only", action="store_true", help="skip the NER stage (no weights)")
    r.add_argument(
        "--ner-model",
        default=None,
        help="use an external Hugging Face token-classification model instead of the built-in ONNX pack "
             "(e.g. Leo97/KoELECTRA-small-v3-modu-ner); requires pip install 'privyscope[hf]'",
    )
    r.add_argument(
        "--ner-label-map",
        default=None,
        help="JSON object or path mapping external NER labels to privyscope labels, e.g. '{\"PS\":\"PER\",\"LC\":\"LOC\"}'",
    )
    r.add_argument("--cache-dir", help="local weight bundle directory (offline)")
    r.add_argument("--revision", help="pin a HF Hub weight revision")
    r.add_argument("--json", action="store_true", help="force JSON output")
    r.add_argument("--no-stages", action="store_true", help="skip installed refinement stages (llm-local, llm-api)")
    r.add_argument("--stage-mode", choices=["serial", "parallel"], default=None,
                   help="how stages combine: serial (default; any stage can remove a span) or parallel "
                        "(all run at once; removed only if all reject)")

    # -- eval ---------------------------------------------------------------
    e = sub.add_parser("eval", help="evaluate against a labelled JSONL dataset")
    e.add_argument("dataset", help="JSONL with text + spans")
    _add_lang(e)
    e.add_argument("--eval-mode", choices=["typed", "untyped"], default="typed")
    e.add_argument("--operating-point", default=None)
    e.add_argument("--regex-only", action="store_true")
    e.add_argument(
        "--ner-model",
        default=None,
        help="use an external Hugging Face token-classification model instead of the built-in ONNX pack",
    )
    e.add_argument(
        "--ner-label-map",
        default=None,
        help="JSON object or path mapping external NER labels to privyscope labels",
    )
    e.add_argument("--cache-dir")
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--no-stages", action="store_true", help="skip installed refinement stages")
    e.add_argument("--stage-mode", choices=["serial", "parallel"], default=None,
                   help="how stages combine: serial (default; any stage can remove a span) or parallel "
                        "(all run at once; removed only if all reject)")

    # -- train --------------------------------------------------------------
    t = sub.add_parser("train", help="fine-tune the NER model on custom JSONL")
    t.add_argument("dataset", help="training JSONL")
    _add_lang(t)
    t.add_argument("--validation-dataset")
    t.add_argument("--label-space-json", help="custom label map (FR-2.6 / §8.2)")
    t.add_argument("--output-dir", required=True)
    t.add_argument("--base-model", default=None)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--learning-rate", type=float, default=3e-5)

    # -- language packs -----------------------------------------------------
    pi = sub.add_parser("install", help="download language packs, e.g. privyscope install ja zh-Hant")
    pi.add_argument("codes", nargs="+", metavar="CODE", help="ko | ja | en | zh-Hans | zh-Hant")
    pi.add_argument("--from", dest="source", metavar="DIR", help="read the pack files from a local directory")
    pi.add_argument("--revision", help="a specific HF Hub revision")
    pu = sub.add_parser("uninstall", help="remove downloaded language packs and their model files")
    pu.add_argument("codes", nargs="+", metavar="CODE")
    pu.add_argument("--keep-weights", action="store_true", help="leave the model files in the cache")
    sub.add_parser("languages", help="show which languages are available and where they come from")

    # -- stages -------------------------------------------------------------
    st = sub.add_parser(
        "stages",
        help="list, install and configure optional refinement stages (llm-local, llm-api)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  privyscope stages list\n"
            "  privyscope stages install llm-local\n"
            "  privyscope stages configure llm-local base_url=http://localhost:11434 \\\n"
            "      model=qwen3.5:9b provider=ollama\n"
            "  privyscope stages configure llm-local --show\n"
            "  privyscope stages configure llm-api provider=claude model=<model id> consent=true\n"
            "  privyscope stages key llm-api set claude        # hidden prompt; stored encrypted\n"
        ),
    )
    ssub = st.add_subparsers(dest="stages_command", required=True)
    ssub.add_parser("list", help="show known stages, whether installed, and where config comes from")
    si = ssub.add_parser("install", help="pip install a stage into the current environment")
    si.add_argument("name", help="llm-local | llm-api")
    si.add_argument("--source", help="pip requirement to install instead of the PyPI name, "
                    "e.g. git+https://github.com/zafrem/privyscope-llm-local")
    si.add_argument("--upgrade", action="store_true")
    si.add_argument("--dry-run", action="store_true", help="print the pip command and stop")
    sc = ssub.add_parser("configure", help="write KEY=VALUE options to the stage's user config file")
    sc.add_argument("name", help="llm-local | llm-api")
    sc.add_argument("options", nargs="*", metavar="KEY=VALUE", help="values are parsed as YAML (numbers, true/false)")
    sc.add_argument("--unset", action="append", default=[], metavar="KEY", help="remove an option")
    sc.add_argument("--show", action="store_true", help="print the current config and stop")
    sc.add_argument("--path", action="store_true", help="print the config file path and stop")
    sk = ssub.add_parser(
        "key", help="store a stage's API key encrypted (llm-api): set | delete | list | backend",
        description="Keys are read from a hidden prompt, never from arguments, and stored in the OS "
                    "credential store or an encrypted vault file. They are never written to config files.",
    )
    sk.add_argument("name", help="llm-api")
    sk.add_argument("action", choices=["set", "delete", "list", "backend"])
    sk.add_argument("key_name", nargs="?", help="name of the key, e.g. openai or work-claude")
    sk.add_argument("--stdin", action="store_true", help="read the key from one line of stdin (set)")
    sk.add_argument("--backend", choices=["keyring", "file"], help="force a credential backend")
    return p

"""``privyscope stages list | install | configure``."""
from __future__ import annotations

import subprocess
import sys
from typing import Dict

from .._core import stages as st


def _parse_pairs(pairs) -> Dict[str, object]:
    import yaml

    out: Dict[str, object] = {}
    for item in pairs:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"expected KEY=VALUE, got {item!r}")
        out[key.strip()] = yaml.safe_load(value)  # "4" -> 4, "true" -> True, "x" -> "x"
    return out


def _list() -> int:
    loaded = st.installed_stages()
    rows = [("STAGE", "INSTALLED", "CONFIG", "DESCRIPTION")]
    for name, ks in sorted(st.KNOWN_STAGES.items()):
        rows.append((name, "yes" if name in loaded else "no", st.config_source(name), ks.description))
    for name in sorted(set(loaded) - set(st.KNOWN_STAGES)):  # third-party stages
        rows.append((name, "yes", "(managed by the stage itself)", ""))
    widths = [max(len(r[i]) for r in rows) for i in range(3)]
    for r in rows:
        print("  ".join(r[i].ljust(widths[i]) for i in range(3)), r[3])
    if not all(n in loaded for n in st.KNOWN_STAGES):
        print("\nInstall one with: privyscope stages install <name>", file=sys.stderr)
    return 0


def _install(args) -> int:
    ks = st.known(args.name)
    spec = args.source or f"{ks.package}{ks.extras}"
    cmd = [sys.executable, "-m", "pip", "install"] + (["--upgrade"] if args.upgrade else []) + [spec]
    print(" ".join(cmd), file=sys.stderr)
    if args.dry_run:
        return 0
    rc = subprocess.call(cmd)
    if rc == 0:
        print(f"\nInstalled. Configure it with: privyscope stages configure {ks.name} KEY=VALUE ...",
              file=sys.stderr)
    return rc


def _configure(args) -> int:
    import yaml

    st.known(args.name)
    path = st.stage_config_path(args.name)
    if args.path:
        print(path)
        return 0
    data = st.read_user_config(args.name)
    if args.show or not (args.options or args.unset):
        print(yaml.safe_dump(data, allow_unicode=True, sort_keys=False).rstrip() or "{}")
        print(f"# {path}" + ("" if path.is_file() else " (not written yet)"), file=sys.stderr)
        return 0
    data.update(_parse_pairs(args.options))
    for key in args.unset:
        data.pop(key, None)
    written = st.write_user_config(args.name, data)
    print(f"wrote {written}", file=sys.stderr)
    return 0


def _key(args) -> int:
    ks = st.known(args.name)
    if not ks.key_module:
        raise ValueError(f"{ks.name} does not use an API key")
    cmd = [sys.executable, "-m", ks.key_module, "key", args.action]
    if args.key_name:
        cmd.append(args.key_name)
    if args.stdin:
        cmd.append("--stdin")
    if args.backend:
        cmd += ["--backend", args.backend]
    return subprocess.call(cmd)  # inherits the terminal, so the hidden prompt works; no key in argv


def run(args) -> int:
    try:
        if args.stages_command == "list":
            return _list()
        if args.stages_command == "install":
            return _install(args)
        if args.stages_command == "key":
            return _key(args)
        return _configure(args)
    except ValueError as exc:
        print(f"privyscope stages: {exc}", file=sys.stderr)
        return 2

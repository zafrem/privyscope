"""``privyscope install | uninstall | languages``."""
from __future__ import annotations

import sys

from .._core import packs
from .._core.plugins import entry_point_languages, installed_languages


def _install(args) -> int:
    for code in [packs.canonical_code(c) for c in args.codes]:  # reject typos before downloading
        plugin = packs.install(code, source=args.source, revision=args.revision)
        print(f"installed {code} from {plugin.default_repo} @ {plugin.revision[:12]}")
        if packs.missing_requirements(code):
            print(f"{code} also needs: pip install 'privyscope[{code}]'", file=sys.stderr)
    return 0


def _uninstall(args) -> int:
    status = 0
    for code in [packs.canonical_code(c) for c in args.codes]:
        removed, weights = packs.uninstall(code, keep_weights=args.keep_weights)
        pip_pack = entry_point_languages().get(code)
        if removed:
            print(f"removed {code}" + (" and its model files" if weights else "; model files kept"))
            requirements = packs.KNOWN_PACKS[code].requirements
            if requirements and not pip_pack:
                print("If nothing else uses them: pip uninstall " + " ".join(requirements), file=sys.stderr)
        else:
            print(f"{code} was not installed by privyscope", file=sys.stderr)
            status = 1
        if pip_pack:
            print(f"{code} is still available from pip: pip uninstall {pip_pack.package.replace('_', '-')}",
                  file=sys.stderr)
    return status


def _languages(args) -> int:
    active = installed_languages()
    for code in packs.KNOWN_PACKS:
        plugin = active.get(code)
        if plugin is None:
            state = "not installed"
        elif plugin.data_dir:
            state = f"downloaded @ {(plugin.revision or '?')[:12]}"
        else:
            state = "pip"
        print(f"{code:8s} {state}")
    return 0


def run(args) -> int:
    return {"install": _install, "uninstall": _uninstall, "languages": _languages}[args.command](args)

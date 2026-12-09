"""Downloaded language packs: data installed by ``privyscope install`` instead of pip.

A pack is three data files (``pack.yaml``, ``regex_rules.yaml``, ``entity_config.yaml``) kept in
the model's Hugging Face repo. Installing copies them to ``<config dir>/packs/<code>/`` and
fetches the weights, recording the exact revision so later runs need no network. pip-installed
packs keep working; for the same language the downloaded one wins.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Dict, Optional, Tuple

import yaml

from . import download
from .plugins import LanguagePlugin, PluginError, entry_point_languages, installed_languages
from .stages import config_dir

#: Newest ``pack.yaml`` layout this core understands.
SCHEMA_VERSION = 1
DATA_FILES = ("pack.yaml", "regex_rules.yaml", "entity_config.yaml")
RECORD = "installed.yaml"


@dataclass(frozen=True)
class KnownPack:
    repo: str
    modules: Tuple[str, ...] = ()  # import names the tokenizer needs
    requirements: Tuple[str, ...] = ()  # the matching pip distributions (extra: privyscope[<code>])


KNOWN_PACKS: Dict[str, KnownPack] = {
    "ko": KnownPack("zafrem/privyscope-ko"),
    "ja": KnownPack("zafrem/privyscope-ja", ("fugashi", "unidic_lite"), ("fugashi", "unidic-lite")),
    "en": KnownPack("zafrem/privyscope-en"),
    "zh-Hans": KnownPack("zafrem/privyscope-zh-hans"),
    "zh-Hant": KnownPack("zafrem/privyscope-zh-hant"),
}


def canonical_code(code: str) -> str:
    """``zh-hant`` -> ``zh-Hant``; unknown codes raise."""
    for known in KNOWN_PACKS:
        if known.lower() == code.lower().replace("_", "-"):
            return known
    raise PluginError(f"unknown language {code!r}; available: {', '.join(KNOWN_PACKS)}")


def packs_dir() -> Path:
    return config_dir() / "packs"


def _read_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise PluginError(f"{path}: expected a mapping")
    return data


def _version_tuple(text: str) -> Tuple[int, ...]:
    return tuple(int(part) for part in str(text).split(".")[:3] if part.isdigit())


def _check_manifest(meta: dict, code: str) -> None:
    from .. import __version__

    if meta.get("code") != code:
        raise PluginError(f"pack is for {meta.get('code')!r}, not {code!r}")
    if meta.get("schema_version") != SCHEMA_VERSION:
        raise PluginError(f"unsupported pack schema {meta.get('schema_version')!r}; upgrade privyscope")
    needed = str(meta.get("min_core", "0"))
    if "dev" not in __version__ and _version_tuple(__version__) < _version_tuple(needed):
        raise PluginError(f"the {code} pack needs privyscope>={needed}, this is {__version__}")


def _load(directory: Path) -> LanguagePlugin:
    meta = _read_yaml(directory / "pack.yaml")
    _check_manifest(meta, directory.name)
    record = _read_yaml(directory / RECORD)
    return LanguagePlugin(
        code=meta["code"],
        display_name=meta.get("display_name", meta["code"]),
        default_repo=record["repo"],
        package="",
        scripts=tuple(meta.get("scripts") or ()),
        default_base_model=meta.get("base_model", ""),
        data_dir=str(directory),
        revision=record.get("revision"),
    )


def downloaded_languages() -> Dict[str, LanguagePlugin]:
    """Every usable downloaded pack; a broken one is reported and skipped."""
    found: Dict[str, LanguagePlugin] = {}
    root = packs_dir()
    if not root.is_dir():
        return found
    for directory in sorted(root.iterdir()):
        if not (directory / RECORD).is_file():
            continue
        try:
            found[directory.name] = _load(directory)
        except (PluginError, OSError, KeyError, yaml.YAMLError) as exc:
            print(f"privyscope: skipping pack {directory.name}: {exc}", file=sys.stderr)
    return found


def missing_requirements(code: str) -> Tuple[str, ...]:
    pack = KNOWN_PACKS[code]
    return tuple(req for mod, req in zip(pack.modules, pack.requirements) if find_spec(mod) is None)


def _fetch_data(repo: str, revision: Optional[str]) -> Path:
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(repo_id=repo, revision=revision, cache_dir=str(download.DEFAULT_CACHE),
                                  allow_patterns=list(DATA_FILES)))
    if not (path / "pack.yaml").is_file():
        raise PluginError(f"{repo} does not publish a pack yet (no pack.yaml); "
                          "use --from DIR, or install the pip package")
    return path


def install(code: str, *, source: Optional[str] = None, revision: Optional[str] = None) -> LanguagePlugin:
    """Install the pack for ``code`` from the Hub, or from a local directory ``source``.

    Weights always come from the Hub. The new pack replaces an old one only after every file
    has been checked, so a failed install leaves the previous one in place.
    """
    from .regex_filter import RegexFilter

    code = canonical_code(code)
    repo = KNOWN_PACKS[code].repo
    data = Path(source) if source else _fetch_data(repo, revision)
    for name in DATA_FILES:
        if not (data / name).is_file():
            raise PluginError(f"{data}: missing {name}")
    _check_manifest(_read_yaml(data / "pack.yaml"), code)
    RegexFilter.from_yaml(str(data / "regex_rules.yaml"))  # every rule must compile
    _read_yaml(data / "entity_config.yaml")

    # A Hub snapshot directory is named after its commit; keep weights and data on the same one.
    wanted = revision if source else data.name
    bundle = download.resolve_weights(repo_id=repo, revision=wanted)

    root = packs_dir()
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{code}-", dir=root))
    try:
        for name in DATA_FILES:
            shutil.copyfile(data / name, staging / name)
        (staging / RECORD).write_text(
            yaml.safe_dump({"repo": repo, "revision": bundle.name, "source": source or "hub"}), encoding="utf-8")
        target = root / code
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    installed_languages.cache_clear()
    return _load(root / code)


def _cache_folder(repo: str) -> Path:
    return download.DEFAULT_CACHE / ("models--" + repo.replace("/", "--"))


def _delete_cached_repo(repo: str) -> None:
    """Delete a repo from the weights cache through huggingface_hub.

    Newer versions keep large files in a ``blobs/`` folder shared between repos, so removing only the
    repo's own folder would leave the model on disk.
    """
    from huggingface_hub import scan_cache_dir

    cache = scan_cache_dir(download.DEFAULT_CACHE)
    commits = [rev.commit_hash for r in cache.repos if r.repo_id == repo for rev in r.revisions]
    if commits:
        cache.delete_revisions(*commits).execute()
    shutil.rmtree(_cache_folder(repo), ignore_errors=True)


def uninstall(code: str, *, keep_weights: bool = False) -> Tuple[bool, bool]:
    """Remove a downloaded pack. Returns ``(pack removed, weights removed)``.

    Weights are kept while a pip-installed pack for the same repo still uses them.
    """
    code = canonical_code(code)
    target = packs_dir() / code
    had_pack = target.is_dir()
    if had_pack:
        shutil.rmtree(target)
    repo = KNOWN_PACKS[code].repo
    cache = _cache_folder(repo)
    removed_weights = False
    pip_uses_it = any(p.default_repo == repo for p in entry_point_languages().values())
    if had_pack and not keep_weights and not pip_uses_it and cache.is_dir():
        _delete_cached_repo(repo)
        removed_weights = True
    installed_languages.cache_clear()
    return had_pack, removed_weights

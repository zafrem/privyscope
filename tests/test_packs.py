"""Downloaded language packs (no network: the weights download is faked)."""
import pytest
import yaml

from privyscope._core import download, packs, plugins

COMMIT = "a" * 40


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRIVYSCOPE_HOME", str(tmp_path / "home"))
    cache = tmp_path / "cache"
    monkeypatch.setattr(download, "DEFAULT_CACHE", cache)

    def fake_weights(repo_id, revision=None, cache_dir=None):
        path = cache / ("models--" + repo_id.replace("/", "--")) / "snapshots" / (revision or COMMIT)
        path.mkdir(parents=True, exist_ok=True)
        return path

    monkeypatch.setattr(download, "resolve_weights", fake_weights)
    monkeypatch.setattr(plugins, "entry_point_languages", lambda: {})
    monkeypatch.setattr(packs, "entry_point_languages", lambda: {})
    plugins.installed_languages.cache_clear()
    yield tmp_path
    plugins.installed_languages.cache_clear()


def make_pack(root, **overrides):
    source = root / "src"
    source.mkdir(exist_ok=True)
    meta = {"schema_version": 1, "code": "ja", "display_name": "Japanese", "scripts": ["Hiragana"],
            "min_core": "0.1.0", **overrides}
    (source / "pack.yaml").write_text(yaml.safe_dump(meta), encoding="utf-8")
    (source / "regex_rules.yaml").write_text(
        "rules:\n  - {id: t.phone, label: PHONE, pattern: '\\d{3}-\\d{4}', priority: 50}\n", encoding="utf-8")
    (source / "entity_config.yaml").write_text("stopwords: [さん]\n", encoding="utf-8")
    return str(source)


def test_install_makes_the_language_available(home):
    packs.install("ja", source=make_pack(home))
    plugin = plugins.get_plugin("ja")
    assert plugin.revision == COMMIT and plugin.default_repo == "zafrem/privyscope-ja"
    assert plugin.stopwords() == frozenset({"さん"})
    assert plugin.regex_rules_path().is_file()


@pytest.mark.parametrize("overrides", [{"code": "ko"}, {"schema_version": 99}])
def test_a_wrong_pack_is_refused_and_the_old_one_kept(home, overrides):
    packs.install("ja", source=make_pack(home))
    with pytest.raises(plugins.PluginError):
        packs.install("ja", source=make_pack(home, **overrides))
    assert "ja" in plugins.installed_languages()


def test_a_pack_needing_a_newer_core_is_refused(home, monkeypatch):
    import privyscope

    monkeypatch.setattr(privyscope, "__version__", "0.2.2")
    with pytest.raises(plugins.PluginError, match="needs privyscope>=9.0.0"):
        packs.install("ja", source=make_pack(home, min_core="9.0.0"))
    assert not (packs.packs_dir() / "ja").exists()


def test_uninstall_removes_pack_and_weights(home):
    packs.install("ja", source=make_pack(home))
    assert packs.uninstall("ja") == (True, True)
    assert "ja" not in plugins.installed_languages()
    assert not (download.DEFAULT_CACHE / "models--zafrem--privyscope-ja").exists()
    assert packs.uninstall("ja") == (False, False)


def test_uninstall_keeps_weights_a_pip_pack_still_uses(home, monkeypatch):
    packs.install("ja", source=make_pack(home))
    pip_pack = plugins.LanguagePlugin("ja", "Japanese", "zafrem/privyscope-ja", "privyscope_ja")
    monkeypatch.setattr(packs, "entry_point_languages", lambda: {"ja": pip_pack})
    assert packs.uninstall("ja") == (True, False)


def test_codes_are_case_insensitive_and_unknown_ones_refused():
    assert packs.canonical_code("zh-hant") == "zh-Hant"
    with pytest.raises(plugins.PluginError):
        packs.canonical_code("xx")

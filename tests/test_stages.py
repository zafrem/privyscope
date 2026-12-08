"""Refinement-stage hook and the ``privyscope stages`` command."""
import pytest

from privyscope.__main__ import main
from privyscope._api import Privyscope
from privyscope._core import stages as st
from privyscope._core.bioes import Span
from privyscope._core.regex_filter import RegexFilter

TEXT = "mail a@b.com now"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRIVYSCOPE_HOME", str(tmp_path))
    for ks in st.KNOWN_STAGES.values():
        monkeypatch.delenv(ks.config_env, raising=False)
    return tmp_path


class Drop:
    def refine(self, text, spans, regex_spans):
        return []


class Boom:
    def refine(self, text, spans, regex_spans):
        raise RuntimeError("server down")


def engine(fixture_rules, stages):
    return Privyscope(RegexFilter.from_yaml(fixture_rules), stages=stages)


def test_stage_refines_merged_spans(fixture_rules):
    assert engine(fixture_rules, []).redact(TEXT).detected_spans
    assert engine(fixture_rules, [Drop()]).redact(TEXT).detected_spans == []


def test_failing_stage_keeps_detections(fixture_rules):
    assert engine(fixture_rules, [Boom()]).redact(TEXT).detected_spans


def test_stages_run_in_order_and_get_regex_spans(fixture_rules):
    seen = []

    class Spy:
        def refine(self, text, spans, regex_spans):
            seen.append((list(spans), list(regex_spans)))
            return [Span("PER", 0, 4)]

    out = engine(fixture_rules, [Spy(), Spy()]).redact(TEXT)
    assert [d.label for d in out.detected_spans] == ["PER"]
    assert seen[0][0] == seen[0][1] and seen[1][0] == [Span("PER", 0, 4)]


def test_none_uses_installed_stages_and_empty_list_disables(fixture_rules, monkeypatch):
    monkeypatch.setattr(st, "installed_stages", lambda: {"x": Drop()})
    assert engine(fixture_rules, None).redact(TEXT).detected_spans == []
    assert engine(fixture_rules, []).redact(TEXT).detected_spans


def test_user_config_roundtrip_and_env_wins(home, monkeypatch):
    st.write_user_config("llm-local", {"model": "m", "concurrency": 2})
    assert st.read_user_config("llm-local") == {"model": "m", "concurrency": 2}
    ks = st.known("llm-local")
    st.apply_user_config()
    assert st.os.environ[ks.config_env].endswith("llm-local.yaml")
    monkeypatch.setenv(ks.config_env, "/explicit.yaml")
    st.apply_user_config()
    assert st.os.environ[ks.config_env] == "/explicit.yaml"


def test_unknown_stage_rejected(home):
    with pytest.raises(ValueError):
        st.known("nope")
    assert main(["stages", "configure", "nope", "a=1"]) == 2


def test_cli_configure_parses_yaml_values_and_unset(home, capsys):
    assert main(["stages", "configure", "llm-local", "base_url=http://h:1", "concurrency=4",
                 "skip_verified=false", "model=qwen3.5:9b"]) == 0
    assert st.read_user_config("llm-local") == {
        "base_url": "http://h:1", "concurrency": 4, "skip_verified": False, "model": "qwen3.5:9b"}
    assert main(["stages", "configure", "llm-local", "--unset", "concurrency"]) == 0
    assert "concurrency" not in st.read_user_config("llm-local")
    assert main(["stages", "configure", "llm-local", "--show"]) == 0
    assert "qwen3.5:9b" in capsys.readouterr().out
    assert main(["stages", "configure", "llm-local", "oops"]) == 2


def test_cli_list_shows_known_stages(home, capsys, monkeypatch):
    monkeypatch.setattr(st, "installed_stages", lambda: {"llm-local": Drop()})
    assert main(["stages", "list"]) == 0
    out = capsys.readouterr().out
    assert "llm-local" in out and "llm-api" in out and "yes" in out and "no" in out


def test_cli_install_dry_run_builds_pip_command(home, capsys):
    assert main(["stages", "install", "llm-api", "--dry-run"]) == 0
    assert "pip install privyscope-llm-api" in capsys.readouterr().err
    assert main(["stages", "install", "llm-local", "--dry-run", "--source", "git+https://x/y"]) == 0
    assert "git+https://x/y" in capsys.readouterr().err


def test_key_command_delegates_to_the_stage_module_without_putting_a_key_in_argv(home, monkeypatch):
    calls = []
    monkeypatch.setattr("privyscope._cli.stages.subprocess.call", lambda cmd: calls.append(cmd) or 0)
    assert main(["stages", "key", "llm-api", "set", "claude", "--backend", "file"]) == 0
    assert calls[0][1:] == ["-m", "privyscope_llm_api", "key", "set", "claude", "--backend", "file"]
    assert main(["stages", "key", "llm-local", "list"]) == 2          # llm-local holds no key


@pytest.mark.parametrize("name", ["api_key", "API_KEY", "api-key", "token", "secret", "password", "key"])
def test_cli_configure_refuses_secrets_and_writes_nothing(home, capsys, name):
    assert main(["stages", "configure", "llm-api", "provider=claude", f"{name}=sk-FAKE-1234"]) == 2
    err = capsys.readouterr().err
    assert "never stored in a config file" in err and "stages key llm-api set" in err
    assert "sk-FAKE-1234" not in err                       # the value is not echoed back
    assert st.read_user_config("llm-api") == {}            # not even the other options were written
    assert not st.stage_config_path("llm-api").exists()


def test_cli_configure_still_allows_unset_of_a_stray_secret(home):
    st.write_user_config("llm-api", {"provider": "claude", "api_key": "x"})  # e.g. from an older version
    assert main(["stages", "configure", "llm-api", "--unset", "api_key"]) == 0
    assert st.read_user_config("llm-api") == {"provider": "claude"}


def test_cli_missing_language_plugin_is_a_one_line_error(home, capsys, monkeypatch):
    monkeypatch.setattr("privyscope._core.plugins.installed_languages", lambda: {})
    assert main(["redact", "--lang", "en", "--regex-only", "hi"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("privyscope: no privyscope language plugin for 'en'")
    assert "Traceback" not in err


def test_cli_configure_allows_api_key_for_llm_local(home):
    """llm-local's optional api_key is a bearer token for a server you run; only llm-api uses the vault."""
    assert main(["stages", "configure", "llm-local", "base_url=http://h:1", "api_key=local-token"]) == 0
    assert st.read_user_config("llm-local")["api_key"] == "local-token"


# -- parallel mode ----------------------------------------------------------------
class Reject:
    """Removes the spans whose text is listed."""

    def __init__(self, *words, relabel=None, add=()):
        self.words, self.relabel, self.add, self.seen = words, relabel or {}, add, []

    def refine(self, text, spans, regex_spans):
        self.seen.append(list(spans))
        out = [Span(self.relabel.get(text[s.start:s.end], s.label), s.start, s.end)
               for s in spans if text[s.start:s.end] not in self.words]
        return out + list(self.add)


ABC = "aa bb cc"
SPANS = [Span("PER", 0, 2), Span("LOC", 3, 5), Span("PER", 6, 8)]


def _run(stages, mode="parallel"):
    return st.apply_stages(stages, ABC, SPANS, [], mode)


def test_parallel_removes_only_what_every_stage_rejects_serial_removes_either():
    assert _run([Reject("aa", "bb"), Reject("bb", "cc")]) == [SPANS[0], SPANS[2]]
    assert _run([Reject("aa", "bb"), Reject("bb", "cc")], "serial") == []


def test_parallel_gives_every_stage_the_full_span_list():
    a, b = Reject("aa"), Reject("bb")
    _run([a, b])
    assert a.seen == [SPANS] and b.seen == [SPANS]  # so llm-api can still mask all neighbours


def test_parallel_failing_stage_removes_nothing():
    class Boom:
        def refine(self, *a):
            raise RuntimeError("down")

    assert _run([Boom(), Reject("aa", "bb", "cc")]) == SPANS


def test_parallel_keeps_original_label_if_any_stage_does_else_takes_the_new_one():
    assert _run([Reject(relabel={"aa": "LOC"}), Reject()])[0].label == "PER"
    assert _run([Reject(relabel={"aa": "LOC"}), Reject(relabel={"aa": "LOC"})])[0].label == "LOC"


def test_parallel_adds_new_spans_without_overlaps():
    new, clash = Span("PER", 2, 3), Span("PER", 1, 4)
    assert _run([Reject(add=(new,)), Reject(add=(clash,))]) == [SPANS[0], new, SPANS[1], SPANS[2]]


def test_parallel_stages_run_at_the_same_time():
    import threading

    gate = threading.Barrier(2, timeout=5)

    class Wait:
        def refine(self, text, spans, regex_spans):
            gate.wait()  # only passes if the other stage is running too
            return []

    assert _run([Wait(), Wait()]) == []


def test_parallel_leaves_out_unconfigured_installed_stages(home, monkeypatch):
    local, api = Reject("aa"), Reject()
    monkeypatch.setattr(st, "installed_stages", lambda: {"llm-local": local, "llm-api": api})
    monkeypatch.delenv("PRIVYSCOPE_LOCAL_LLM_URL", raising=False)
    st.write_user_config("llm-local", {"base_url": "http://h:1"})
    assert st.resolve_stages(None, "parallel") == (local,)
    assert st.resolve_stages(None, "serial") == (local, api)


def test_stage_mode_comes_from_argument_then_env(monkeypatch):
    monkeypatch.delenv("PRIVYSCOPE_STAGE_MODE", raising=False)
    assert st.resolve_mode(None) == "serial"
    monkeypatch.setenv("PRIVYSCOPE_STAGE_MODE", "parallel")
    assert st.resolve_mode(None) == "parallel" and st.resolve_mode("serial") == "serial"
    with pytest.raises(ValueError):
        st.resolve_mode("fast")


def test_engine_and_cli_accept_stage_mode(fixture_rules):
    from privyscope._cli.args import build_parser

    eng = Privyscope(RegexFilter.from_yaml(fixture_rules), stages=[Reject(), Reject()], stage_mode="parallel")
    assert eng.redact(TEXT).detected_spans
    assert build_parser().parse_args(["redact", "--stage-mode", "parallel", "x"]).stage_mode == "parallel"

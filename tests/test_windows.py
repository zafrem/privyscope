"""Long input is read in overlapping windows; nothing past ``max_length`` goes untagged."""
import numpy as np
import pytest

from privyscope._core.bioes import Span
from privyscope._core.runtime import NerRuntime, _combine, _sentences, _windows

LABELS = ["O", "B-PER", "I-PER", "E-PER", "S-PER"]
CLS, SEP = 1, 2
FIRST, LAST = 10, 11  # the two tokens of a fake name


@pytest.mark.parametrize("n", [0, 1, 6, 7, 11, 12, 100, 1001])
def test_windows_keep_every_token_exactly_once(n):
    w = _windows(n, size=6, overlap=2)
    assert [i for _, _, a, b in w for i in range(a, b)] == list(range(n))
    assert all(s <= a and b <= e <= n and e - s <= 6 for s, e, a, b in w)


class Tokenizer:
    """One token per word; ``Ann Lee`` is the name."""

    is_fast, cls_token_id, sep_token_id = True, CLS, SEP

    def __call__(self, text, **kw):
        ids, offsets, at = [], [], 0
        for word in text.split():
            at = text.index(word, at)
            ids.append({"Ann": FIRST, "Lee": LAST}.get(word, 5))
            offsets.append((at, at + len(word)))
            at += len(word)
        return {"input_ids": ids, "offset_mapping": offsets}

    def decode(self, ids, **kw):
        return ""


class Session:
    def __init__(self):
        self.lengths = []

    def run(self, _, feed):
        ids = feed["input_ids"][0]
        self.lengths.append(len(ids))
        assert ids[0] == CLS and ids[-1] == SEP
        out = np.zeros((1, len(ids), len(LABELS)), dtype=np.float32)
        for t, i in enumerate(ids):
            out[0, t, {FIRST: 1, LAST: 3}.get(int(i), 0)] = 10.0
        return [out]


def runtime(max_length=10):
    r = NerRuntime.__new__(NerRuntime)
    r.labels, r.max_length = LABELS, max_length
    r.tokenizer, r.session = Tokenizer(), Session()
    return r


@pytest.mark.parametrize("at", range(0, 39))
def test_name_is_found_wherever_it_falls_including_across_a_cut(at):
    words = ["x"] * 40
    words[at:at + 2] = ["Ann", "Lee"]
    text = " ".join(words)
    r = runtime()
    spans, _ = r.predict(text, [0.0] * 6)
    assert [(s.label, text[s.start:s.end]) for s in spans] == [("PER", "Ann Lee")]
    assert max(r.session.lengths) <= r.max_length and len(r.session.lengths) > 1


def test_short_input_is_one_forward_pass():
    r = runtime()
    r.predict("hi Ann Lee", [0.0] * 6)
    assert r.session.lengths == [5]


def test_sentences_split_without_breaking_addresses_or_numbers():
    text = "Mail a.b@x.co now. Pi is 3.14!\n\n今日は。「はい。」次"
    assert [text[a:b].strip() for a, b in _sentences(text)] == [
        "Mail a.b@x.co now.", "Pi is 3.14!", "今日は。", "「はい。」", "次",
    ]


def test_combine_never_shrinks_either_reading():
    got = _combine([Span("PER", 0, 3), Span("LOC", 2, 9), Span("PER", 12, 14), Span("PER", 12, 14)])
    assert got == [Span("LOC", 0, 9), Span("PER", 12, 14)]


class ShyTokenizer(Tokenizer):
    """The name is only recognised when its sentence is read alone."""

    def __call__(self, text, **kw):
        enc = super().__call__(text, **kw)
        if "x." in text and "Ann" in text:
            enc["input_ids"] = [5] * len(enc["input_ids"])
        return enc


def test_name_missed_in_the_whole_text_is_found_in_its_sentence():
    r = runtime(max_length=50)
    r.tokenizer = ShyTokenizer()
    text = "x x. Ann Lee here"
    spans, _ = r.predict(text, [0.0] * 6)
    assert [text[s.start:s.end] for s in spans] == ["Ann Lee"]

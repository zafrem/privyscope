"""Tests for pluggable Stage-2 NER backends and Hugging Face tag decoding (core 0.4.0)."""
from __future__ import annotations

import json

import pytest

from privyscope import DEFAULT_LABEL_MAP, HuggingFaceNerBackend, Privyscope, Span
from privyscope._cli.args import build_parser
from privyscope._core.ner import (
    call_ner_backend,
    decode_token_tags,
    map_label,
    normalize_tag,
    resolve_ner_backend,
)
from privyscope._core.pipeline import SpanTrim
from privyscope._core.regex_filter import RegexFilter, RegexRule


class TestTagNormalization:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("O", ("O", "")),
            ("", ("O", "")),
            ("B-PER", ("B", "PER")),
            ("I-PS", ("I", "PS")),
            ("E-LOC", ("E", "LOC")),
            ("S-DATE", ("S", "DATE")),
            ("B_PS", ("B", "PS")),
            # Korean Naver/KMOU suffix BIO format
            ("PER-B", ("B", "PER")),
            ("PER-I", ("I", "PER")),
            ("LOC_B", ("B", "LOC")),
            ("LOC_I", ("I", "LOC")),
            ("PERSON", ("S", "PERSON")),
        ],
    )
    def test_normalize_tag(self, raw, expected):
        assert normalize_tag(raw) == expected

    def test_map_label_defaults_and_override(self):
        assert map_label("PS", DEFAULT_LABEL_MAP) == "PER"
        assert map_label("LC", DEFAULT_LABEL_MAP) == "LOC"
        assert map_label("PS_NAME", DEFAULT_LABEL_MAP) == "PER"
        assert map_label("LC_CUSTOM", DEFAULT_LABEL_MAP) == "LOC"
        assert map_label("OG", DEFAULT_LABEL_MAP) is None
        custom = {**DEFAULT_LABEL_MAP, "OG": "ORG", "DATE": None}
        assert map_label("OG", custom) == "ORG"
        assert map_label("DATE", custom) is None


class TestDecodeTokenTags:
    def test_prefix_bio_klue_style(self):
        # "김철수가 서울에 산다"
        tags = ["B-PS", "I-PS", "O", "B-LC", "O", "B-OG", "O"]
        scores = [0.95, 0.92, 0.99, 0.88, 0.99, 0.95, 0.99]
        offsets = [(0, 1), (1, 3), (3, 4), (5, 7), (7, 8), (9, 11), (0, 0)]
        spans = decode_token_tags(tags, scores, offsets, DEFAULT_LABEL_MAP, min_score=0.5)
        assert spans == [Span("PER", 0, 3), Span("LOC", 5, 7)]

    def test_suffix_bio_naver_style(self):
        tags = ["PER-B", "PER-I", "O", "LOC-B", "LOC-I"]
        scores = [0.9, 0.85, 0.99, 0.8, 0.75]
        offsets = [(0, 1), (1, 3), (3, 4), (5, 7), (7, 10)]
        spans = decode_token_tags(tags, scores, offsets, DEFAULT_LABEL_MAP, min_score=0.5)
        assert spans == [Span("PER", 0, 3), Span("LOC", 5, 10)]

    def test_min_score_threshold_filters_low_confidence(self):
        tags = ["B-PER", "I-PER", "O", "B-LOC"]
        scores = [0.40, 0.45, 0.99, 0.80]
        offsets = [(0, 2), (2, 4), (4, 5), (5, 8)]
        assert decode_token_tags(tags, scores, offsets, DEFAULT_LABEL_MAP, min_score=0.5) == [
            Span("LOC", 5, 8)
        ]
        assert decode_token_tags(tags, scores, offsets, DEFAULT_LABEL_MAP, min_score=0.3) == [
            Span("PER", 0, 4),
            Span("LOC", 5, 8),
        ]


class TestPluggableBackendIntegration:
    def test_custom_object_backend_with_regex_stopwords_and_trim(self):
        class StubNer:
            def __init__(self):
                self.seen_op = None

            def predict(self, text: str, operating_point=None):
                self.seen_op = operating_point
                return [
                    Span("PER", 0, 4),   # "김철수가" -> trimmed to "김철수"
                    Span("PER", 5, 7),   # "고객" -> dropped by stopword
                ]

        stub = StubNer()
        import re
        regex = RegexFilter([RegexRule(rule_id="phone", label="PHONE", pattern=re.compile(r"010-\d{4}-\d{4}"))])
        engine = Privyscope(
            regex_filter=regex,
            runtime=stub,
            operating_point="high_recall",
            stopwords={"고객"},
            span_trims=[SpanTrim(label="PER", after="", suffixes=("가",), min_keep=2)],
            stages=[],
        )
        res = engine.redact("김철수가 고객 010-1234-5678")
        assert stub.seen_op == "high_recall"
        assert res.redacted_text == "<PER>가 고객 <PHONE>"
        assert [(d.label, d.text) for d in res.detected_spans] == [
            ("PER", "김철수"),
            ("PHONE", "010-1234-5678"),
        ]

    def test_callable_backend_and_tuple_coercion(self):
        spans, mismatch = call_ner_backend(lambda text: [("PER", 0, 3)], "홍길동 010-0000-0000")
        assert spans == [Span("PER", 0, 3)]
        assert mismatch is False

    def test_resolve_hf_shorthand(self):
        backend = resolve_ner_backend("hf:Leo97/KoELECTRA-small-v3-modu-ner")
        assert isinstance(backend, HuggingFaceNerBackend)
        assert backend.model_name_or_path == "Leo97/KoELECTRA-small-v3-modu-ner"

    def test_resolve_unknown_backend_raises(self):
        with pytest.raises(ValueError, match="unknown NER backend"):
            resolve_ner_backend("nonexistent:foo")

    def test_cli_parses_ner_model_and_label_map(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PRIVYSCOPE_HOME", str(tmp_path))
        parser = build_parser()
        args = parser.parse_args(
            [
                "redact",
                "--lang",
                "ko",
                "--ner-model",
                "Leo97/KoELECTRA-small-v3-modu-ner",
                "--ner-label-map",
                '{"PS":"PER","LC":"LOC"}',
                "김철수",
            ]
        )
        assert args.ner_model == "Leo97/KoELECTRA-small-v3-modu-ner"
        assert json.loads(args.ner_label_map) == {"PS": "PER", "LC": "LOC"}

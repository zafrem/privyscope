"""Pluggable Stage-2 NER backend interface and Hugging Face adapter (core 0.4.0).

Any object with ``predict(text, operating_point=None) -> Sequence[Span]`` (or a
plain callable ``(text) -> Sequence[Span]``) can replace the built-in ONNX
``NerRuntime`` while keeping Stage-1 regex rules, stopwords, particle trimming,
merge rules, language routing, and optional LLM stages intact.

``HuggingFaceNerBackend`` adapts standard Hugging Face ``token-classification``
models (both prefix ``B-PER``/``I-PER`` and Korean-style suffix ``PER-B``/``PER-I``
tag schemes) without requiring PyTorch at import time.
"""
from __future__ import annotations

import inspect
import logging
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

from .bioes import Span, coalesce_adjacent
from .transitions import resolve_operating_point

log = logging.getLogger(__name__)

BACKEND_GROUP = "privyscope.ner_backends"

# Default mapping from common external NER label sets (KLUE, Naver/KMOU, KPF-BERT,
# CoNLL, WikiNEuRal, Piiranha, GLiNER) to privyscope's canonical 8-entity taxonomy.
DEFAULT_LABEL_MAP: Dict[str, str] = {
    # Person
    "PER": "PER",
    "PS": "PER",
    "PS_NAME": "PER",
    "PERSON": "PER",
    "PEOPLE": "PER",
    "NAME": "PER",
    "GIVENNAME": "PER",
    "SURNAME": "PER",
    "FIRSTNAME": "PER",
    "LASTNAME": "PER",
    # Location / Address
    "LOC": "LOC",
    "LC": "LOC",
    "LC_OTHERS": "LOC",
    "LCP": "LOC",
    "LCG": "LOC",
    "LCP_COUNTRY": "LOC",
    "LCP_PROVINCE": "LOC",
    "LCP_COUNTY": "LOC",
    "LCP_CITY": "LOC",
    "LCP_CAPITALCITY": "LOC",
    "LOCATION": "LOC",
    "GPE": "LOC",
    "ADDRESS": "LOC",
    "STREET": "LOC",
    "CITY": "LOC",
    "ZIPCODE": "LOC",
    "BUILDINGNUM": "LOC",
    # Date
    "DATE": "DATE",
    "DT": "DATE",
    "DT_YEAR": "DATE",
    "DT_MONTH": "DATE",
    "DT_DAY": "DATE",
    "DT_OTHERS": "DATE",
    "DATEOFBIRTH": "DATE",
    "DOB": "DATE",
    # Phone
    "PHONE": "PHONE",
    "TELEPHONENUM": "PHONE",
    "TEL": "PHONE",
    # Email
    "EMAIL": "EMAIL",
    # ID numbers
    "ID_NUM": "ID_NUM",
    "IDCARDNUM": "ID_NUM",
    "SOCIALNUM": "ID_NUM",
    "SSN": "ID_NUM",
    "PASSPORTNUM": "ID_NUM",
    "DRIVERLICENSENUM": "ID_NUM",
    "TAXNUM": "ID_NUM",
    # Bank / Account / Card
    "BANK": "BANK",
    "ACCOUNTNUM": "BANK",
    "CREDITCARDNUM": "BANK",
    "IBAN": "BANK",
    # Secret / Credentials
    "SECRET": "SECRET",
    "PASSWORD": "SECRET",
    "USERNAME": "SECRET",
}

OPERATING_POINT_THRESHOLDS: Dict[str, float] = {
    "high_recall": 0.30,
    "balanced": 0.50,
    "high_precision": 0.75,
}


@runtime_checkable
class NerBackend(Protocol):
    """Minimal protocol for a pluggable Stage-2 NER backend."""

    def predict(
        self, text: str, operating_point: Any = None
    ) -> Union[Sequence[Span], Tuple[Sequence[Span], bool]]:
        ...


def normalize_tag(tag: str) -> Tuple[str, str]:
    """Parse a token tag into ``(prefix, raw_label)``.

    Supports:
    - ``O`` / empty -> ``("O", "")``
    - Prefix BIO / BIOES: ``B-PER``, ``I-PS``, ``E-LOC``, ``S-PER``, ``B_PS``
    - Suffix BIO / BIOES (common in Korean NER): ``PER-B``, ``PER-I``, ``PS_B``
    - Bare entity label: ``PER``, ``PERSON`` -> ``("S", label)``
    """
    if not tag or tag == "O":
        return "O", ""
    for sep in ("-", "_"):
        if sep in tag:
            head, tail = tag.split(sep, 1)
            if head in ("B", "I", "E", "S") and tail:
                return head, tail
            base, suffix = tag.rsplit(sep, 1)
            if suffix in ("B", "I", "E", "S") and base:
                return suffix, base
    return "S", tag


def map_label(raw_label: str, label_map: Mapping[str, Optional[str]]) -> Optional[str]:
    """Map an external entity label to a privyscope label, or ``None`` to drop it."""
    if not raw_label:
        return None
    if raw_label in label_map:
        return label_map[raw_label]
    upper = raw_label.upper()
    if upper in label_map:
        return label_map[upper]
    # Handle fine-grained prefixes like "PS_NAME" or "LC_CITY" when only "PS"/"LC" is mapped.
    if "_" in upper:
        prefix = upper.split("_", 1)[0]
        if prefix in label_map:
            return label_map[prefix]
    return None


def decode_token_tags(
    tags: Sequence[str],
    scores: Sequence[float],
    offsets: Sequence[Tuple[int, int]],
    label_map: Mapping[str, Optional[str]],
    min_score: float = 0.5,
) -> List[Span]:
    """Decode per-token tags (prefix or suffix BIO/BIOES) into canonical ``Span``s."""
    spans: List[Span] = []
    cur_label: Optional[str] = None
    cur_start: Optional[int] = None
    cur_end: Optional[int] = None
    cur_scores: List[float] = []

    def flush() -> None:
        nonlocal cur_label, cur_start, cur_end, cur_scores
        if (
            cur_label is not None
            and cur_start is not None
            and cur_end is not None
            and cur_end > cur_start
            and cur_scores
            and (sum(cur_scores) / len(cur_scores)) >= min_score
        ):
            spans.append(Span(cur_label, cur_start, cur_end))
        cur_label = cur_start = cur_end = None
        cur_scores = []

    for tag, score, (s, e) in zip(tags, scores, offsets):
        if (s == 0 and e == 0) or e <= s:
            flush()
            continue
        prefix, raw_label = normalize_tag(tag)
        if prefix == "O":
            flush()
            continue
        mapped = map_label(raw_label, label_map)
        if mapped is None:
            flush()
            continue
        if prefix == "S":
            flush()
            if score >= min_score:
                spans.append(Span(mapped, s, e))
            continue
        if prefix == "B":
            flush()
            cur_label, cur_start, cur_end, cur_scores = mapped, s, e, [float(score)]
            continue
        if prefix in ("I", "E"):
            if cur_label == mapped:
                cur_end = max(cur_end, e) if cur_end is not None else e
                cur_scores.append(float(score))
            else:
                flush()
                cur_label, cur_start, cur_end, cur_scores = mapped, s, e, [float(score)]
            if prefix == "E":
                flush()
    flush()
    return coalesce_adjacent(spans)


def _coerce_spans(raw: Any) -> Tuple[List[Span], bool]:
    """Normalize a backend return value to ``(list[Span], decoded_mismatch)``."""
    mismatch = False
    items = raw
    if (
        isinstance(raw, tuple)
        and len(raw) == 2
        and isinstance(raw[1], bool)
    ):
        items, mismatch = raw
    out: List[Span] = []
    for item in items:
        if isinstance(item, Span):
            out.append(item)
        elif isinstance(item, tuple) and len(item) == 3:
            out.append(Span(str(item[0]), int(item[1]), int(item[2])))
        else:
            raise TypeError(
                f"NER backend must return Span or (label, start, end) tuples, got {type(item).__name__}"
            )
    return out, mismatch


def call_ner_backend(backend: Any, text: str, operating_point: Any = None) -> Tuple[List[Span], bool]:
    """Invoke either the built-in ONNX ``NerRuntime`` or any custom ``NerBackend`` / callable."""
    # Built-in ONNX NerRuntime uses 6-element Viterbi transition biases.
    if hasattr(backend, "default_biases"):
        offset = resolve_operating_point(operating_point)
        biases = [b + o for b, o in zip(backend.default_biases, offset)]
        return backend.predict(text, biases)

    if hasattr(backend, "predict"):
        fn = backend.predict
        sig = inspect.signature(fn)
        params = list(sig.parameters.values())
        accepts_op = any(
            p.name == "operating_point" or p.kind == inspect.Parameter.VAR_KEYWORD
            for p in params
        )
        raw = fn(text, operating_point=operating_point) if accepts_op else fn(text)
        return _coerce_spans(raw)

    if callable(backend):
        return _coerce_spans(backend(text))

    raise TypeError(
        f"ner backend must implement predict(text) or be callable, got {type(backend).__name__}"
    )


class HuggingFaceNerBackend:
    """Adapter for any Hugging Face ``token-classification`` model.

    PyTorch is imported lazily on first ``predict()`` call so ``privyscope`` remains
    torch-free for users who only run the built-in ONNX packs.
    """

    def __init__(
        self,
        model_name_or_path: str,
        *,
        label_map: Optional[Mapping[str, Optional[str]]] = None,
        use_default_label_map: bool = True,
        min_score: Optional[float] = None,
        device: str = "cpu",
        revision: Optional[str] = None,
        max_length: Optional[int] = None,
        stride: int = 64,
        trust_remote_code: bool = False,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        merged_map: Dict[str, Optional[str]] = dict(DEFAULT_LABEL_MAP) if use_default_label_map else {}
        if label_map:
            for k, v in label_map.items():
                merged_map[k] = v
                merged_map[k.upper()] = v
        self.label_map = merged_map
        self.min_score = min_score
        self.device = device
        self.revision = revision
        self.max_length = max_length
        self.stride = stride
        self.trust_remote_code = trust_remote_code
        self._tokenizer = None
        self._model = None
        self._id2label: Dict[int, str] = {}

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForTokenClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "HuggingFaceNerBackend requires PyTorch: pip install 'privyscope[hf]'"
            ) from exc

        kwargs: Dict[str, Any] = {"trust_remote_code": self.trust_remote_code}
        if self.revision:
            kwargs["revision"] = self.revision
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path, **kwargs)
        self._model = AutoModelForTokenClassification.from_pretrained(
            self.model_name_or_path, **kwargs
        )
        self._model.to(torch.device(self.device))
        self._model.eval()
        raw_id2label = getattr(self._model.config, "id2label", {}) or {}
        self._id2label = {int(k): str(v) for k, v in raw_id2label.items()}
        if self.max_length is None:
            model_max = getattr(self._model.config, "max_position_embeddings", 512) or 512
            # RoBERTa-style models reserve 2 extra positions beyond 512 (514).
            self.max_length = min(int(model_max), 512)

    def _resolve_threshold(self, operating_point: Any) -> float:
        if self.min_score is not None:
            return float(self.min_score)
        if isinstance(operating_point, str) and operating_point in OPERATING_POINT_THRESHOLDS:
            return OPERATING_POINT_THRESHOLDS[operating_point]
        return OPERATING_POINT_THRESHOLDS["balanced"]

    def predict(self, text: str, operating_point: Any = None) -> List[Span]:
        if not text or not text.strip():
            return []
        self._ensure_loaded()
        import torch
        from .runtime import _reconstruct_offsets, _windows

        threshold = self._resolve_threshold(operating_point)
        is_fast = getattr(self._tokenizer, "is_fast", False)
        enc = self._tokenizer(
            text,
            return_offsets_mapping=is_fast,
            add_special_tokens=False,
            truncation=False,
        )
        raw_ids: List[int] = list(enc["input_ids"])
        if not raw_ids:
            return []
        if is_fast and "offset_mapping" in enc:
            raw_offsets: List[Tuple[int, int]] = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
        else:
            raw_offsets = _reconstruct_offsets(text, self._tokenizer, raw_ids)

        cls_id = self._tokenizer.cls_token_id
        sep_id = self._tokenizer.sep_token_id
        special_budget = (1 if cls_id is not None else 0) + (1 if sep_id is not None else 0)
        body_max = max(16, int(self.max_length or 512) - special_budget)
        overlap = min(self.stride, body_max // 2)

        tags: List[str] = ["O"] * len(raw_ids)
        scores: List[float] = [0.0] * len(raw_ids)

        with torch.no_grad():
            for start, end, keep_from, keep_to in _windows(len(raw_ids), body_max, overlap):
                chunk_ids = raw_ids[start:end]
                prefix_len = 0
                if cls_id is not None:
                    chunk_ids = [cls_id] + chunk_ids
                    prefix_len = 1
                if sep_id is not None:
                    chunk_ids = chunk_ids + [sep_id]

                input_ids = torch.tensor([chunk_ids], dtype=torch.long, device=self._model.device)
                attention_mask = torch.ones_like(input_ids)
                logits = self._model(input_ids=input_ids, attention_mask=attention_mask).logits[0]
                probs = torch.softmax(logits, dim=-1)
                best_scores, best_ids = probs.max(dim=-1)
                best_scores_list = best_scores.cpu().tolist()
                best_ids_list = best_ids.cpu().tolist()

                for idx in range(keep_from, keep_to):
                    pos = prefix_len + (idx - start)
                    tags[idx] = self._id2label.get(int(best_ids_list[pos]), "O")
                    scores[idx] = float(best_scores_list[pos])

        return decode_token_tags(tags, scores, raw_offsets, self.label_map, min_score=threshold)


def resolve_ner_backend(
    spec: Any,
    *,
    label_map: Optional[Mapping[str, Optional[str]]] = None,
    device: str = "cpu",
    min_score: Optional[float] = None,
) -> Any:
    """Resolve a ``ner=`` argument into a backend instance.

    - ``None`` -> ``None`` (caller loads the built-in ONNX runtime)
    - ``"hf:<model_id>"`` -> ``HuggingFaceNerBackend("<model_id>", ...)``
    - ``"<registered_name>:<arg>"`` -> factory from ``privyscope.ner_backends`` entry points
    - Any backend object / callable -> returned unchanged
    """
    if spec is None:
        return None
    if isinstance(spec, str):
        if spec.startswith("hf:"):
            model_id = spec[3:].strip()
            if not model_id:
                raise ValueError("ner='hf:<model_id>' requires a non-empty Hugging Face model ID")
            return HuggingFaceNerBackend(
                model_id, label_map=label_map, device=device, min_score=min_score
            )
        # Check third-party entry-point backends under privyscope.ner_backends.
        from importlib.metadata import entry_points

        name, _, arg = spec.partition(":")
        try:
            eps = entry_points(group=BACKEND_GROUP)
        except TypeError:  # pragma: no cover
            eps = entry_points().get(BACKEND_GROUP, [])
        for ep in eps:
            if ep.name == name:
                factory = ep.load()
                return factory(arg, label_map=label_map, device=device, min_score=min_score) if arg else factory()
        raise ValueError(
            f"unknown NER backend {spec!r}; use 'hf:<model_id>' or pass a backend object/callable"
        )
    return spec

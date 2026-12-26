# privyscope

**Multilingual PII detection & masking engine** — the language-neutral core of the
[privyscope](https://github.com/zafrem) project.

🌐 **[Showcase & Interactive Docs](https://privyscope.codeforlife.dev/)**

Built for Chinese, Japanese and Korean (CJK) text first, where words are not separated by spaces, particles attach
directly to names, and Japanese mixes several scripts. Each language is a separate pack with its own model and rules;
English is supported as one of the five.

**Version 0.4.0** adds **pluggable Stage-2 NER backends**: keep the built-in ONNX packs as the zero-config default, or swap Stage 2 for any Hugging Face `token-classification` model (`--ner-model` / `ner="hf:..."`) or custom Python callable while keeping regex rules, checksum verification, particle trimming, and merging intact. Version 0.3.1 fixed many missed names and places in multi-sentence text, and 0.3.0 added `privyscope install`.

This package contains the engine (a two-stage hybrid pipeline: a regex filter plus
an optional ONNX BIOES/Viterbi NER stage), the `privyscope` console command, and the
code that loads **language packs**. It ships **no language data** on its own, so add at
least one language:

```bash
pip install privyscope
privyscope install ko en                 # also: zh-Hans zh-Hant

pip install 'privyscope[ja]'             # Japanese needs a tokenizer first
privyscope install ja

privyscope languages                     # what is available, and from where
privyscope uninstall ja                  # removes the pack and its model files
privyscope install ko                    # run again to update to the latest pack
```

`install` downloads the rules and the model from Hugging Face and records the exact revision, so later runs use the
same files. The packs do not change until you run `install` again. `uninstall` leaves Python packages in place and
prints the `pip uninstall` line for any that only that language needed.

Installing with pip still works (`pip install privyscope-ko`, `-ja`, `-en`, `-zh-hans`, `-zh-hant`). If a language is
installed both ways, the downloaded pack is used.

## Why privyscope?

Compared to traditional NER systems from 3-4 years ago, `privyscope` delivers significantly higher precision and robustness by employing several modern architectural advancements:

1. **BIOES Tagging:** Unlike the traditional BIO scheme, we use the BIOES (Begin, Inside, Outside, End, Single) scheme. This allows the model to explicitly learn span boundaries and single-token entities, which is critical for CJK languages where particles often follow PII entities without spaces.
2. **Constrained Viterbi Decoding:** Instead of making independent per-token decisions, we use a Viterbi decoder with learned transition biases. This ensures that the output sequence is always grammatically valid (e.g., an "Inside" tag can never follow an "Outside" tag), preventing fragmented or "broken" masking results.
3. **Domain-Adaptive MLM:** Before fine-tuning on PII extraction, we perform additional Masked Language Modeling (MLM) on a large-scale synthetic PII corpus. This "domain adaptation" phase allows the model to internalize the structural characteristics of PII (like API keys, ID numbers, and complex addresses) that are rarely seen in general-purpose datasets like Wikipedia.
4. **LLM-Augmented Synthesis:** We leverage LLMs and Faker to generate hundreds of thousands of high-fidelity synthetic PII sentences across various registers (formal, conversational, etc.). This massive increase in training variety ensures the model remains robust against novel contexts and diverse writing styles.

## One command, any combination of languages

The `privyscope` command lives **only** here in the core, so co-installed language
packs never collide over it (each pack only adds its own `privyscope_<lang>` data
package).

```bash
# one language installed → it's used automatically
privyscope redact "홍길동 010-1234-5678"

# several installed → auto-detected per text, or forced with --lang
privyscope redact "John Smith 555-123-4567"          # → English
privyscope redact --lang ko "Call 010-1234-5678"     # force Korean
privyscope --version                                  # lists installed languages
```

## In action

`privyscope redact` highlights every detected span in the source text, prints the
redacted output with each entity replaced by its label, and reports the span counts
by label — across languages, from the same command.

**English**

![privyscope redacting English text](images/privyscope-en.jpg)

**Korean**

![privyscope redacting Korean text](images/privyscope-ko.jpg)

**Japanese**

![privyscope redacting Japanese text](images/privyscope-ja.jpg)

**Chinese (Simplified)**

![privyscope redacting Simplified Chinese text](images/privyscope-zh-hans.jpg)

**Chinese (Traditional)**

![privyscope redacting Simplified Chinese text](images/privyscope-zh-hant.jpg)

## Accuracy

Each language pack is scored by **running the full pipeline** (regex + NER) over a
500-sentence sample of a held-out **real-text** validation set (disjoint from training by
text and by sentence skeleton: Wikipedia, news and social-media sentences, public-data and chat
dialogues, and, for English, LLM-written Nemotron-PII documents), using `typed`/**strict**
scoring (label **and** exact offsets must match). The earlier 0.93-0.99 figures came from a
template-generated validation set that was in-distribution; they have been retired and are
not comparable with these.

| Language | Pack | micro-F1 | PER | LOC | Other entities | Weakest entity |
|---|---|---|---|---|---|---|
| Chinese (Traditional) | `privyscope-zh-hant` | **0.872** | 0.91 | 0.81 | not labelled | LOC 0.81 |
| English | `privyscope-en` | **0.842** | 0.93 | 0.86 | DATE 0.94, EMAIL 1.00, ID_NUM 0.87, BANK 0.92, PHONE 0.85, SECRET 0.68 | SECRET 0.68 |
| Korean | `privyscope-ko` | **0.826** | 0.83 | 0.79 | DATE 0.56 (21 spans), PHONE 0.99 | LOC 0.79, PER 0.83 |
| Chinese (Simplified) | `privyscope-zh-hans` | **0.739** | 0.83 | 0.65 | not labelled | LOC 0.65 (precision 0.60) |
| Japanese | `privyscope-ja` | **0.716** | 0.86 | 0.61 | not labelled | LOC 0.61 (recall 0.54) |

Korean also scores **0.911** on a 500-sentence chat-dialogue hold-out (KDPII: PER 0.89, LOC 0.80,
PHONE 0.99, DATE 0.99, EMAIL 1.00, BANK 1.00, ID_NUM 0.87). The ja / zh sets label only names and
places, so other entities are not scored there. Simplified Chinese uses its pack default,
the recall-oriented `high_recall` operating point (`balanced` scores 0.654); every other pack
defaults to `balanced`. 500-row samples carry roughly +/- 0.02-0.04 of sampling noise per entity.

Per-entity strict F1 and the exact reproduction command
(`privyscope eval --lang <code> your_val.jsonl`) are in each pack's README. The open gaps are
ja and zh-Hans `LOC`, en `SECRET` / `PHONE` precision, and ko name and place boundaries.



## Python API

```python
from privyscope import Privyscope

# one language (explicit, or the sole one installed)
engine = Privyscope.from_pretrained(lang="ko")
engine.redact("홍길동의 전화번호는 010-1234-5678").masked_text   # "<PER>의 전화번호는 <PHONE>"

# multiple languages → route each text automatically
auto = Privyscope.auto()
auto.redact("John Smith 555-123-4567")    # English engine
auto.redact("홍길동 010-1234-5678")        # Korean engine
```

## Pluggable NER backends (core 0.4.0)

If you want to use a different Hugging Face `token-classification` model (for example a domain-specific or larger NER model) or your own NER engine, pass it to Stage 2 while keeping `privyscope`'s regex rules, checksums, stopwords, particle trimming, span merge, and optional LLM stages:

```bash
pip install 'privyscope[hf]'
privyscope redact --lang ko --ner-model Leo97/KoELECTRA-small-v3-modu-ner "김철수가 010-1234-5678로 연락했다"
privyscope redact --lang en --ner-model Babelscape/wikineural-multilingual-ner "John Smith lives in Seattle, 555-123-4567"
```

```python
from privyscope import HuggingFaceNerBackend, Privyscope, Span

# Hugging Face shorthand (supports prefix B-PER and Korean suffix PER-B tags)
engine = Privyscope.from_pretrained(lang="ko", ner="hf:Leo97/KoELECTRA-small-v3-modu-ner")

# Custom label_map / threshold
backend = HuggingFaceNerBackend("Babelscape/wikineural-multilingual-ner", min_score=0.5)
en_engine = Privyscope.from_pretrained(lang="en", ner=backend)

# Any custom callable or object returning Span(label, start, end)
custom = Privyscope.from_pretrained(lang="ko", ner=lambda text: [Span("PER", 0, 3)])
```

Natural-sentence benchmark (150 sentences, PER/LOC, Apple Silicon CPU, regex + NER):

| Lang | NER backend | Weight size | 1-sent F1 | 1-sent missed | 5-sent doc F1 | 5-sent missed | Median time |
|---|---|---|---|---|---|---|---|
| ko | Built-in ONNX (`privyscope-ko`) | 109 MB | 0.683 | **52 / 260** | **0.685** | **57 / 260** | 5.5 ms |
| ko | `Leo97/KoELECTRA-small-v3-modu-ner` | 56 MB | **0.708** | 85 / 260 | 0.635 | 109 / 260 | **2.9 ms** |
| ko | `monologg/koelectra-base-v3-naver-ner` | 449 MB | 0.616 | 91 / 260 | 0.604 | 90 / 260 | 10.3 ms |
| en | Built-in ONNX (`privyscope-en`) | 65 MB | 0.731 | 44 / 210 | 0.698 | **47 / 210** | **2.0 ms** |
| en | `dslim/bert-base-NER` | 433 MB | 0.685 | 65 / 210 | 0.648 | 68 / 210 | 10.3 ms |
| en | `Babelscape/wikineural-multilingual-ner` | 709 MB | **0.816** | **38 / 210** | **0.746** | 55 / 210 | 10.5 ms |

See [`docs/`](../docs) (in the repo) for the CLI reference, offline usage, the
output schema, fine-tuning, and the **multilingual use-case guide**.

## Optional LLM stages

The optional LLM check is the last step of the pipeline: it runs after the regex and model results are
merged, reviews only the spans the tagging model found, and drops the ones the LLM says are wrong. With no
LLM stage installed it does not run.

![The privyscope pipeline, with the optional LLM check after the merge](images/pipeline.svg)

![How the LLM check works: llm-local stays on your machine, llm-api sends text to an online provider](images/llm-stages.svg)

Two optional stages can double-check detections after the regex and model stages merge. Neither generates
text, and a stage that fails is skipped, so it never removes detections.

- `llm-local` (`privyscope-llm-local`): a model you run yourself (Ollama, vLLM, LM Studio, llama.cpp).
- `llm-api` (`privyscope-llm-api`): an online LLM API (OpenAI, Gemini or Claude). The API key is stored
  encrypted (OS credential store, else an encrypted vault file), never in a config file or environment variable.

```bash
privyscope stages list                       # known stages, whether installed, where config comes from
privyscope stages install llm-local          # pip install privyscope-llm-local
privyscope stages configure llm-local base_url=http://localhost:11434 model=qwen3.5:9b provider=ollama
privyscope stages configure llm-local --show
privyscope stages configure llm-api provider=claude model=<model id> consent=true
privyscope stages key llm-api set claude     # hidden prompt; stored encrypted, never in a file or env var
privyscope redact --no-stages "..."          # skip installed stages for one run
privyscope redact --stage-mode parallel "..." # run the stages at once instead of one after another
```

`stages configure llm-api` refuses `api_key=`, `token=`, `secret=`, `password=` and `key=` (exit code 2, nothing is
written): the key goes in through `stages key llm-api set`. `llm-local`'s optional `api_key` (a bearer token for
a server you run) is still accepted.

**Serial or parallel.** With both stages configured, they run one after the other by default (`serial`): the second
sees what the first left, so a detection is removed if **either** model rejects it. In `parallel` mode they get the
same detections at the same time and one is removed only if **both** reject it, which masks more and takes as long
as the slower model. Set it with `--stage-mode`, `Privyscope.from_pretrained(stage_mode="parallel")` or
`PRIVYSCOPE_STAGE_MODE`. Parallel mode leaves out stages that are not configured. With `llm-api`, every candidate
is sent to the provider in this mode.

The encrypted-vault fallback (`--backend file`, used where there is no OS keychain) asks for its passphrase in the
terminal. With no terminal (a server, CI) it reads `PRIVYSCOPE_VAULT_PASSPHRASE`. That variable holds the
passphrase, **not** the API key, but anyone who can read it can open the vault, so prefer the OS keychain where
you have one.

`configure` writes `KEY=VALUE` options (parsed as YAML) to `~/.config/privyscope/stages/<name>.yaml`
(`$PRIVYSCOPE_HOME` overrides the directory). The core passes that file to the stage through the stage's own
config variable (`PRIVYSCOPE_LOCAL_LLM_CONFIG`, `PRIVYSCOPE_LLM_API_CONFIG`); a variable you set yourself wins.
Option names are the stage's own, see its README. In Python, `Privyscope.from_pretrained(stages=[...])` uses
exactly those stages and `stages=[]` disables them. A stage is any object with
`refine(text, spans, regex_spans)`, registered under the `privyscope.stages` entry-point group.

## Stage 1: the regex filter

Stage-1 rules are compiled from the
[pii-pattern-engine](https://github.com/zafrem/pii-pattern-engine) ruleset, which each
language pack vendors as a submodule and compiles into its `regex_rules.yaml` at build time.

Beyond a pattern, a rule may name a **verification function** — a checksum or dictionary
validator that a match must pass before it becomes a span:

```yaml
- id: rrn_01
  label: ID_NUM
  pattern: '(?<![A-Za-z0-9])(?:[0-9]{2}[01][0-9][0-3][0-9]-?[1-4][0-9]{6})(?![A-Za-z0-9])'
  priority: 100
  verify: kr_rrn_valid      # must pass, or the match is discarded
```

This is what keeps high-recall patterns usable: `900101-1234568` has a valid RRN checksum and
is redacted, while `900101-1234567` does not and is left alone. The validators are vendored
into `privyscope/_core/_vendor/` by `scripts/vendor_verification.py` (run automatically by
`setup.py`), and resolved by name in `privyscope._core.verification`.

Verification **fails open**: an unknown function name, or one that raises, keeps the match.
For a redaction engine, over-redacting is safer than silently dropping PII.

## Writing a language pack

A language pack is tiny: a package that ships two YAML files
(`regex_rules.yaml`, `entity_config.yaml`) and registers a `LanguagePlugin` under
the `privyscope.languages` entry-point group.

```python
# privyscope_xx/__init__.py
from privyscope import Privyscope, LanguagePlugin, __version__

LANG = LanguagePlugin(
    code="xx", display_name="Example", default_repo="org/privyscope-xx",
    package="privyscope_xx", scripts=("Latin",), default_base_model="roberta-base",
)
```

```toml
# pyproject.toml
[project]
dependencies = ["privyscope>=0.2.0"]

[project.entry-points."privyscope.languages"]
xx = "privyscope_xx:LANG"
```

## License

Apache-2.0. See [LICENSE](LICENSE).

---

[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-ffdd00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black)](https://buymeacoffee.com/zafrem)

References: [Notes (EN)](https://codeforlife.dev/ner-based-pii-openai-privacy-filter-analysis/) · [Notes (KO)](https://codeforlife.dev/ner-%ea%b0%9c%ec%9d%b8%ec%a0%95%eb%b3%b4-%eb%b9%84%ec%8b%9d%eb%b3%84%ed%99%94-%ea%b8%b0%ec%88%a0-openai-privacy-filter-privyscope/) · [codeforlife.dev](https://codeforlife.dev/)



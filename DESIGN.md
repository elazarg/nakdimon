# Nakdimon v2 — Design

Status: released architecture for v2.0.0. The initial Transformer-first proposal
was tested and superseded by the size-matched recurrent model. See RESEARCH.md
for the experiment history and validation-selected checkpoints.

## 1. The contract (what v2 preserves)

1. **IO**: undotted Hebrew text in → the same text with niqqud/dagesh/sin layered on,
   `remove_niqqud(output)` round-trips to the (cleaned) input modulo whitespace collapsing.
2. **IO shape**: per-character classification with three independent heads —
   niqqud, dagesh, sin — decoded by argmax. Deterministic, O(n), alignment by
   construction. Deliberately **not** a seq2seq/LLM formulation: generative models
   can drop/insert letters and, empirically, produce nikud that is "too good" —
   normative, ktiv-haser-flavored conventions rather than this project's register
   (see §6, *output convention*).
3. **Standalone**: no dictionary, no morphology, no network at inference time.
4. **JS-executable**: the same model artifact runs fully client-side in a browser.

Everything else — frameworks, formats, training recipe, repo layout — is replaced.

## 2. System shape

One compiled model artifact (ONNX), thin runtimes, and a machine-readable spec
as the single source of truth for the text layer:

```
spec/
  hebrew.json          # normalization, inventories, decomposition rules, mark order
  golden/*.json        # byte-exact vectors every runtime must reproduce
  tools/generate_spec.py  # generated the spec FROM the v1 code (the oracle)
packages/
  nakdimon/            # (py)  runtime: onnxruntime + a few hundred lines; `diacritize` CLI
  nakdimon-js/         # (ts)  same text layer + onnxruntime-web wrapper; npm package
  nakdimon-train/      # (py)  PyTorch: model, export, data pipeline, ablations
models/                # local research artifacts (ignored by Git)
web/                   # static demo built on nakdimon-js
```

- **ONNX is the inference format.** Python (`onnxruntime`), browser WASM (`onnxruntime-web`) and Node
  (`onnxruntime-node`) consume the identical file. WebGPU is not a verified
  backend for this recurrent release. The `.keras`
  runtime path, TF.js shards (`model_js/`), and conversion shims are gone.
- **PyTorch replaces TensorFlow** for research. `torch.onnx.export` with dynamic
  axes replaces the tf2onnx script and the tf-keras compatibility shims; the
  Python-version ceiling disappears.
- **Runtimes are ports of a spec, not of each other.** CI runs the same golden
  vectors against Python and TS; drift is a test failure, not a code comment
  ("make sure to be consistent with JS").

## 3. The spec and what v1 actually does (findings)

`spec/hebrew.json` was generated from the v1 code with every claim asserted
against it. Non-obvious facts now recorded explicitly:

- **Final letters are first-class vocabulary.** `normalize()` passes ךםןףץ
  through unchanged (they are in `VALID_LETTERS`); the `ENDINGS_TO_REGULAR`
  fold was dead code. The model has always seen finals as distinct ids.
- **The niqqud encode/decode asymmetry.** v1's `CharacterTable` contains PATAH
  twice (decode indices 9 and 15). Dict-overwrite made *encoding* always produce
  15, so the trained model predicts 15 and index 9 is dead. Any runtime loading
  a v1-inventory model must encode patah as 15. Captured as
  `inventories.v1.niqqud.encode_overrides`.
- **U+05BA (holam haser for vav)** sits in the v1 inventory but essentially never
  occurs in data. v2 drops the class and folds it to holam during data prep.
- **v1 mark order is not NFC; v2 is NFC-native.** v1 emitted
  dagesh → sin-dot → niqqud, but Unicode canonical order is niqqud (ccc 10–20)
  < dagesh (21) < shin/sin dots (24/25), and NFC-ordered text *crashes* v1's
  strict parser. Rather than enshrine the wart, v2 fixes it globally: **emit NFC
  canonical order** (a fixpoint — Hebrew presentation forms are composition
  exclusions, so NFC is a pure reorder and any standards-compliant pipeline
  leaves our output untouched), **parse marks in any order** (last-wins per
  channel), and compare text in metrics via decomposed form, never raw strings.
  The model is unaffected (marks are labels, not input). Legacy corpora and
  test sets stay in v1 order until v1 tooling retires — the v2 parser reads
  both — and are NFC-normalized in Phase 4.
- **Digit rule.** v1 used `str.isdigit()` (which matches some non-Nd chars like
  '²'); v2 restricts to Unicode category Nd. The only intentional normalization
  divergence; listed in the spec.

## 4. Inventories and qamats qatan

Models declare their inventory in a sidecar model card; the runtime assumes nothing.

- **v1** (16 niqqud classes incl. the dead duplicate): used by the original
  model in `spec/fixtures/NakdimonV1.onnx`, retained for compatibility tests.
- **v2** (15 classes): duplicate removed, U+05BA dropped, **qamats qatan (U+05C7)
  added as a first-class label**.

Qamats qatan is in because it is genuinely useful (TTS, reading aids) and cheap at
the model level — but the *data* is the hard part: existing corpora type it as
plain qamats. The plan:

1. Relabel the modern corpora through Dicta's nakdan with `keepqq: true`
   (the v1 fetcher already passes `keepqq: false` — the switch literally exists),
   projecting only the qamats→qamats-qatan substitutions back onto the gold text
   so nothing else changes. Tokens where the teacher disagrees with gold on
   anything *other* than qq are left untouched.
2. Spot-check a sample (qq is rare enough that manual review of the full
   substitution list is feasible).
3. Until a corpus snapshot passes that pipeline, training folds U+05C7 → qamats
   and the class is present-but-untrained. Evaluation always reports the folded
   metrics too, so v2 numbers stay comparable with v1 and published results.

## 5. Released model

The release uses two bidirectional LSTMs with summed directions, 400-dimensional
embeddings and hidden states, a dense layer, and the same three classification
heads. It has 5,319,222 parameters and a 21,287,770-byte float32 ONNX artifact.
Right-padded sequences are packed during PyTorch training; export uses standard
ONNX recurrent operators. There is no dictionary or language-specific decoding.

The 6.39M-parameter convolution/Transformer model remains available as an
experimental baseline in `model.py`/`train.py`. Its tested recipes did not match
the recurrent candidate. Quantized variants, large-scale pretraining, distillation
and the earlier <=8 MB download target are not features of this release.

## 6. Training and data

The released candidate uses a bounded corpus curriculum: one premodern, two
automatic and three modern epochs at length 80/batch 128, followed by three
modern continuation epochs at length 256/batch 32. Adam, gradient clipping and
EMA are conventional supervised-training components. Raw and EMA checkpoints
are selected by macro word accuracy on 36 overlap-audited validation documents;
inference context is fixed before test scoring. RESEARCH.md records all rates,
seeds, selected epochs, data hashes and the non-pristine benchmark limitations.

Pretraining, silver-label generation and qamats-qatan relabeling are separate
experimental tools. None is required to reproduce the released training recipe.

**Output convention — the "full script" constraint.** The corpus register is
modern **ktiv male** spelling with diacritics layered onto the letters *as
written*. Normative nikud implies different spelling (ktiv haser: מילים→מִלִּים),
meteg, fuller marking. LLMs and dictionary-driven tools drift toward that
register — output that is "too correct" for this dataset and breaks the
alignment contract. Therefore every teacher goes through a **convention
projector** (`nakdimon_train.data.conventions`):

- *Alignment projection*: teacher output is aligned to the exact input letter
  sequence; a token whose letters differ from the input (inserted/removed
  matres lectionis, respelled words) is **rejected**, not repaired.
- *Convention normalization*: the mark-level rewrites v1 applied ad-hoc to Dicta
  output are handled by a named transform shared by silver/qq tools. Broad
  qamats/vav rewrites were found to corrupt consonantal vavs and are disabled
  by default; letter preservation alone does not justify changing vowels.

## 7. Inference

- Sliding **128-character windows, 64 overlap, center-stitching**: each character
  takes its prediction from the window where it is most central. Parameters live
  in the required model card; the release uses the v2 inventory.
- **v1-compat mode**: the preserved v1 fixture is served as v1 did
  (single 10000-char window, zero-padded to full width — the bidirectional pass
  reads padding, so padding is behaviorally load-bearing). `predict_v1.json`
  golden-pins this byte-for-byte, with outputs stored in NFC: v2 runtimes emit
  NFC natively, so equality against raw v1 output holds only after NFC on both
  sides.
- Heads are consulted only where `can_niqqud/can_dagesh/can_sin` allow.
- No server. Python CLI + library; browser fully client-side. A FastAPI
  one-liner can live in `examples/` for whoever wants HTTP.

## 8. Evaluation and release checks

DEC/CHA/WOR/VOC and OOV metrics are implemented in `nakdimon-train`. Gold and
reference artifacts are frozen before evaluation, and paired comparisons guard
text alignment. The release preserves exact v1 compatibility goldens while also
testing the new default model, model-card handling and Python/JavaScript parity.
Python wheel installation is tested outside the checkout; the tag publisher runs
CI and checks tag/package-version agreement before uploading to PyPI.

The old TensorFlow runtime/training tree is preserved at `v0.2.1`; the exact paper
snapshot is `naacl-2022`. See V1_REPLICATION.md. The JavaScript distribution is a
GitHub release archive; npm-registry publication and live-site deployment are
separate from this package release.

**Metrics parser note.** v1's positional grammar mis-parses a double-dagesh
emission glitch present in some archived system outputs; the port reproduces it
(`tokens.decompose_legacy`, `legacy=True`) solely to pin `metrics_v1.json`.
Default metrics use the order-tolerant parser and sorted iteration
(`metrics_v2.json`) — values are NFC-invariant, verified by re-running after
the corpus normalization. **Multi-vowel letters** (ketiv/qere composites like
ירושָׁלִַם) are the one case where NFC changes a last-wins parse; such files are
left in legacy order rather than silently altered.

## 9. Open research items

- Teacher licensing for silver data at scale (Dicta ToS for bulk labeling).
- Qamats qatan relabel QA protocol and acceptance threshold (§4).
- Whether the spec eventually *generates* the table modules instead of testing
  them (start with testing; generate only if drift actually happens).
- npm package name (`nakdimon` vs scoped) — decide before first publish.

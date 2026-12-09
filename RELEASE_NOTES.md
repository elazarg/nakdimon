# Nakdimon 2.0.0

Nakdimon 2.0 modernizes the runtime and research stack and ships the new model
trained on the corrected Hebrew corpus. The model keeps the original scale:
5,319,222 parameters and a 21.3 MB ONNX file.

## Install

```sh
python -m pip install nakdimon==2.0.0
diacritize input.txt -o output.txt
```

Python 3.12+ is supported. Runtime inference needs ONNX Runtime and NumPy;
TensorFlow and PyTorch are not runtime dependencies. The wheel includes the
model and its required model card.

The JavaScript package is an installable GitHub release archive, not an npm
registry publication:

```sh
npm install https://github.com/elazarg/nakdimon/releases/download/v2.0.0/nakdimon-2.0.0.tgz onnxruntime-node
```

Download `Nakdimon.onnx` and `Nakdimon.onnx.json` together. Pass the card to
`createDiacritizer`; the static demo archive handles that automatically.

## What changed

- A new supervised BiLSTM model, trained with Adam and EMA on the corrected
  corpus. No dictionary, linguistic decoding rules or network service at inference.
- Shared Python/TypeScript text specification, NFC output and full-spelling
  preservation, with legacy v1 compatibility fixtures kept separately.
- Reviewed mark-only corpus fixes with exact-span provenance. Four incomplete
  stories remain excluded from training.
- A PyTorch research package, content-verified data caches, audited validation
  selection, frozen benchmark gold and model artifacts, and paired comparisons.
- Correct model-card handling in the browser/JavaScript runtime and verified
  wheel installation outside the source checkout.

## Evaluation

On the corrected 110-document benchmark, macro word accuracy is **90.32%**,
compared with **89.70% for released v1** and **90.09% for the previous research
candidate**. The gain over v1 is +0.62 percentage points, with a 95% paired
bootstrap interval of +0.20 to +1.05. The smaller gain over the previous candidate
remains inconclusive. Original-gold and known-overlap-exclusion analyses preserve
those conclusions.

This is a previously seen, model-audited benchmark with one training seed;
it is not a pristine held-out or causal test of corpus correction. Full metrics,
training budgets, source/corpus hashes and limitations are in
[RESEARCH.md](https://github.com/elazarg/nakdimon/blob/v2.0.0/RESEARCH.md).

## V1 and paper replication

The README now prominently links a
[tested v1 replication guide](https://github.com/elazarg/nakdimon/blob/v2.0.0/V1_REPLICATION.md).
Use `nakdimon==0.2.1` to run the original model on modern Python. The immutable
`naacl-2022` tag preserves the paper's original TensorFlow training code and
pretrained H5 model with the original corpus revision. The guide distinguishes
that historical environment from the modernized v1 package and v2.

## Migration and assets

The Python API is `nakdimon.diacritize(text)` and the file/stdin CLI is
`diacritize`. Training/evaluation commands live in `nakdimon-train`; legacy
`nakdimon train` and `nakdimon results` belong to v1. Predictions and corpus gold
have changed, so retain model/corpus revisions when comparing scores.

Assets include the Python wheel/source distribution and signatures, JavaScript
archive, ONNX model/card, static browser demo, research summary and checksums.
Publishing this package release does not deploy or replace the live website.

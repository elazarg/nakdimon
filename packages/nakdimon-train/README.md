# nakdimon-train

PyTorch training, corpus preparation, evaluation and ONNX export for Nakdimon.
The released v2 model is a **5.32-million-parameter bidirectional LSTM** trained
on the corrected corpus. The Transformer remains an experimental alternative.

Run every command below from the repository root. See [RESEARCH.md](../../RESEARCH.md)
for the recorded recipes, complete results and limitations, and the
[v1 replication guide](../../V1_REPLICATION.md) for the original model and paper
snapshot. The v2 recipe and corrected labels are not an exact paper reproduction.

## Setup

Initialize the corpus at the revision pinned by the release:

```sh
git submodule update --init --recursive
uv sync --package nakdimon-train --extra cuda --extra dev --python 3.13
uv run --no-sync python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
```

The current `experiments` runner **requires CUDA**: it does not have a CPU/device
option. The CUDA extra selects CUDA 12.6 wheels for Windows or Linux; the NVIDIA
driver must support that runtime. Use `--no-sync` for subsequent commands, or
keep supplying `--extra cuda`, so uv retains the chosen PyTorch backend.

For CPU-only export, metrics, tests or the experimental Transformer runner, use
`uv sync --package nakdimon-train --extra cpu --extra dev` instead. Choose one
backend; the `cpu` and `cuda` extras are mutually exclusive.

## Reproduce the released recurrent recipe

Use a fresh output directory for each run. The commands below use
`models/replication`; existing same-plan checkpoints or logs are refused.

```sh
uv run --no-sync python -P -m nakdimon_train.split_audit --root . --out models/replication/split-audit.json --minimum-containment-chars 100
uv run --no-sync python -P -m nakdimon_train.experiments --plan lstm --out models/replication
uv run --no-sync python -P -m nakdimon_train.experiments --plan continuation --out models/replication
```

The split audit excludes development documents with detected training overlap.
The release retained 36 development documents; this is an overlap check, not
proof that their sources are statistically independent. The four quarantined
stories are outside the training groups. Content hashes bind the encoded caches
to the current corpus, text parser and inventory.

The finite training budget is:

| Stage | Corpus passes | Training window / batch | Development window / overlap |
|---|---|---:|---:|
| Scratch | 1 premodern, 2 automatic, 3 modern | 80 / 128 | 80 / 10 |
| Continuation | 3 modern | 256 / 32 | 128 / 64 |

The scratch run starts from random weights with seed 2. It uses Adam, the
recorded v1-style epoch schedule and exponential moving average (EMA) weights.
Raw and EMA checkpoints are evaluated after each epoch using macro word accuracy
(WOR). The continuation starts from `lstm-reset-best.pt` in the same output
directory, with fresh optimizer/EMA state and learning rates `3e-4`, `1e-4`,
`3e-5`. It stops after three epochs, even if the last score is still improving.

On the recorded GTX 1660 Ti run, both stages plus development evaluation took
12 minutes 43 seconds; process startup brought that to about 13 minutes.
Cache construction, export and benchmark inference are additional work. This is
an observed example on one machine, not a cross-hardware timing guarantee.

### Select weights before looking at test scores

The continuation runner chooses its best checkpoint independently of the scratch
incumbent. **Do not automatically promote `lstm-long-best.pt`.** Rescore the
scratch incumbent at the same fixed 128/64 setting and retain it if continuation
does not improve WOR. Do not reuse the scratch checkpoint's stored 80/10 score
for this comparison.

After both plans finish, save the following as `models/replication/select.py`
and run it from the repository root:

```python
import json
import shutil
from pathlib import Path

import torch
from nakdimon_train import experiments
from nakdimon_train.context_sweep import load_model

run = Path("models/replication").resolve()
if (run / "selection.json").exists() or (run / "selected.pt").exists():
    raise RuntimeError("selection already exists; keep the original record")
torch.set_num_threads(4)
experiments.OUT = run
model, _, _ = load_model(run / "lstm-reset-best.pt")
incumbent = experiments.Validation().score(model, "incumbent-128-64", 128, 64)
continuation = torch.load(
    run / "lstm-long-best.pt", map_location="cpu", weights_only=True
)["experiment"]
assert (continuation["validation_window"], continuation["validation_overlap"]) == (128, 64)
selected = run / (
    "lstm-long-best.pt"
    if continuation["validation"]["wor"] > incumbent["wor"]
    else "lstm-reset-best.pt"
)
record = {
    "selection_metric": "audited development macro WOR",
    "inference": {"window": 128, "overlap": 64},
    "scratch_at_128_64": incumbent,
    "continuation": continuation,
    "selected_checkpoint": str(selected),
    "test_scores_used_for_selection": False,
}
(run / "selection.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
shutil.copyfile(selected, run / "selected.pt")
print(selected)
```

```sh
uv run --no-sync python -P models/replication/select.py
```

This procedure selected continuation epoch-3 EMA for the release. A fresh run
may select another checkpoint; preserve the measured development decision rather
than copying that outcome. The selected training trajectory can therefore differ
in length between runs.

### Freeze, export and test

Freeze the selected checkpoint, inference settings, corrected test gold and
selection evidence before scoring the test set:

```sh
uv run --no-sync python -P -m nakdimon_train.finalize_experiment freeze --checkpoint models/replication/selected.pt --window 128 --overlap 64 --selection-dir models/replication --expected-dir hebrew_diacritized/test_modern --out models/replication/final
uv run --no-sync python -P -m nakdimon_train.finalize_experiment benchmark --out models/replication/final
```

`freeze` creates `NakdimonV2.onnx` and its required `.onnx.json` model card,
copies the evidence/gold, hashes the inputs and verifies dynamic-shape
PyTorch/ONNX parity. `benchmark` compares the frozen candidate against the
original v1 fixture at `spec/fixtures/NakdimonV1.onnx`; it does not use the newly
bundled v2 model as the v1 reference. It refuses changed frozen inputs or a stale
benchmark output directory.

To include an earlier research model, pass `--prior-model path/to/prior.onnx`
to **freeze**, before scoring. Its model card should be beside it. This adds
`PreviousCandidate` and a paired comparison against that model. It is optional
for reproducing the new training run.

The corrected corpus test and the paper's `tests/new/expected` have identical
inputs but different annotations. Always report the gold revision. For the
release, known training overlaps were `kol/2.txt` and `kol/4.txt`; both full and
108-document results were reported. The benchmark has been observed before and
was inspected during the corpus audit, so it is not a pristine unseen test set.
Do not evaluate these models on `tests/dicta`: the Dicta corpus is in training.

If all three systems were frozen/scored, the recorded sensitivity analyses can
be repeated with:

```sh
uv run --no-sync python -P research/corrected_corpus_sensitivity.py --final models/replication/final
```

That helper checks identical model inputs before reusing predictions for original
gold and the fixed overlap exclusions. It is specific to the recorded 110-document
benchmark and requires all three systems. It does not change model selection.

## Implementation and export checks

```sh
uv run --no-sync python -m pytest packages/nakdimon/tests packages/nakdimon-train/tests -q
npm --prefix packages/nakdimon-js ci
npm --prefix packages/nakdimon-js test
node research/check_export_js.mjs models/replication/final
```

The final command checks the new export against the frozen Python examples using
the JavaScript runtime, including empty input and text crossing window boundaries.
Keep the ONNX file and its model card together when using the model elsewhere.

## Experimental Transformer training and resume

`nakdimon_train.train` builds the Transformer, **not the released BiLSTM**. Its
resumable optimizer checkpoints and mixture sampler are useful for separate
experiments. A small smoke run works on CPU or CUDA:

```sh
uv run --no-sync python -P -m nakdimon_train.train --smoke --device cpu --steps 20 --out models/transformer-smoke.pt
```

The default `v1` recipe visits one premodern, two automatic and three modern
corpus epochs with 80-character windows and batch size 128. This matches a corpus
exposure budget; it does not reproduce the recurrent architecture or its complete
optimization recipe:

```sh
uv run --no-sync python -P -m nakdimon_train.train --device cuda --eval-batch-size 64 --checkpoint-every 200 --log-every 50 --out models/transformer.pt
uv run --no-sync python -P -m nakdimon_train.train --resume models/transformer.pt --device cuda --out models/transformer.pt
```

These checkpoints include optimizer/schedule state, completed updates and random
states, and are replaced atomically. Resume preserves the saved schedule. Device,
micro-batch size, evaluation batch size and logging/checkpoint intervals may be
changed; old model-only checkpoints can be exported but cannot resume optimizer
state. The recurrent `experiments` plans above do not offer this resume interface.

For a replacement-sampling experiment, explicitly choose `--recipe mixture
--steps N`; its final 15% of updates use modern data. Choose the exposure budget
before launching: 30,000 updates at length 1,024 is about two billion padded
character positions. `--micro-batch-size` reduces memory while preserving the
effective batch size. Undotted pretraining and teacher labeling are separate
experiments, not prerequisites for the released supervised recipe.

Export a Transformer checkpoint with:

```sh
uv run --no-sync python -P -m nakdimon_train.export models/transformer.pt models/Transformer.onnx
```

The export command alone does not choose weights or run a benchmark. Use a stated
development criterion and retain corpus/model provenance for each experiment.

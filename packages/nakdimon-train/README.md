# nakdimon-train

PyTorch training, evaluation, pretraining, corpus preparation and ONNX export
for Nakdimon v2. See `../../DESIGN.md` for the architecture and research plan.
Run the commands below from the repository root.

## Setup

```sh
git submodule update --init --recursive
uv sync --package nakdimon-train --extra cpu --extra dev
```

Choose one PyTorch backend: `cpu` above, or `cuda` for an NVIDIA GPU on Windows or Linux.
The CUDA extra selects CUDA 12.6 wheels (the driver must support CUDA 12.6):

```sh
uv sync --package nakdimon-train --extra cuda --extra dev --python 3.13
uv run --no-sync python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
```

Use `--no-sync` for subsequent commands, or keep passing `--extra cuda`, so uv
does not remove the selected PyTorch backend.

## Train

First exercise the training path with a small model and corpus:

```sh
uv run --no-sync python -m nakdimon_train.train --smoke --device cuda --steps 20 --out models/smoke.pt
```

The default baseline matches v1's corpus exposure: one premodern epoch, two
automatic epochs and three modern epochs, using 80-character windows and batches
of 128. Each epoch visits every window once in a seeded shuffle, including its
final partial batch. The update count is derived from the actual corpus sizes.
Validation is held out. Start here and evaluate before increasing the budget:

```sh
uv run --no-sync python -m nakdimon_train.train --device cuda --eval-batch-size 64 --checkpoint-every 200 --log-every 50 --out models/v2-gpu.pt
```

The full v2 architecture is retained. This recipe uses the existing premodern,
automatically dotted and modern corpora; additional undotted-data
pretraining and teacher labeling are separate stages, not prerequisites for
this baseline. Qamats qatan remains folded until reviewed labels are available.

For a separate mixture experiment, explicitly select `--recipe mixture --steps N`;
that sampler uses replacement and spends its last 15% of updates on modern data.
Longer `--window` settings increase attention cost. Benchmark and choose an
exposure budget before launching them; 30,000 updates at length 1,024 is about
two billion character positions and is not a comparable v1 baseline.
`--micro-batch-size` can reduce GPU memory while preserving the effective batch.

Checkpoints are replaced atomically and include the optimizer, learning-rate
schedule, completed step and random states. Resume after an interruption with:

```sh
uv run --no-sync python -m nakdimon_train.train --resume models/v2-gpu.pt --device cuda --out models/v2-gpu.pt
```

The saved training schedule is preserved. Device, micro-batch size, evaluation
batch size and logging/checkpoint intervals can be changed when resuming.
Older model-only checkpoints support export but cannot resume an optimizer run.

## Export and verify

```sh
uv run --no-sync python -m nakdimon_train.export models/v2-gpu.pt models/NakdimonV2.onnx
uv run --no-sync python -m pytest packages/nakdimon/tests packages/nakdimon-train/tests -q
```

Export produces a single ONNX file plus a JSON model card recording the training
window, inventory and hash. The tests exercise restart continuity, accumulation,
dynamic ONNX output parity, text/spec goldens and the original model's inference.
Evaluate final model predictions against `tests/new`; the validation corpus is
for development. Do not evaluate this mixture on `tests/dicta` because it includes
that corpus in training.

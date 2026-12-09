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

The full recipe uses 30,000 optimizer steps, an effective batch of 64 and
1,024-character windows. `--micro-batch-size` splits each batch into smaller
GPU allocations without changing the token-weighted loss. Start conservatively
on a 6 GB GPU and measure memory and throughput before a long run:

```sh
uv run --no-sync python -m nakdimon_train.train --device cuda --micro-batch-size 2 --eval-batch-size 2 --checkpoint-every 100 --log-every 10 --out models/v2-gpu.pt
```

The last 15% of steps use only the modern group. This recipe uses the existing
premodern, automatically dotted and modern corpora; additional undotted-data
pretraining and teacher labeling are separate stages, not prerequisites for
this baseline. Qamats qatan remains folded until reviewed labels are available.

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

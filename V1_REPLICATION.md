# Using v1 and reproducing the original work

The v2 release uses new training code, corrected corpus labels and a new model.
For v1, choose between the usable published runtime below and the exact paper
snapshot. They serve different purposes: the maintained v1 package is convenient
on current Python, while the paper tag preserves the original training procedure.

## Usable v1 runtime and evaluation checkout

Install the pinned [Nakdimon 0.2.1 release](https://pypi.org/project/nakdimon/0.2.1/)
in a separate Python 3.12 or 3.13 environment:

```sh
python -m venv .venv-v1
# Activate .venv-v1 using your shell's normal activation command.
python -m pip install "nakdimon==0.2.1"
python -m nakdimon --version
```

```python
import nakdimon
print(nakdimon.diacritize("שלום עולם"))
```

The file CLI also works: `diacritize input.txt -o output.txt`. This package ships
the original ONNX model and does not require TensorFlow for inference.

For the v1 source, original corpus and test fixtures, clone the pinned release:

```sh
git clone --branch v0.2.1 --recurse-submodules https://github.com/elazarg/nakdimon.git nakdimon-v1
cd nakdimon-v1
git rev-parse HEAD
git -C hebrew_diacritized rev-parse HEAD
```

The annotated `v0.2.1` tag resolves to commit
`fa8b3a1c45920d0fec246db4e5cb91f9e621c6e2`. Its corpus submodule is
`1211c8f3edafd601922d4be473f678ff79c5a12c`. Retain these revisions; do not update
that checkout to the v2 corrected corpus when comparing with the original work.

With the v1 environment activated, existing predictions can be evaluated from
that checkout without TensorFlow:

```sh
python -m nakdimon results --test_set tests/new --systems Nakdimon
```

To regenerate the original model's predictions, run:

```sh
python -m nakdimon run_test --test_set tests/new --model nakdimon/data/Nakdimon.onnx
python -m nakdimon results --test_set tests/new --systems Nakdimon
```

This regeneration replaces the `tests/new/Nakdimon` prediction files in that
separate checkout. It uses the local bundled model, not an external server.
The modernized v1 training code and dependencies differ from the 2022 snapshot;
use the paper tag below when studying the original training procedure.

## Exact paper snapshot

[The `naacl-2022` tag](https://github.com/elazarg/nakdimon/tree/naacl-2022) points to
`0d917a9d4845563ddde3a83fe2d7be395ccb3254`. It includes the original source,
`models/Nakdimon.h5`, saved system predictions and the same original corpus
commit `1211c8f3edafd601922d4be473f678ff79c5a12c`.

```sh
git clone --branch naacl-2022 --recurse-submodules https://github.com/elazarg/nakdimon.git nakdimon-paper
cd nakdimon-paper
```

Run its commands from that checkout's root. This tag uses `python nakdimon`,
whereas the published 0.2.1 package uses `python -m nakdimon`.

The historical requirements pin TensorFlow 2.8.0, Keras 2.8.0 and NumPy 1.22.3.
Use a separate **Python 3.9** environment for that stack. TensorFlow.js 3.15.0 in
those requirements pins grpcio 1.39.0, for which Python 3.9 binary wheels are
available; a current Python 3.12+ environment is not suitable. The dependency
recipe below is archival guidance, not a newly verified full training environment:

```sh
python3.9 -m venv .venv-paper
# Activate .venv-paper using your shell's normal activation command.
python -m pip install -r requirements.txt "Werkzeug==2.1.2"
```

The additional Werkzeug pin keeps the archived Flask 2.1.2 API compatible.
TensorFlow.js already pins protobuf 3.17.3; do not replace it with an incompatible
current protobuf. The archived Dockerfile uses `tensorflow/tensorflow:latest-gpu`,
so it is not a pinned reproduction environment as written. TensorFlow's
[tested build table](https://www.tensorflow.org/install/source#gpu) lists CUDA 11.2
and cuDNN 8.1 for TensorFlow 2.8.0. The v2 PyTorch CUDA environment is separate.

To train and evaluate a new replica without overwriting the archived model:

```sh
python nakdimon train --model=models/Replica.h5
python nakdimon run_test --test_set=tests/new --model=models/Replica.h5
python nakdimon results --test_set=tests/new --systems Replica
```

To evaluate stored paper predictions without retraining:

```sh
python nakdimon results --test_set=tests/new --systems Snopi Morfix Dicta MajAllWithDicta Nakdimon
```

The original full training recipe includes validation data and the Dicta corpus.
Those are not independent test sets for that model. Re-running training does not
guarantee bitwise-identical weights or scores across seeds, dependency versions,
hardware or kernels. Preserve the archived model and predictions when exact
comparison with the released artifacts matters.

## What was checked for the v2 release

On Windows with Python 3.13.6, a fresh isolated environment installed the public
`nakdimon==0.2.1` wheel and passed `pip check`. Outside the source checkout, the
version/help commands, six original-model golden prediction examples and the
file-input/file-output CLI passed. The inference examples matched after NFC
normalization, since v1 emits legacy combining-mark order. The installed model's
SHA-256 was
`ab08a8c47daf33886c224859347fa5420c2bfe7ecf4afd2d3387f32b0af12c67`.

Local verification records are `models/release/v1-smoke-report.json` and
`models/release/v1-smoke-freeze.txt`. These checks establish a usable v1 runtime;
they do not claim that the TensorFlow training stack or a complete paper-training
reproduction was rerun for this release. The exact paper source and dependency
metadata were inspected, but the legacy environment instructions remain untested
in this release pass.

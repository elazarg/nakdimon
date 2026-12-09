# Nakdimon

Nakdimon restores Hebrew vowel points (niqqud) while retaining the input's
full spelling. Version 2 ships a compact recurrent ONNX model trained on a
reviewed corpus, with an offline Python runtime. Python 3.12 or newer is required;
TensorFlow and PyTorch are not needed for inference.

```sh
pip install nakdimon==2.0.0
diacritize input.txt -o output.txt
```

Read from standard input with `diacritize -`.

```python
import nakdimon

text = nakdimon.diacritize("שלום עולם")
```

The installed package includes its model and model card. To use another ONNX
model, pass its path as the second argument to `nakdimon.diacritize`, or set
`NAKDIMON_MODEL`. Keep the matching `.onnx.json` sidecar beside that model.
Output follows the project's normalization conventions and NFC mark order.

The release model contains 5,319,222 parameters and occupies approximately
21.3 MB. The Python package performs all inference locally. A separately
maintained JavaScript runtime and browser demo are available in the repository.

See the [project README](https://github.com/elazarg/nakdimon#readme) for usage,
[research results](https://github.com/elazarg/nakdimon/blob/v2.0.0/RESEARCH.md)
for training and evaluation, and [corpus review](https://github.com/elazarg/nakdimon/blob/v2.0.0/CORPUS_QUALITY.md)
for annotation conventions and limitations.

## Paper replication and v1

To run the original model on modern Python, use the maintained
[v1 release at v0.2.1](https://github.com/elazarg/nakdimon/tree/v0.2.1).
For the paper's exact training implementation, use the original 2022 source at
[naacl-2022](https://github.com/elazarg/nakdimon/tree/naacl-2022).
The [replication guide](https://github.com/elazarg/nakdimon/blob/v2.0.0/V1_REPLICATION.md)
distinguishes these paths and their pinned corpus/environment requirements;
the modernized v1 training code is not an exact historical reproduction.

```sh
pip install nakdimon==0.2.1
```

Version 2 retains the `diacritize` command and Python function. Training and
evaluation now live in the repository's separate `nakdimon-train` package;
the old `nakdimon train` and `nakdimon results` commands belong to v1.

Nakdimon is distributed under the MIT license.

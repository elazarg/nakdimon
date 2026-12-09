# Nakdimon: Hebrew diacritization

Nakdimon adds Hebrew niqqud while preserving the input's full spelling. It runs
locally with ONNX Runtime, without a dictionary, external service or TensorFlow.
Python and JavaScript share the same text specification and model.

**Version 2.0** ships a 5.32-million-parameter recurrent model (21.3 MB), trained
on the corrected corpus with PyTorch. It builds on
[Restoring Hebrew Diacritics Without a Dictionary](https://aclanthology.org/2022.findings-naacl.75/)
by Elazar Gershuni and Yuval Pinter.

## Looking for v1 or paper replication?

Use **[v0.2.1, the maintained v1 release](https://github.com/elazarg/nakdimon/tree/v0.2.1)**
to run the original model with modern Python:

```sh
python -m pip install "nakdimon==0.2.1"
diacritize input.txt -o output.txt
```

For the paper's original training code, pretrained H5 model and pinned corpus,
use the **[naacl-2022 snapshot](https://github.com/elazarg/nakdimon/tree/naacl-2022)**
in a separate legacy environment. The modernized v1 package and v2 training are
not exact reproductions of that historical training implementation.
**[V1_REPLICATION.md](V1_REPLICATION.md)** explains the usable paths, environment
requirements and checks. The current default model and corrected labels are v2.

## Python

Python 3.12 or newer:

```sh
python -m pip install "nakdimon==2.0.0"
diacritize input.txt -o output.txt
# Or pipe UTF-8 text to: diacritize -
```

```python
import nakdimon

print(nakdimon.diacritize("שלום עולם"))
# A custom ONNX model must keep its adjacent .onnx.json model card:
print(nakdimon.diacritize("שלום עולם", "my_model.onnx"))
```

The wheel includes the model and card. Inference is offline after installation.
Output uses NFC mark order and retains full spelling; the documented text
normalization rules still apply. Parsers accept both NFC and legacy mark order.

## JavaScript and browser

The [v2.0.0 release](https://github.com/elazarg/nakdimon/releases/tag/v2.0.0)
includes an installable JavaScript archive, the model and its card. The JavaScript
package is distributed as a release asset; it is not published to the npm registry.

```sh
npm install https://github.com/elazarg/nakdimon/releases/download/v2.0.0/nakdimon-2.0.0.tgz onnxruntime-node
```

```js
import * as ort from "onnxruntime-node";
import { readFileSync } from "node:fs";
import { createDiacritizer } from "nakdimon";

const card = JSON.parse(readFileSync("Nakdimon.onnx.json", "utf8"));
const model = await createDiacritizer(ort, "Nakdimon.onnx", card);
console.log(await model.diacritize("שלום עולם"));
```

Keep `Nakdimon.onnx` and `Nakdimon.onnx.json` together. The card selects the label
inventory and inference window; omitting it selects legacy v1 defaults.
For a browser application, inject `onnxruntime-web` instead. See
[web/README.md](web/README.md) for the static demo and local build instructions.

## Model and evaluation

The released model uses two bidirectional LSTM layers with summed directions,
400-dimensional states, three prediction heads, and 128-character inference
windows with 64-character overlap. Training is ordinary supervised labeling
with Adam and exponential moving averages; no linguistic rules or dictionaries
are added to predictions.

| Corrected test gold, 110 documents | Word accuracy |
|---|---:|
| Original v1 model | 89.70% |
| Previous research candidate | 90.09% |
| **Released v2 model** | **90.32%** |

The gain over v1 is +0.62 percentage points (95% paired bootstrap interval
+0.20 to +1.05); the gain over the previous candidate is inconclusive. This is a
previously observed benchmark with model-assisted gold review. Excluding two
known training overlaps preserves that conclusion. See [RESEARCH.md](RESEARCH.md)
for all metrics, original-gold comparisons, provenance, limitations and timings.

[CORPUS_QUALITY.md](CORPUS_QUALITY.md) documents the mark-only corrections,
immutable-letter annotation procedure and four stories excluded from training.

## Development and training

```sh
git clone --recurse-submodules https://github.com/elazarg/nakdimon.git
cd nakdimon
uv sync --locked --package nakdimon-train --extra cpu --extra dev
uv run --no-sync python -m pytest packages/nakdimon/tests packages/nakdimon-train/tests -q
cd packages/nakdimon-js
npm ci
npm test
```

Use `--extra cuda` instead of `--extra cpu` for the NVIDIA training environment.
[The training guide](packages/nakdimon-train/README.md) describes the released
recurrent recipe and keeps the experimental Transformer baseline separate.
[DESIGN.md](DESIGN.md) describes the released architecture and runtime contracts.
Qamats qatan remains folded to qamats until separately reviewed labels exist.

| Path | Purpose |
|---|---|
| `packages/nakdimon` | Python runtime and bundled model |
| `packages/nakdimon-js` | TypeScript runtime |
| `packages/nakdimon-train` | PyTorch training, export, data tools and metrics |
| `spec` | Shared text specification, golden vectors and v1 compatibility fixture |
| `hebrew_diacritized` | Versioned corpus submodule |
| `research` | Correction tools and committed experimental results |
| `web` | Static browser demo |

## Citation

```bibtex
@inproceedings{gershuni2022restoring,
  title={Restoring Hebrew Diacritics Without a Dictionary},
  author={Gershuni, Elazar and Pinter, Yuval},
  booktitle={Findings of the Association for Computational Linguistics: NAACL 2022},
  pages={1010--1018},
  year={2022}
}
```

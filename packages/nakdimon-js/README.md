# Nakdimon JavaScript runtime

Hebrew diacritization in Node.js or the browser, using the same ONNX model and
text conventions as the Python package. Input letters are retained; output marks
use NFC order. Inference runs locally and needs no dictionary or API service.

The JavaScript package is distributed as a tarball with the
[GitHub release](https://github.com/elazarg/nakdimon/releases/tag/v2.0.0).
It is not published to the npm registry. The runtime tarball does not contain
the model; download both `Nakdimon.onnx` and `Nakdimon.onnx.json` from that release.
Keep the model and card together. The card selects the inventory and windowing;
omitting it selects the historical v1 behavior.

## Node.js

Node.js 20 or newer is required.

```sh
npm install https://github.com/elazarg/nakdimon/releases/download/v2.0.0/nakdimon-2.0.0.tgz onnxruntime-node
```

With the model and card in the current directory:

```js
import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-node";
import { createDiacritizer } from "nakdimon";

const card = JSON.parse(readFileSync("Nakdimon.onnx.json", "utf8"));
const diacritizer = await createDiacritizer(ort, "Nakdimon.onnx", card);
console.log(await diacritizer.diacritize("שלום עולם"));
```

The canonical `pad_to_window` field is accepted directly. The older JavaScript
`padToWindow` spelling remains supported; conflicting values are rejected.

## Browser

Inject `onnxruntime-web` in place of `onnxruntime-node`, and fetch the card before
creating the diacritizer:

```js
const response = await fetch("./Nakdimon.onnx.json");
if (!response.ok) throw new Error("Could not load the model card");
const diacritizer = await createDiacritizer(ort, "./Nakdimon.onnx", await response.json());
```

The repository's [`web/`](https://github.com/elazarg/nakdimon/tree/master/web)
directory provides a complete static demo. It uses ONNX Runtime Web's WASM
backend; the Python/Node parity tests do not establish WebGPU compatibility.

## Build and test from source

```sh
cd packages/nakdimon-js
npm ci
npm test
npm pack
```

`npm pack` builds TypeScript first. Shared spec and golden tests cover text
handling, window stitching, the original v1 fixture, and the released v2 model.
The model card is part of the inference contract, not optional metadata for v2.

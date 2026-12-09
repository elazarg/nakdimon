# Nakdimon web demo

The static demo runs the released v2 model locally in the browser, using ONNX
Runtime Web's WASM backend. It loads `Nakdimon.onnx.json` alongside the model so
that the v2 label inventory and 128/64 windowing match the Python runtime.

From the repository root, on Windows, macOS or Linux:

```sh
npm ci --prefix packages/nakdimon-js
node web/build.mjs
python web/serve.py
```

Open <http://localhost:8765/>. Use `--port 8000` to choose another port. This
preview server anchors files to its own directory, disables caching and sets
JavaScript/WASM MIME types explicitly, avoiding Windows registry associations
that can prevent browsers from loading modules.

The build compiles TypeScript, verifies the model
hash when provided by its card, and copies the current model/card pair plus the
library into `web/`. It also copies the pinned ONNX Runtime Web 1.22.0 WASM
JavaScript, loader, binary and license notices into `web/ort/`. A generated
manifest records the runtime asset hashes. `build.sh` remains a shell wrapper
for the same Node builder.

`lib/`, `ort/`, `Nakdimon.onnx` and `Nakdimon.onnx.json` are generated files and
are not committed. Deploy the complete built tree or the release's web archive,
including `ort/`, not the source-only tree. Model and runtime assets are served
locally with no CDN dependency. The demo sends no user text to a server for
inference. Single-thread WASM works on static hosts without cross-origin-isolation
headers; this does not claim WebGPU support. Runtime license notices are copied
from the [ONNX Runtime v1.22.0 source](https://github.com/microsoft/onnxruntime/tree/v1.22.0).

The release web archive is already built. Extract it and run `python serve.py`
from its directory; Node.js and npm are not needed to preview the archive.

For a smoke test, wait for the ready message, diacritize `שלום עולם`, then test
a paragraph longer than 128 characters. Confirm the output keeps the original
letters and that Clear and Copy still work. Python/Node tests verify exact
golden outputs; browser/WebGPU compatibility is a separate check.

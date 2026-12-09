import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import * as ort from "onnxruntime-node";
import { createDiacritizer } from "../dist/index.js";

test("legacy v1 ONNX fixture reproduces Python's golden predictions", async () => {
  const root = new URL("../../../", import.meta.url);
  const golden = JSON.parse(readFileSync(new URL("spec/golden/predict_v1.json", root), "utf8"));
  const model = fileURLToPath(new URL("spec/fixtures/NakdimonV1.onnx", root));
  const diacritizer = await createDiacritizer(ort, model);
  for (const example of golden.cases) {
    assert.equal(await diacritizer.diacritize(example.input), example.output);
  }
});

test("bundled v2 model and unmodified Python sidecar reproduce Python golden predictions", async () => {
  const root = new URL("../../../", import.meta.url);
  const golden = JSON.parse(readFileSync(new URL("spec/golden/predict_v2.json", root), "utf8"));
  const model = fileURLToPath(new URL("packages/nakdimon/src/nakdimon/data/Nakdimon.onnx", root));
  const card = JSON.parse(readFileSync(`${model}.json`, "utf8"));
  assert.equal(card.inventory, "v2");
  assert.equal(card.pad_to_window, false);
  const diacritizer = await createDiacritizer(ort, model, card);
  for (const example of golden.cases) {
    assert.equal(await diacritizer.diacritize(example.input), example.output);
  }
});

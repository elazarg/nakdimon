// Verify a local candidate against Python-produced synthetic runtime examples.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as ort from "onnxruntime-node";
import { createDiacritizer } from "../dist/index.js";

const [model, examples] = process.argv.slice(2);
if (!model || !examples) throw new Error("usage: node verify-model.mjs model.onnx examples.json");
const card = JSON.parse(readFileSync(`${model}.json`, "utf8"));
const predictor = await createDiacritizer(ort, model, {
  inventory: card.inventory,
  window: card.window,
  overlap: card.overlap,
  padToWindow: card.pad_to_window,
});
const cases = JSON.parse(readFileSync(examples, "utf8")).cases;
for (const example of cases) {
  assert.equal(await predictor.diacritize(example.input), example.output);
}
console.log(JSON.stringify({ cases: cases.length, byteExact: true, runtime: "onnxruntime-node" }));

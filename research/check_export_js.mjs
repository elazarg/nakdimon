// Compare an exported model's JavaScript outputs with its frozen Python examples.
// Usage: node research/check_export_js.mjs models/<run>/final
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { existsSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { Diacritizer, cleanText, decompose } from "../packages/nakdimon-js/dist/index.js";

const [directory, ...extra] = process.argv.slice(2);
if (!directory || extra.length) {
  throw new Error("usage: node research/check_export_js.mjs final-artifact-directory");
}
const final = resolve(directory);
const destination = join(final, "javascript-parity.json");
if (existsSync(destination)) throw new Error(`Refusing to overwrite ${destination}`);

const require = createRequire(new URL("../packages/nakdimon-js/package.json", import.meta.url));
const ort = require("onnxruntime-node");
const modelPath = join(final, "NakdimonV2.onnx");
const cardPath = `${modelPath}.json`;
const examplesPath = join(final, "runtime-examples.json");
const card = JSON.parse(readFileSync(cardPath, "utf8"));
const cases = JSON.parse(readFileSync(examplesPath, "utf8")).cases;
const hash = (path) => createHash("sha256").update(readFileSync(path)).digest("hex");
const modelHash = hash(modelPath);
if (card.sha256) assert.equal(modelHash, card.sha256, "model differs from its card hash");
assert.ok(Number.isInteger(card.window) && card.window > 0, "invalid model window");
assert.ok(Number.isInteger(card.overlap) && card.overlap >= 0 && card.overlap < card.window);
assert.equal(typeof card.pad_to_window, "boolean", "card must specify padding behavior");
assert.ok(Array.isArray(cases) && cases.length > 0, "no Python examples");
for (const example of cases) {
  assert.equal(typeof example.input, "string");
  assert.equal(typeof example.output, "string");
}
assert.ok(cases.some((example) => example.input === ""), "missing empty-input example");
assert.ok(
  cases.some((example) => decompose(cleanText(example.input)).length > card.window),
  "missing example crossing a window boundary",
);

const mappedCard = {
  inventory: card.inventory,
  window: card.window,
  overlap: card.overlap,
  padToWindow: card.pad_to_window,
};
const settings = {
  executionProviders: ["cpu"],
  executionMode: "sequential",
  intraOpNumThreads: 1,
  interOpNumThreads: 1,
};
const session = await ort.InferenceSession.create(modelPath, settings);
try {
  const predictor = new Diacritizer(session, ort.Tensor, mappedCard);
  for (const [index, example] of cases.entries()) {
    const actual = await predictor.diacritize(example.input);
    assert.deepEqual(Buffer.from(actual, "utf8"), Buffer.from(example.output, "utf8"), `example ${index}`);
  }
} finally {
  await session.release();
}

const dist = fileURLToPath(new URL("../packages/nakdimon-js/dist/", import.meta.url));
const result = {
  status: "passed",
  completed_at_utc: new Date().toISOString(),
  cases: cases.length,
  byte_exact: true,
  includes_empty_and_long_inputs: true,
  runtime: "onnxruntime-node",
  runtime_version: require("onnxruntime-node/package.json").version,
  node_version: process.version,
  card,
  javascript_card: mappedCard,
  session_settings: settings,
  sha256: {
    model: modelHash,
    card: hash(cardPath),
    python_examples: hash(examplesPath),
    verification_script: hash(fileURLToPath(import.meta.url)),
    javascript_dist: Object.fromEntries(
      readdirSync(dist).filter((name) => name.endsWith(".js")).sort().map((name) => [name, hash(join(dist, name))]),
    ),
  },
};
writeFileSync(destination, `${JSON.stringify(result, null, 2)}\n`, { encoding: "utf8", flag: "wx" });
console.log(JSON.stringify({ status: result.status, cases: result.cases, report: destination }));

// Cross-platform build of the static demo, library and matching model/card pair.
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { copyFileSync, cpSync, existsSync, lstatSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const web = dirname(fileURLToPath(import.meta.url));
const root = resolve(web, "..");
const pkg = join(root, "packages", "nakdimon-js");
const compiler = join(pkg, "node_modules", "typescript", "bin", "tsc");
if (!existsSync(compiler)) throw new Error("Install JavaScript dependencies first: npm ci --prefix packages/nakdimon-js");
const ortPackage = join(pkg, "node_modules", "onnxruntime-web");
const ortVersion = JSON.parse(readFileSync(join(ortPackage, "package.json"), "utf8")).version;
if (ortVersion !== "1.22.0") throw new Error("The static demo requires the pinned ONNX Runtime Web 1.22.0 assets");
const ortFiles = ["ort.wasm.min.js", "ort.wasm.min.js.map", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"];
for (const name of ortFiles) {
  if (!existsSync(join(ortPackage, "dist", name))) throw new Error(`Missing ONNX Runtime Web asset: ${name}`);
}

const model = join(root, "packages", "nakdimon", "src", "nakdimon", "data", "Nakdimon.onnx");
const sidecar = `${model}.json`;
const card = JSON.parse(readFileSync(sidecar, "utf8"));
const actual = createHash("sha256").update(readFileSync(model)).digest("hex");
if (card.sha256 && card.sha256 !== actual) throw new Error("Bundled model differs from the sidecar SHA-256");

function clearGenerated(name) {
  const generated = resolve(web, name);
  // Only remove a named generated directory, never a link or an external path.
  if (!["lib", "ort"].includes(name) || dirname(generated) !== web || (existsSync(generated) && lstatSync(generated).isSymbolicLink())) {
    throw new Error("Unsafe generated asset path");
  }
  rmSync(generated, { recursive: true, force: true });
  return generated;
}

execFileSync(process.execPath, [compiler], { cwd: pkg, stdio: "inherit" });
cpSync(join(pkg, "dist"), clearGenerated("lib"), { recursive: true });
const ortOutput = clearGenerated("ort");
mkdirSync(ortOutput);
const ortHashes = {};
for (const name of ortFiles) {
  const source = join(ortPackage, "dist", name);
  copyFileSync(source, join(ortOutput, name));
  ortHashes[name] = createHash("sha256").update(readFileSync(source)).digest("hex");
}
for (const name of ["LICENSE", "ThirdPartyNotices.txt"]) {
  copyFileSync(join(web, "licenses", `onnxruntime-web-${ortVersion}`, name), join(ortOutput, name));
}
writeFileSync(join(ortOutput, "manifest.json"), `${JSON.stringify({ package: "onnxruntime-web", version: ortVersion, backend: "wasm", sha256: ortHashes }, null, 2)}\n`);
copyFileSync(model, join(web, "Nakdimon.onnx"));
copyFileSync(sidecar, join(web, "Nakdimon.onnx.json"));
console.log(`Built web/ with ${card.inventory} model ${actual} and local ONNX Runtime Web ${ortVersion}`);

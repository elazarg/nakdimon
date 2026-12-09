"""Collect public model, research summary and static demo assets."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    version = tomllib.loads((ROOT / "packages/nakdimon/pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    data = ROOT / "packages/nakdimon/src/nakdimon/data"
    for name in ("Nakdimon.onnx", "Nakdimon.onnx.json"):
        shutil.copyfile(data / name, out / name)
    shutil.copyfile(ROOT / "research/results/20261210-corrected-corpus.json", out / "research-results.json")
    web = ROOT / "web"
    files = [p for p in web.iterdir() if p.is_file() and (p.name == "serve.py" or p.suffix in {".html", ".js", ".css", ".onnx", ".json", ".png", ".ico", ".svg", ".webmanifest", ".txt"})]
    files += [p for folder in ("lib", "ort") for p in (web / folder).rglob("*") if p.is_file()]
    if not (web / "lib/index.js").is_file() or not (web / "Nakdimon.onnx.json").is_file() or not (web / "ort/ort.wasm.min.js").is_file() or not (web / "serve.py").is_file():
        raise ValueError("build the static web distribution first")
    with zipfile.ZipFile(out / f"nakdimon-web-{version}.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(files):
            archive.write(file, file.relative_to(web))
        archive.write(web / "README.md", "README.md")
        archive.write(ROOT / "LICENSE", "LICENSE")
    hashes = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(out.iterdir())
              if p.is_file() and p.name != "SHA256SUMS"]
    (out / "SHA256SUMS").write_text("\n".join(hashes) + "\n", encoding="utf-8")
    print(f"Prepared {len(hashes)} release assets in {out}")


if __name__ == "__main__":
    main()

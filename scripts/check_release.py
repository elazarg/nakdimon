"""Check release identity before any package upload (standard library only)."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    runtime = tomllib.loads((ROOT / "packages/nakdimon/pyproject.toml").read_text(encoding="utf-8"))
    training = tomllib.loads((ROOT / "packages/nakdimon-train/pyproject.toml").read_text(encoding="utf-8"))
    js = json.loads((ROOT / "packages/nakdimon-js/package.json").read_bytes())
    version = runtime["project"]["version"]
    if args.tag != f"v{version}" or training["project"]["version"] != version or js["version"] != version:
        raise ValueError("tag and Python/JavaScript versions must agree")
    tree = ast.parse((ROOT / "packages/nakdimon/src/nakdimon/__init__.py").read_text(encoding="utf-8"))
    api_version = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "__version__" for t in n.targets))
    if api_version != version:
        raise ValueError("public API version differs from package metadata")
    model = ROOT / "packages/nakdimon/src/nakdimon/data/Nakdimon.onnx"
    card = json.loads(model.with_suffix(".onnx.json").read_bytes())
    expected = json.loads((ROOT / "research/results/20261210-corrected-corpus.json").read_bytes())["model"]
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if digest != expected["onnx_sha256"] or card["sha256"] != digest:
        raise ValueError("bundled model differs from the verified release candidate")
    if (card["inventory"], card["window"], card["overlap"], card["pad_to_window"]) != ("v2", 128, 64, False):
        raise ValueError("incorrect released inference contract")
    print(f"Verified {args.tag}, model SHA-256 {digest}")


if __name__ == "__main__":
    main()

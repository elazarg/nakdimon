"""Freeze a validation-selected model, verify export, then compare the benchmark.

Run ``freeze`` before ``benchmark``. Benchmark scores are never used by this
module to choose weights or inference settings. Artifacts remain local.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import onnxruntime as ort
import torch

from nakdimon import hebrew
from nakdimon.runtime import Diacritizer, ModelCard
from nakdimon_train.compare import compare_systems
from nakdimon_train.eval import evaluate, DEFAULT_VOCABULARY_PATHS
from nakdimon_train.export import main as export_model, write_model_card
from nakdimon_train.model import ModelConfig, NakdimonV2, n_parameters
from nakdimon_train.metrics import read_document
from nakdimon_train.recurrent import NakdimonRecurrent, RecurrentConfig


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def freeze(checkpoint, out, window, overlap):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "frozen.json").exists():
        raise ValueError("selection already frozen; use a new output directory")
    if not 0 <= overlap < window:
        raise ValueError("need 0 <= overlap < window")
    frozen = out / "model.pt"
    shutil.copyfile(checkpoint, frozen)
    state = torch.load(frozen, map_location="cpu", weights_only=True)
    if state["config"].get("architecture") == "bilstm":
        cfg = RecurrentConfig(**state["config"])
        model = NakdimonRecurrent(cfg)
    else:
        cfg = ModelConfig(**state["config"])
        model = NakdimonV2(cfg)
    model.load_state_dict(state["model"])
    model.eval()
    selection = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_checkpoint": str(checkpoint),
        "checkpoint_sha256": digest(frozen),
        "selection_metric": "clean 36-document validation macro WOR",
        "experiment": state["experiment"],
        "inference": {"window": window, "overlap": overlap},
        "parameters": n_parameters(model),
        "selection_inputs": {str(p): digest(p) for p in sorted(Path("models/research").glob("*.json"))},
        "source_sha256": {
            str(p): digest(p)
            for p in sorted(
                list(Path("packages/nakdimon-train/src/nakdimon_train").rglob("*.py"))
                + list(Path("packages/nakdimon/src/nakdimon").rglob("*.py"))
                + [Path("spec/hebrew.json"), Path("packages/nakdimon/src/nakdimon/data/hebrew.json")]
            )
        },
        "reference_model_sha256": digest("packages/nakdimon/src/nakdimon/data/Nakdimon.onnx"),
        "reference_card_sha256": (
            digest("packages/nakdimon/src/nakdimon/data/Nakdimon.onnx.json")
            if Path("packages/nakdimon/src/nakdimon/data/Nakdimon.onnx.json").exists()
            else None
        ),
        "benchmark_previously_observed": True,
    }
    # This receipt precedes any export or final benchmark evaluation.
    write_json(out / "frozen.json", selection)
    evidence = out / "selection-evidence"
    evidence.mkdir(exist_ok=True)
    for path in selection["selection_inputs"]:
        shutil.copyfile(path, evidence / Path(path).name)
    onnx = out / "NakdimonV2.onnx"
    export_model(str(frozen), str(onnx))
    write_model_card(onnx, cfg, window=window, overlap=overlap, train_run=str(checkpoint.parent))
    runtime = session(onnx)
    rng = np.random.default_rng(2)
    parity = []
    for batch, length in [(1, 80), (2, 127), (3, window)]:
        ids = rng.integers(1, cfg.n_letters, (batch, length), dtype=np.int32)
        ids[0, max(1, length // 2) :] = 0
        if batch == 3:
            ids[2] = 0
        with torch.inference_mode():
            expected = [v.numpy() for v in model(torch.from_numpy(ids))]
        actual = runtime.run(None, {"input": ids})
        errors = []
        for reference, exported in zip(expected, actual, strict=True):
            np.testing.assert_allclose(exported, reference, rtol=2e-4, atol=2e-4)
            np.testing.assert_array_equal(reference.argmax(-1), exported.argmax(-1))
            errors.append(float(np.max(np.abs(reference - exported))))
        parity.append({"shape": [batch, length], "head_max_abs_errors": errors, "argmax_equal": True})
    diacritizer = Diacritizer.from_session(runtime, ModelCard.load(onnx))
    inputs = ["", "שלום עולם", "כל אדם יכול ללמוד משהו חדש.", "שפה, מחשבים ומחקר. " * 24]
    write_json(
        out / "runtime-examples.json",
        {"cases": [{"input": text, "output": diacritizer.diacritize(text)} for text in inputs]},
    )
    write_json(
        out / "export-verification.json",
        {
            "onnx_sha256": digest(onnx),
            "card_sha256": digest(onnx.with_suffix(".onnx.json")),
            "onnx_bytes": onnx.stat().st_size,
            "parameters": n_parameters(model),
            "parity": parity,
        },
    )
    print(json.dumps({"frozen": str(out), "parameters": n_parameters(model), "parity": parity}), flush=True)


def benchmark(out):
    receipt = json.loads((out / "frozen.json").read_text(encoding="utf-8"))
    verification = json.loads((out / "export-verification.json").read_text(encoding="utf-8"))
    if digest(out / "model.pt") != receipt["checkpoint_sha256"]:
        raise ValueError("frozen checkpoint changed")
    if digest(out / "NakdimonV2.onnx") != verification["onnx_sha256"]:
        raise ValueError("verified export changed")
    if digest(out / "NakdimonV2.onnx.json") != verification["card_sha256"]:
        raise ValueError("verified model card changed")
    for path, expected_hash in receipt["source_sha256"].items():
        if digest(path) != expected_hash:
            raise ValueError(f"frozen source changed: {path}")
    for path, expected_hash in receipt["selection_inputs"].items():
        if digest(out / "selection-evidence" / Path(path).name) != expected_hash:
            raise ValueError(f"frozen selection evidence changed: {path}")
    reference_path = Path("packages/nakdimon/src/nakdimon/data/Nakdimon.onnx")
    reference_card = reference_path.with_suffix(".onnx.json")
    if digest(reference_path) != receipt["reference_model_sha256"]:
        raise ValueError("reference model changed")
    if (digest(reference_card) if reference_card.exists() else None) != receipt["reference_card_sha256"]:
        raise ValueError("reference model card changed")
    card = ModelCard.load(out / "NakdimonV2.onnx")
    if (card.window, card.overlap) != (receipt["inference"]["window"], receipt["inference"]["overlap"]):
        raise ValueError("frozen inference settings changed")
    if (out / "metrics.json").exists():
        raise ValueError("benchmark already scored")
    root = out / "benchmark"
    shutil.copytree("tests/new/expected", root / "expected", dirs_exist_ok=True)
    models = {
        "ReferenceV1": Path("packages/nakdimon/src/nakdimon/data/Nakdimon.onnx"),
        "Candidate": out / "NakdimonV2.onnx",
    }
    paths = sorted(p for p in (root / "expected").rglob("*") if p.is_file())
    for name, path in models.items():
        predictor = Diacritizer.from_session(session(path), ModelCard.load(path))
        for index, expected in enumerate(paths):
            text = hebrew.remove_niqqud(expected.read_text(encoding="utf-8"))
            result = predictor.diacritize(text)
            if hebrew.remove_niqqud(result).split() != hebrew.clean_text(text).split():
                raise ValueError(f"alignment mismatch: {name}/{expected}")
            dest = root / name / expected.relative_to(root / "expected")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(result, encoding="utf-8")
            reference_doc = read_document("expected", expected)
            actual_doc = read_document(name, dest)
            if [i.letter for i in reference_doc.hebrew_items()] != [i.letter for i in actual_doc.hebrew_items()]:
                raise ValueError(f"metric item alignment mismatch: {name}/{expected}")
            if index % 10 == 0:
                print(f"{name}: {index + 1}/{len(paths)} documents", flush=True)
    metrics = evaluate(root, list(models), DEFAULT_VOCABULARY_PATHS)
    comparison = compare_systems(root, "ReferenceV1", "Candidate")
    write_json(out / "comparison.json", comparison)
    write_json(out / "metrics.json", metrics)
    write_json(
        out / "benchmark-provenance.json",
        {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "model_sha256": {name: digest(path) for name, path in models.items()},
            "expected_sha256": {str(p.relative_to(root / "expected")): digest(p) for p in paths},
            "providers": ["CPUExecutionProvider"],
            "ort_threads": 4,
            "benchmark_previously_observed": True,
        },
    )
    print(json.dumps({"metrics": metrics, "paired_bootstrap": comparison["paired_bootstrap"]}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["freeze", "benchmark"])
    p.add_argument("--out", type=Path, default=Path("models/research/final"))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--window", type=int, default=128)
    p.add_argument("--overlap", type=int, default=64)
    a = p.parse_args()
    torch.set_num_threads(4)
    if a.action == "freeze":
        if a.checkpoint is None:
            p.error("freeze requires --checkpoint")
        freeze(a.checkpoint, a.out, a.window, a.overlap)
    else:
        benchmark(a.out)


if __name__ == "__main__":
    main()

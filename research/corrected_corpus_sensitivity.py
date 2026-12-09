"""Rescore frozen predictions against original gold and fixed overlap exclusions.

Run from the repository root after the corrected-gold, three-system benchmark.
No model is loaded. Existing benchmark and source files are never modified.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from nakdimon import hebrew
from nakdimon_train.compare import compare_systems
from nakdimon_train.eval import DEFAULT_VOCABULARY_PATHS, evaluate


SYSTEMS = ("ReferenceV1", "Candidate", "PreviousCandidate")
EXCLUDED = frozenset({"kol/2.txt", "kol/4.txt"})
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def hashes(root):
    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"missing input directory: {root}")
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*")) if p.is_file()}


def check_reusable_inputs(corrected, original):
    """Require matching paths and exact model-input text after runtime cleanup.

    Unlike a word-only comparison, this does not collapse potentially meaningful
    whitespace or silently allow punctuation differences between gold revisions.
    read_text normalizes platform line endings identically to benchmark inference.
    """
    current_hashes, original_hashes = hashes(corrected), hashes(original)
    if not current_hashes or current_hashes.keys() != original_hashes.keys():
        raise ValueError("gold document path sets differ or are empty")
    inputs = {}
    for relative in current_hashes:
        texts = [hebrew.clean_text(hebrew.remove_niqqud((Path(root) / relative).read_text(encoding="utf-8")))
                 for root in (corrected, original)]
        if texts[0] != texts[1]:
            raise ValueError(f"undotted model inputs differ: {relative}")
        inputs[relative] = hashlib.sha256(texts[0].encode("utf-8")).hexdigest()
    return current_hashes, original_hashes, inputs


def copy_verified(source, destination, expected_hash):
    if digest(source) != expected_hash:
        raise ValueError(f"input changed before copy: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    if digest(destination) != expected_hash or digest(source) != expected_hash:
        raise ValueError(f"input changed during copy: {source}")


def run(final, original):
    if Path.cwd().resolve() != ROOT:
        raise ValueError("run this helper from the repository root")
    final, original = Path(final), Path(original)
    required = ("frozen.json", "metrics.json", "comparison.json", "comparison-previous.json",
                "benchmark-provenance.json", "export-verification.json")
    if any(not (final / name).is_file() for name in required):
        raise ValueError("the frozen three-system primary benchmark must finish first")
    artifact_hashes = {name: digest(final / name) for name in required}
    receipt = read_json(final / "frozen.json")
    provenance = read_json(final / "benchmark-provenance.json")
    if set(read_json(final / "metrics.json")) != set(SYSTEMS):
        raise ValueError("primary metrics must contain exactly the three expected systems")
    if set(provenance["model_sha256"]) != set(SYSTEMS):
        raise ValueError("primary provenance has unexpected systems")
    for source, expected_hash in receipt["source_sha256"].items():
        if digest(source) != expected_hash:
            raise ValueError(f"frozen metric/runtime source changed: {source}")

    primary = final / "benchmark"
    corrected = primary / "expected"
    corrected_hashes, original_hashes, input_hashes = check_reusable_inputs(corrected, original)
    recorded_gold = {key.replace("\\", "/"): value for key, value in provenance["expected_sha256"].items()}
    if corrected_hashes != recorded_gold or corrected_hashes != receipt["benchmark_input"]["sha256"]:
        raise ValueError("primary corrected gold differs from frozen/provenance hashes")
    paths = sorted(corrected_hashes)
    if len(paths) != 110 or not EXCLUDED.issubset(paths):
        raise ValueError("expected the registered 110-document benchmark and its two exclusions")
    source_counts = dict(sorted(Counter(Path(p).parts[0] for p in paths).items()))
    if len(source_counts) != 11 or any(count != 10 for count in source_counts.values()):
        raise ValueError("expected eleven source groups of ten documents")
    predictions = {system: hashes(primary / system) for system in SYSTEMS}
    if any(set(record) != set(paths) for record in predictions.values()):
        raise ValueError("prediction document paths differ from primary gold")

    # Both the primary and sensitivity OOV metrics use the same current modern
    # vocabulary. Refuse corpus edits that would silently change that reference.
    vocabulary_hashes = {
        p.relative_to(Path("hebrew_diacritized")).as_posix(): digest(p)
        for directory in DEFAULT_VOCABULARY_PATHS for p in sorted(Path(directory).rglob("*.txt"))
    }
    recorded_vocabulary = {path: value for path, value in receipt["corpus_snapshot"]["txt_sha256"].items()
                           if path.startswith("modern/")}
    if DEFAULT_VOCABULARY_PATHS != ["hebrew_diacritized/modern"] or vocabulary_hashes != recorded_vocabulary:
        raise ValueError("evaluation vocabulary differs from the frozen current-modern vocabulary")

    destination = final / "sensitivity"
    if destination.exists():
        raise ValueError("sensitivity output already exists; do not overwrite or mix results")
    destination.mkdir()
    shared = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_role": "secondary descriptive sensitivity; no model selection changes",
        "primary_artifact_sha256": artifact_hashes,
        "implementation_sha256": digest(__file__),
        "model_sha256": provenance["model_sha256"],
        "corpus_revision": receipt["corpus_snapshot"]["revision"],
        "systems": list(SYSTEMS),
        "model_selection_changes": False,
        "additional_model_inference": False,
        "input_reuse_check": "Identical relative paths and exact runtime-cleaned undotted input text for both gold revisions.",
        "undotted_input_sha256": input_hashes,
        "primary_gold_sha256": corrected_hashes,
        "original_gold_sha256": original_hashes,
        "primary_prediction_sha256": predictions,
        "prediction_hash_timing": "Captured at sensitivity start; copies verified before and after writing.",
        "vocabulary_paths": DEFAULT_VOCABULARY_PATHS,
        "vocabulary_sha256": vocabulary_hashes,
        "source_weighting": "Mean of document scores within source, then equal mean over eleven sources.",
        "limitations": [
            "All analyses reuse the same frozen models and predictions; no independent replication is created.",
            "Benchmark aggregates were previously observed, and gold correction used model-assisted auditing.",
            "Removing two detected training overlaps does not establish independence or eliminate all near duplicates.",
            "Bootstrap intervals omit training-seed and model-selection variability and condition on the observed sources.",
            "OOV scores for both gold revisions use the same current modern vocabulary, not the historical vocabulary.",
        ],
    }
    write_json(destination / "inputs.json", shared)
    plans = [
        ("original-gold-110", original, original_hashes, frozenset()),
        ("corrected-gold-108", corrected, corrected_hashes, EXCLUDED),
        ("original-gold-108", original, original_hashes, EXCLUDED),
    ]
    for name, gold, gold_hashes, exclusions in plans:
        output = destination / name
        retained = [relative for relative in paths if relative not in exclusions]
        for relative in retained:
            copy_verified(gold / relative, output / "expected" / relative, gold_hashes[relative])
            for system in SYSTEMS:
                copy_verified(primary / system / relative, output / system / relative, predictions[system][relative])
        metrics = evaluate(output, list(SYSTEMS), DEFAULT_VOCABULARY_PATHS)
        comparisons = {reference: compare_systems(output, reference, "Candidate", replicates=2000, seed=2)
                       for reference in ("ReferenceV1", "PreviousCandidate")}
        for reference, comparison in comparisons.items():
            for system in (reference, "Candidate"):
                if abs(metrics[system]["wor"] - comparison["macro_wor"][system]) > 1e-12:
                    raise ValueError("metric and comparison macro WOR disagree")
        report = {
            "analysis": name,
            "inputs_manifest_sha256": digest(destination / "inputs.json"),
            "document_count": len(retained),
            "documents_per_source": dict(sorted(Counter(Path(p).parts[0] for p in retained).items())),
            "excluded_relative_paths": sorted(exclusions),
            "gold_source": str(gold),
            "gold_sha256": {p: gold_hashes[p] for p in retained},
            "prediction_sha256": {system: {p: predictions[system][p] for p in retained} for system in SYSTEMS},
            "metrics": metrics,
            "comparisons": comparisons,
        }
        write_json(destination / f"{name}.json", report)
        print(json.dumps({"analysis": name, "metrics": metrics,
                          "paired_bootstrap": {key: value["paired_bootstrap"] for key, value in comparisons.items()}}),
              flush=True)
    # Ensure no input moved while results were calculated.
    if hashes(corrected) != corrected_hashes or hashes(original) != original_hashes:
        raise ValueError("gold changed during sensitivity evaluation")
    if any(hashes(primary / system) != predictions[system] for system in SYSTEMS):
        raise ValueError("primary predictions changed during sensitivity evaluation")
    if any(digest(final / name) != value for name, value in artifact_hashes.items()):
        raise ValueError("primary benchmark artifacts changed during sensitivity evaluation")
    write_json(destination / "completed.json", {
        "status": "passed", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "reports": {f"{name}.json": digest(destination / f"{name}.json") for name, *_ in plans},
        "inputs_manifest_sha256": digest(destination / "inputs.json"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", type=Path, default=Path("models/research-corrected-20261210/final"))
    parser.add_argument("--original-expected", type=Path, default=Path("tests/new/expected"))
    args = parser.parse_args()
    run(args.final, args.original_expected)


if __name__ == "__main__":
    main()

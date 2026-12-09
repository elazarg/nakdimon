"""Audit document overlap between training and validation without loading ML models.

This is a split diagnostic, not a training transform. It detects exact undotted
duplicates and whole-document containment after normalization. It does not
establish that the retained documents are free of near duplicates or shared
authors/sources, and it cannot establish what data a pretrained teacher saw.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import unicodedata
from collections import defaultdict
from pathlib import Path

from nakdimon_train.data.corpus import CORPUS_GROUPS, VALIDATION_PATH, iter_files


def normalize_undotted(text: str) -> str:
    """Canonical decomposition, removal of combining marks, whitespace collapse."""
    text = unicodedata.normalize("NFD", text)
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).split())


def normalized_characters(text: str) -> str:
    """Ignore punctuation/spacing for the conservative containment check."""
    return "".join(c for c in normalize_undotted(text) if c.isalnum())


def audit_split(
    training_paths: list[Path],
    validation_paths: list[Path],
    *,
    root: Path,
    minimum_containment_chars: int = 100,
) -> dict:
    """Return a manifest excluding validation documents with detected overlap.

    Exact nonempty undotted matches have no minimum length. Containment requires
    at least ``minimum_containment_chars`` alphanumeric characters in both files
    to avoid excluding documents on the basis of a short common expression.
    """
    root = root.resolve()

    def relative(path: Path) -> str:
        return path.resolve().relative_to(root).as_posix()

    train = []
    exact_index = defaultdict(list)
    for path in sorted(set(training_paths)):
        text = normalize_undotted(path.read_text(encoding="utf-8"))
        record = (relative(path), text, "".join(c for c in text if c.isalnum()))
        train.append(record)
        if text:
            exact_index[text].append(record)

    overlaps = []
    clean, excluded = [], []
    validation_paths = sorted(set(validation_paths))
    for path in validation_paths:
        val_path = relative(path)
        text = normalize_undotted(path.read_text(encoding="utf-8"))
        characters = "".join(c for c in text if c.isalnum())
        found = []
        for train_path, _, train_chars in exact_index.get(text, []):
            found.append((train_path, "undotted_exact", len(train_chars)))
        matched_paths = {p for p, _, _ in found}
        if len(characters) >= minimum_containment_chars:
            for train_path, _, train_chars in train:
                if train_path in matched_paths or len(train_chars) < minimum_containment_chars:
                    continue
                if characters == train_chars:
                    found.append((train_path, "alphanumeric_exact", len(train_chars)))
                elif characters in train_chars:
                    found.append((train_path, "validation_contained_in_training", len(train_chars)))
                elif train_chars in characters:
                    found.append((train_path, "training_contained_in_validation", len(train_chars)))
        (excluded if found else clean).append(val_path)
        for train_path, kind, train_length in found:
            overlaps.append(
                {
                    "validation_path": val_path,
                    "training_path": train_path,
                    "kind": kind,
                    "validation_normalized_chars": len(characters),
                    "training_normalized_chars": train_length,
                }
            )

    return {
        "schema_version": 1,
        "normalization": "NFD remove combining marks + whitespace collapse; alphanumeric-only containment",
        "minimum_containment_chars": minimum_containment_chars,
        "training_document_count": len(train),
        "validation_document_count": len(validation_paths),
        "clean_validation_paths": clean,
        "excluded_validation_paths": excluded,
        "overlaps": overlaps,
        "limitations": [
            "No near-duplicate, semantic, common-source or author-level independence claim.",
            "Clean means no overlap detected by this audit, not proof of statistical independence.",
            "The shipped v1 model's Full training recipe includes validation; do not treat it as a clean teacher on this split without independent provenance.",
            "No tests/new documents are read by this audit.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository root")
    parser.add_argument("--out", type=Path, default=Path("models/research/split-audit.json"))
    parser.add_argument("--minimum-containment-chars", type=int, default=100)
    args = parser.parse_args()
    if args.minimum_containment_chars < 1:
        parser.error("minimum-containment-chars must be positive")
    root = args.root.resolve()
    training_paths = [p for paths in CORPUS_GROUPS.values() for p in iter_files([root / s for s in paths])]
    validation_paths = list(iter_files([root / VALIDATION_PATH]))
    result = audit_split(
        training_paths, validation_paths, root=root, minimum_containment_chars=args.minimum_containment_chars
    )
    result["corpus_commit"] = subprocess.check_output(
        ["git", "-C", str(root / "hebrew_diacritized"), "rev-parse", "HEAD"], text=True
    ).strip()
    destination = args.out if args.out.is_absolute() else root / args.out
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"{len(result['clean_validation_paths'])} retained, {len(result['excluded_validation_paths'])} excluded; {destination}"
    )


if __name__ == "__main__":
    main()

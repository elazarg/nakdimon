"""Read-only verification of the reviewed 2026-12-09 corpus corrections.

This is the historical first-pass verifier, for corpus revision 28b8d99.
After the subsequent corpus-wide pass, use verify_full_pass.py instead.

Run with the repository's Python environment:
    python research/corpus_quality/verify_corrections.py [--out report.json]

The original SHA256 values bind the exact original working-file bytes, including
their CRLF line endings. They are NOT hashes of normalized text or Git blobs.
Read UTF-8 via read_bytes().decode() and preserve every codepoint when reversing
patches. A checkout that converts line endings will intentionally fail verification.
The optional report must be outside hebrew_diacritized; no corpus files are written.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from nakdimon import hebrew
from nakdimon_train.data import corpus
from nakdimon_train.data.annotations import fixed_text
from nakdimon_train.tokens import decompose_legacy


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "hebrew_diacritized"
QA = DATA / "qa" / "2026-12-09"


def load(path: Path):
    return json.loads(path.read_bytes().decode("utf-8"))


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def corpus_path(relative: str) -> Path:
    path = (DATA / relative).resolve()
    require(path.is_relative_to(DATA.resolve()), f"Path escapes corpus: {relative}")
    return path


def verify() -> dict:
    baseline = load(QA / "original-files.json")
    manifest = load(QA / "corrections.json")
    quarantine = load(QA / "quarantine.json")
    require(
        baseline["original_corpus_revision"]
        == manifest["original_corpus_revision"]
        == quarantine["original_corpus_revision"],
        "Manifest corpus revisions differ",
    )
    documents = {row["path"]: row for row in baseline["documents"]}
    require(len(documents) == len(baseline["documents"]), "Duplicate inventory paths")
    moves = {row["source"]: row for row in quarantine["files"]}
    require(len(moves) == len(quarantine["files"]), "Duplicate quarantine sources")
    require(set(moves) <= documents.keys(), "Unknown quarantine source")
    patches = defaultdict(list)
    ids = set()
    for patch in manifest["patches"]:
        require(patch["id"] not in ids, f"Duplicate patch ID: {patch['id']}")
        ids.add(patch["id"])
        require(patch["path"] in documents, f"Unknown patch path: {patch['path']}")
        require(patch["path"] not in moves, "A quarantined file must not be corrected")
        require(
            patch["sha256"] == documents[patch["path"]]["sha256"],
            f"Original patch hash differs: {patch['id']}",
        )
        patches[patch["path"]].append(patch)
    require(len(ids) == manifest["patch_count"], "Manifest patch count differs")

    counts = dict(
        documents_checked=0,
        unchanged_documents=0,
        corrected_documents=0,
        quarantined_documents=0,
        unchanged_validation_and_test_documents=0,
        reviewed_spans=0,
        legacy_v2_span_parity=0,
        encoded_corrected_documents=0,
    )
    inventory = corpus.load_inventory("v2")
    expected_paths = set()
    for relative, document in documents.items():
        final_relative = (
            moves[relative]["destination"] if relative in moves else relative
        )
        require(
            final_relative not in expected_paths,
            f"Duplicate final path: {final_relative}",
        )
        expected_paths.add(final_relative)
        path = corpus_path(final_relative)
        raw = path.read_bytes()
        counts["documents_checked"] += 1
        if relative in patches:
            require(
                document["role"] == "training_modern",
                f"Edit outside modern training: {relative}",
            )
            text = raw.decode("utf-8")
            adjusted, delta, last_original_end = [], 0, 0
            for patch in sorted(patches[relative], key=lambda p: p["offset"]):
                offset, end = patch["offset"], patch["end"]
                require(
                    offset >= last_original_end
                    and end == offset + len(patch["before"]),
                    f"Invalid or overlapping original span: {patch['id']}",
                )
                require(
                    patch["before"] != patch["after"], f"Empty patch: {patch['id']}"
                )
                require(
                    fixed_text(patch["before"]) == fixed_text(patch["after"]),
                    f"Patch changes non-mark characters: {patch['id']}",
                )
                start = offset + delta
                stop = start + len(patch["after"])
                require(
                    text[start:stop] == patch["after"],
                    f"Corrected span differs: {patch['id']}",
                )
                adjusted.append((start, stop, patch["before"]))
                delta += len(patch["after"]) - len(patch["before"])
                last_original_end = end
                require(
                    hebrew.decompose(patch["after"])
                    == decompose_legacy(patch["after"]),
                    f"Legacy/v2 label mismatch: {patch['id']}",
                )
                counts["reviewed_spans"] += 1
                counts["legacy_v2_span_parity"] += 1
            restored = text
            for start, stop, before in reversed(adjusted):
                restored = restored[:start] + before + restored[stop:]
            require(
                sha(restored.encode("utf-8")) == document["sha256"],
                f"Reverse patches do not recover original raw bytes: {relative}",
            )
            require(
                fixed_text(restored) == fixed_text(text),
                f"Non-mark sequence changed: {relative}",
            )
            require(
                restored.count("\r\n") == text.count("\r\n"),
                f"CRLF count changed: {relative}",
            )
            inventory.encode_items(corpus.read_dotted_file(path))
            counts["encoded_corrected_documents"] += 1
            counts["corrected_documents"] += 1
        else:
            require(
                sha(raw) == document["sha256"], f"Original raw hash differs: {relative}"
            )
            if relative in moves:
                move = moves[relative]
                require(
                    not corpus_path(relative).exists(),
                    f"Quarantine source still exists: {relative}",
                )
                require(
                    sha(raw) == move["sha256"] and len(raw) == move["bytes"],
                    f"Quarantine bytes differ: {relative}",
                )
                counts["quarantined_documents"] += 1
            else:
                counts["unchanged_documents"] += 1
            if document["role"] in {"validation", "corpus_test_modern"}:
                require(relative not in moves, f"Held-out document moved: {relative}")
                counts["unchanged_validation_and_test_documents"] += 1

    actual_paths = {p.relative_to(DATA).as_posix() for p in DATA.rglob("*.txt")}
    require(
        actual_paths == expected_paths,
        f"Corpus path inventory differs: missing={sorted(expected_paths - actual_paths)}, "
        f"extra={sorted(actual_paths - expected_paths)}",
    )
    training_paths = {
        p.resolve()
        for group in corpus.CORPUS_GROUPS.values()
        for p in corpus.iter_files([str(ROOT / folder) for folder in group])
    }
    require(
        all(
            corpus_path(row["destination"]) not in training_paths
            for row in moves.values()
        ),
        "Quarantine is included in a current training group",
    )
    for key, expected in baseline["expected_counts"].items():
        require(
            counts[key] == expected,
            f"Count {key}: expected {expected}, got {counts[key]}",
        )
    return dict(
        status="passed",
        counts=counts,
        original_corpus_revision=baseline["original_corpus_revision"],
        manifest_sha256=sha((QA / "corrections.json").read_bytes()),
        inventory_sha256=sha((QA / "original-files.json").read_bytes()),
        hash_scope=baseline["hash_scope"],
        guarantees=[
            "Every original TXT path is accounted for, including intact quarantined files.",
            "Reversing approved patches recovers each original raw working-file SHA256.",
            "Letters, punctuation, whitespace, and line endings are unchanged by corrections.",
            "All validation and test files retain their original raw hashes and locations.",
            "Every corrected span has identical legacy/v2 parsed labels.",
            "Every corrected document passes the actual v2 reader and inventory encoder.",
            "Quarantined files are excluded from current training groups.",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, help="Optional JSON report outside the corpus directory"
    )
    args = parser.parse_args()
    if args.out is not None:
        require(
            not args.out.resolve().is_relative_to(DATA.resolve()),
            "--out must be outside hebrew_diacritized",
        )
    result = verify()
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out is not None:
        args.out.write_bytes(rendered.encode("utf-8"))
    print(rendered, end="")


if __name__ == "__main__":
    main()

"""Verify the complete mark-only corpus pass, including changed held-out labels.

Run after application: python research/corpus_quality/verify_full_pass.py
The manifests bind raw working-file bytes, including CRLF. No files are written
unless --out is supplied; its destination must be outside the corpus.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import gzip
import json
from pathlib import Path

from nakdimon import hebrew
from nakdimon_train.data import corpus
from nakdimon_train.data.annotations import fixed_text, validate_marks
from nakdimon_train.tokens import decompose_legacy

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "hebrew_diacritized"
QA = DATA / "qa/2026-12-10-full"


def load(path):
    return json.loads(path.read_bytes().decode("utf-8"))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(data=DATA, qa=QA):
    data, qa = Path(data).resolve(), Path(qa).resolve()
    inventory = load(qa / "original-files.json")
    manifest = load(qa / "corrections.json")
    evidence = load(qa / "evidence-index.json")
    for record in evidence["files"]:
        archived = (qa / record["archive"]).resolve()
        require(archived.is_relative_to(qa), "Evidence archive escapes QA directory")
        recovered = gzip.decompress(archived.read_bytes())
        require(sha(recovered) == record["sha256"] and len(recovered) == record["bytes"],
                f"Evidence artifact differs: {record['file']}")
    teachers = load(qa / "teacher-provenance.json")
    teacher_archive = (qa / teachers["archive"]).resolve()
    require(teacher_archive.is_relative_to(qa), "Teacher archive escapes QA directory")
    require(sha(teacher_archive.read_bytes()) == teachers["archive_sha256"], "Teacher archive differs")
    teacher_records = [json.loads(line) for line in gzip.decompress(teacher_archive.read_bytes()).splitlines()]
    teacher_hashes = {row["file"]: sha(row["raw_utf8"].encode("utf-8")) for row in teacher_records}
    require(len(teacher_hashes) == len(teacher_records), "Duplicate teacher artifact")
    require(teacher_hashes == {row["file"]: row["sha256"] for row in teachers["files"]},
            "Original cached teacher artifact hashes differ")
    documents = {row["path"]: row for row in inventory["documents"]}
    require(len(documents) == len(inventory["documents"]), "Duplicate inventory paths")
    require(inventory["original_corpus_revision"] == manifest["original_corpus_revision"],
            "Different source revisions")
    actual = {p.relative_to(data).as_posix() for p in data.rglob("*.txt")}
    require(actual == set(documents), "Corpus TXT path inventory differs")
    by_path = defaultdict(list)
    ids = set()
    for patch in manifest["patches"]:
        require(patch["id"] not in ids, "Duplicate patch ID")
        ids.add(patch["id"])
        require(patch["path"] in documents, "Unknown patch path")
        require(patch["sha256"] == documents[patch["path"]]["sha256"], "Patch hash mismatch")
        by_path[patch["path"]].append(patch)
    require(len(ids) == manifest["patch_count"], "Patch count mismatch")
    counts, roles, sources = Counter(), defaultdict(Counter), Counter()
    token_inventory = corpus.load_inventory("v2")
    final_hashes = []
    for relative, document in documents.items():
        path = (data / relative).resolve()
        require(path.is_relative_to(data), "Path escapes corpus")
        raw = path.read_bytes()
        final_hashes.append({"path": relative, "sha256": sha(raw)})
        counts["documents_checked"] += 1
        role = document["role"]
        roles[role]["documents"] += 1
        if relative not in by_path:
            require(sha(raw) == document["sha256"], f"Unreviewed bytes changed: {relative}")
            counts["unchanged_documents"] += 1
            continue
        edited = raw.decode("utf-8")
        delta, last_end, reverse = 0, 0, []
        for patch in sorted(by_path[relative], key=lambda row: row["offset"]):
            start, end = patch["offset"], patch["end"]
            before, after = patch["before"], patch["after"]
            require(start >= last_end and end == start + len(before), "Overlapping/invalid span")
            require(before != after and fixed_text(before) == fixed_text(after),
                    f"Not a genuine mark-only edit: {patch['id']}")
            validate_marks(after)
            adjusted = start + delta
            require(edited[adjusted:adjusted + len(after)] == after,
                    f"Corrected span differs: {patch['id']}")
            reverse.append((adjusted, adjusted + len(after), before))
            delta += len(after) - len(before)
            last_end = end
            require(hebrew.decompose(after) == decompose_legacy(after),
                    f"Legacy/v2 span label mismatch: {patch['id']}")
            counts["verified_spans"] += 1
            roles[role]["spans"] += 1
            sources[patch["review_source"]] += 1
        restored = edited
        for start, end, before in reversed(reverse):
            restored = restored[:start] + before + restored[end:]
        require(sha(restored.encode("utf-8")) == document["sha256"],
                f"Reverse patches do not recover original bytes: {relative}")
        require(fixed_text(restored) == fixed_text(edited), "Non-mark sequence changed")
        token_inventory.encode_items(corpus.read_dotted_file(path))
        counts["corrected_documents"] += 1
        counts["encoded_corrected_documents"] += 1
        roles[role]["corrected_documents"] += 1
    training_paths = {p.resolve() for group in corpus.CORPUS_GROUPS.values()
                      for p in corpus.iter_files([str(ROOT / folder) for folder in group])}
    quarantine = [data / p for p in documents if p.startswith("quarantine/")]
    require(all(p.resolve() not in training_paths for p in quarantine),
            "Quarantined document entered a training group")
    return {"status": "passed", "original_corpus_revision": inventory["original_corpus_revision"],
            "counts": dict(counts), "by_role": dict(roles), "by_review_source": dict(sources),
            "manifest_sha256": sha((qa / "corrections.json").read_bytes()),
            "inventory_sha256": sha((qa / "original-files.json").read_bytes()),
            "quarantined_documents_excluded_from_training": len(quarantine),
            "archived_review_artifacts_verified": len(evidence["files"]),
            "archived_teacher_artifacts_verified": len(teacher_records),
            "final_documents": final_hashes,
            "guarantees": ["All original TXT paths accounted for; no files moved or removed.",
                "Reversing corrections recovers every original raw working-file SHA256.",
                "Letters, punctuation, spacing, line endings and non-task marks are unchanged.",
                "All corrected spans pass mark validation and legacy/v2 parsed-label parity.",
                "All corrected documents pass the v2 corpus reader and inventory encoder."],
            "limitations": ["Structural integrity is not proof that every linguistic label is correct.",
                "Held-out annotations changed: old and new evaluation scores use different gold labels.",
                "Quarantined stories retain unresolved source/annotation issues and remain excluded."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out:
        require(not args.out.resolve().is_relative_to(DATA.resolve()), "--out must be outside corpus")
    report = verify()
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_bytes(rendered.encode("utf-8"))
    print(json.dumps({k: v for k, v in report.items() if k != "final_documents"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

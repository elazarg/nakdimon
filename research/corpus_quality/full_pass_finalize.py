"""Assemble hash-bound accepted proposals and preflight/apply the full pass.

The selection file explicitly names reviewed artifacts; no discovery or inference
turns a candidate into a correction. Default behavior is read-only preflight.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from nakdimon_train.data.annotations import apply_manifest
from full_pass_review import legacy

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "models/corpus-full"
DATA = ROOT / "hebrew_diacritized"


def load(path):
    return json.loads(path.read_bytes().decode("utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assemble(selection_path):
    selection = load(selection_path)
    inventory = load(OUT / "inventory.json")
    documents = {row["path"]: row for row in inventory["documents"]}
    patches, duplicates, references = {}, [], []
    superseded = {row["id"]: row for row in selection.get("superseded_proposals", [])}
    superseded_seen = set()
    for entry in selection["sources"]:
        source, review_path = OUT / entry["proposals"], OUT / entry["review"]
        proposal, review = load(source), load(review_path)
        if review["source_sha256"] != sha(source):
            raise ValueError(f"Review does not bind current proposal bytes: {source.name}")
        source_rows = proposal.get("patches", proposal.get("proposals"))
        if not isinstance(source_rows, list):
            raise ValueError("Proposal artifact needs patches/proposals list")
        rows = {row["id"]: row for row in source_rows}
        accepted = review["accepted_ids"]
        if len(rows) != len(source_rows) or len(set(accepted)) != len(accepted):
            raise ValueError("Duplicate source or accepted IDs")
        if set(accepted) - rows.keys():
            raise ValueError("Unknown accepted ID")
        overrides = {row["id"]: row for row in review.get("overrides", [])}
        if len(overrides) != len(review.get("overrides", [])) or set(overrides) - set(accepted):
            raise ValueError("Duplicate or unaccepted review override")
        references.append({"source": source.name, "source_sha256": sha(source),
                           "review": review_path.name, "review_sha256": sha(review_path),
                           "proposed": len(rows), "accepted": len(accepted)})
        for identity in accepted:
            if identity in superseded:
                superseded_seen.add(identity)
                continue
            original = rows[identity]
            row = {k: original[k] for k in ["id", "path", "offset", "end", "before", "reason"]}
            row["sha256"] = original.get("sha256", original.get("file_sha256"))
            replacement = overrides.get(identity, original)
            row["after"] = legacy(replacement["after"])
            if identity in overrides:
                row["reason"] += " Second review: " + replacement["reason"]
                row["first_proposed_after"] = original["after"]
            row["role"] = documents[row["path"]]["role"]
            row["review_source"] = entry["label"]
            if row["sha256"] != documents[row["path"]]["sha256"]:
                raise ValueError("Proposal does not bind baseline file")
            key = (row["path"], row["offset"], row["end"])
            if key in patches:
                previous = patches[key]
                if row["before"] != previous["before"] or row["after"] != previous["after"]:
                    raise ValueError(f"Conflicting proposals: {previous['id']} / {identity}")
                duplicates.append({"retained_id": previous["id"], "duplicate_id": identity,
                                   "duplicate_review_source": row["review_source"]})
                continue
            patches[key] = row
    ordered = sorted(patches.values(), key=lambda row: (row["path"], row["offset"]))
    ids = [row["id"] for row in ordered]
    if len(ids) != len(set(ids)):
        raise ValueError("IDs collide across proposal sources")
    if superseded_seen != set(superseded) or any(row["retained_id"] not in ids for row in superseded.values()):
        raise ValueError("Superseded proposal or its retained replacement is absent")
    by_path = defaultdict(list)
    for row in ordered:
        by_path[row["path"]].append(row)
    overlaps = []
    for path, rows in by_path.items():
        for left, right in zip(rows, rows[1:]):
            if left["end"] > right["offset"]:
                overlaps.append(f"{path}: {left['id']} / {right['id']}")
    if overlaps:
        raise ValueError("Overlapping accepted proposals:\n" + "\n".join(overlaps))
    return {"schema_version": 1, "original_corpus_revision": inventory["original_corpus_revision"],
            "date": "2026-12-10", "scope": "All corpus TXT files, including held-out, historical, unused and quarantined files",
            "offset_unit": "Unicode codepoints of original UTF-8 decoded raw bytes, including CRLF; end exclusive",
            "hash_scope": "Raw working-file bytes, not normalized Git blob bytes",
            "patch_count": len(ordered), "corrected_document_count": len(by_path),
            "patches": ordered, "sources": references, "duplicate_proposals": duplicates,
            "superseded_proposals": list(superseded.values()),
            "by_role": dict(Counter(row["role"] for row in ordered)),
            "by_review_source": dict(Counter(row["review_source"] for row in ordered)),
            "limitations": ["A corpus-wide correction pass is not certification of every linguistic label.",
                            "Review methods differ: contextual, grouped second review, and narrowly scoped pipeline restoration.",
                            "Held-out gold labels changed; evaluations must record this corpus revision."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("--manifest-out", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--journal", type=Path)
    args = parser.parse_args()
    manifest = assemble(args.selection)
    report = apply_manifest(DATA, manifest, apply=args.apply, journal_path=args.journal)
    if args.manifest_out:
        args.manifest_out.write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))
    print(json.dumps({k: v for k, v in manifest.items() if k not in {"patches", "duplicate_proposals"}}, ensure_ascii=False, indent=2))
    print(json.dumps({"application_status": report["status"], "identical_duplicate_proposals": len(manifest["duplicate_proposals"])}))


if __name__ == "__main__":
    main()

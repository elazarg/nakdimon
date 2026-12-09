"""Small read-only views and exact-span proposal builder for full-pass review."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

from nakdimon_train.data.annotations import fixed_text, letter_anchors, render_annotations, MARK_CODES

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "models/corpus-full"
DATA = ROOT / "hebrew_diacritized"


def groups():
    return [json.loads(line) for line in (OUT / "variants.jsonl").read_text(encoding="utf-8").splitlines()]


def legacy(text):
    """Reorder reviewed task marks, without changing any source letters."""
    inverse = {value: key for key, value in MARK_CODES.items()}
    anchors = letter_anchors(text)
    rows = []
    for i, anchor in enumerate(anchors):
        end = anchors[i+1]["offset"] if i+1 < len(anchors) else len(text)
        rows.append({"index": i, "marks": [inverse[c] for c in text[anchor["offset"]+1:end] if c in inverse]})
    return render_annotations(text, rows)


def build_proposals(decisions, destination):
    """Decisions have occurrence IDs, explicit replacement, and contextual reason.

    No wildcard propagation: reviewers must explicitly enumerate every occurrence.
    """
    occurrences = {occ["id"]: occ for group in groups() for occ in group["occurrences"]}
    patches, seen = [], set()
    for decision in decisions:
        replacement = legacy(decision["after"])
        for occurrence_id in decision["ids"]:
            if occurrence_id in seen:
                raise ValueError(f"duplicate decision {occurrence_id}")
            seen.add(occurrence_id)
            occurrence = occurrences[occurrence_id]
            raw = (DATA / occurrence["path"]).read_bytes()
            text = raw.decode("utf-8")
            if hashlib.sha256(raw).hexdigest() != occurrence["sha256"]:
                raise ValueError("stale corpus hash")
            if text[occurrence["offset"]:occurrence["end"]] != occurrence["before"]:
                raise ValueError("stale corpus slice")
            if fixed_text(replacement) != fixed_text(occurrence["before"]):
                raise ValueError(f"replacement respells {occurrence_id}")
            if replacement == occurrence["before"]:
                raise ValueError("no-op proposal")
            patches.append({**occurrence, "after": replacement, "reason": decision["reason"]})
    payload = {"schema_version": 1, "patches": patches,
               "scope": "Enumerated contextual occurrences only; frequency does not authorize a correction."}
    Path(destination).write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n', encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--contexts", action="store_true")
    parser.add_argument("--plain-context", action="store_true", help="remove context marks only for compact semantic reading")
    args = parser.parse_args()
    rows = [r for r in groups() if args.domain is None or r["domain"] == args.domain]
    if args.ids:
        rows = [r for r in rows if r["id"] in args.ids]
    else:
        rows = rows[args.start:args.start+args.count]
    for row in rows:
        print(f'{row["id"]} {row["domain"]}: {row["form"]} -> {row["dominant"]} ; occurrences={len(row["occurrences"])} ref={row["reference_count"]}')
        if args.contexts:
            for occ in row["occurrences"]:
                context = occ["context"]
                if args.plain_context:
                    context = "".join(c for c in context if not unicodedata.category(c).startswith("M"))
                print(f'  {occ["id"]} {occ["path"]}@{occ["offset"]}: {context!r}')


if __name__ == "__main__":
    main()

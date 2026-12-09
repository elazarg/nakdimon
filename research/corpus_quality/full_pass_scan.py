"""Inventory every document and find contextual review candidates without edits.

Every occurrence of a selected variant is retained; there is no example cap.
Frequency is a triage signal only, never a correction rule. Training references
exclude held-out and quarantined labels. All offsets retain raw CRLF bytes.
"""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import subprocess
import unicodedata

from nakdimon_train.data.audit import WORD, LETTERS, role

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "hebrew_diacritized"
OUT = ROOT / "models/corpus-full"


def domain(path):
    top = path.parts[0]
    if top in {"modern", "dictaTestCorpus", "validation", "test_modern"}:
        return "modern"
    if top in {"shortstoryproject_Dicta", "shortstoryproject_predotted"}:
        return "literary"
    return top


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    references = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    docs, contents = [], []
    for path in sorted(DATA.rglob("*.txt")):
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        relative = path.relative_to(DATA)
        kind, register = role(relative), domain(relative)
        tokens = []
        for match in WORD.finditer(text):
            bare = "".join(c for c in match.group() if c in LETTERS)
            form = unicodedata.normalize("NFC", match.group())
            tokens.append((match.start(), match.end(), bare, form))
            if kind not in {"validation", "corpus_test_modern"} and relative.parts[0] != "quarantine":
                references[register][bare][form] += 1
        document = {"path": relative.as_posix(), "sha256": hashlib.sha256(raw).hexdigest(),
                    "role": kind, "domain": register, "characters": len(text),
                    "hebrew_letters": sum(c in LETTERS for c in text), "tokens": len(tokens)}
        docs.append(document)
        contents.append((document, text, tokens))
    selected = {}
    for register, words in references.items():
        for bare, forms in words.items():
            total = sum(forms.values())
            if len(bare) < 2 or total < 20:
                continue
            dominant, count = forms.most_common(1)[0]
            if count / total < 0.90:
                continue
            selected[register, bare] = (dominant, count, total, forms)
    groups = {}
    for document, text, tokens in contents:
        for start, end, bare, form in tokens:
            reference = selected.get((document["domain"], bare))
            if reference is None or form == reference[0]:
                continue
            dominant, count, total, forms = reference
            key = document["domain"], bare, form
            if key not in groups:
                groups[key] = {"domain": key[0], "bare": bare, "form": form,
                               "dominant": dominant, "reference_count": total,
                               "dominant_count": count, "form_count": forms[form], "occurrences": []}
            groups[key]["occurrences"].append({"path": document["path"], "sha256": document["sha256"],
                "role": document["role"], "offset": start, "end": end, "before": text[start:end],
                "context": text[max(0, start-100):min(len(text),end+100)]})
    ordered = sorted(groups.values(), key=lambda row: (row["domain"], -row["dominant_count"], row["bare"], row["form"]))
    for i, row in enumerate(ordered):
        row["id"] = f"variant-{i:05d}"
        for j, occurrence in enumerate(row["occurrences"]):
            occurrence["id"] = f'{row["id"]}-{j:04d}'
    totals = collections.defaultdict(lambda: collections.Counter())
    for row in ordered:
        totals[row["domain"]]["groups"] += 1
        totals[row["domain"]]["occurrences"] += len(row["occurrences"])
    inventory = {"schema_version": 1, "original_corpus_revision": subprocess.check_output(
        ["git", "-C", str(DATA), "rev-parse", "HEAD"], text=True).strip(),
        "scope": "Every TXT document, including held-out, historical and quarantine",
        "documents": docs, "candidate_counts": dict(totals),
        "limitations": ["Frequency only selects review candidates, not replacements.",
                        "No cap on occurrences. No held-out or quarantined labels enter training reference counts.",
                        "This scan does not establish correctness of unflagged labels."]}
    (OUT / "inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2)+'\n', encoding="utf-8")
    with (OUT / "variants.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in ordered:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    print(json.dumps({"documents": len(docs), "tokens": sum(row["tokens"] for row in docs),
                      "candidate_counts": dict(totals)}))


if __name__ == "__main__":
    main()

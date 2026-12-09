"""Read-only corpus integrity audit; no linguistic corrections are applied."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import subprocess
import unicodedata

LETTERS = set(chr(c) for c in range(0x5D0, 0x5EB))
MARKS = set(chr(c) for c in range(0x591, 0x5C8) if unicodedata.category(chr(c)) == "Mn")
VOWELS = set(chr(c) for c in range(0x5B0, 0x5BC)) | {"\u05c7"}
TASK_MARKS = VOWELS | {"\u05bc", "\u05c1", "\u05c2", "\u05bf"}
WORD = re.compile(r"[\u05d0-\u05ea][\u05d0-\u05ea\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]*")


def role(path):
    top = path.parts[0]
    if top in {"modern", "dictaTestCorpus"}:
        return "training_modern"
    if top == "shortstoryproject_Dicta":
        return "training_automatic"
    if top in {"poetry", "rabanit", "pre_modern", "shortstoryproject_predotted"}:
        return "training_premodern"
    if top == "validation":
        return "validation"
    if top == "test_modern":
        return "corpus_test_modern"
    return "unused_by_current_training"


def audit(corpus_root: Path, output_root: Path):
    CORPUS = corpus_root.resolve(strict=True)
    OUT = output_root.resolve()
    if OUT.is_relative_to(CORPUS):
        raise ValueError("audit output must be outside the corpus")
    OUT.mkdir(parents=True, exist_ok=True)
    documents, issues = [], []
    counts = collections.defaultdict(collections.Counter)
    variants = collections.defaultdict(collections.Counter)
    occurrences = collections.defaultdict(list)
    for path in sorted(CORPUS.rglob("*")):
        if not path.is_file() or ".git" in path.parts or path.suffix != ".txt":
            continue
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        relative = path.relative_to(CORPUS)
        kind = role(relative)
        hcount = sum(c in LETTERS for c in text)
        mcount = sum(c in TASK_MARKS for c in text)
        documents.append(
            {
                "path": relative.as_posix(),
                "role": kind,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "characters": len(text),
                "hebrew_letters": hcount,
                "task_marks": mcount,
                "is_nfc": text == unicodedata.normalize("NFC", text),
            }
        )
        counts[kind]["documents"] += 1
        counts[kind]["hebrew_letters"] += hcount
        counts[kind]["task_marks"] += mcount

        def record(category, start, end, detail=None, replacement=None):
            counts[kind][category] += 1
            item = {
                "category": category,
                "path": relative.as_posix(),
                "role": kind,
                "offset": start,
                "end": end,
                "line": text.count("\n", 0, start) + 1,
                "text": text[start:end],
                "context": text[max(0, start - 65) : min(len(text), end + 65)],
            }
            if detail is not None:
                item["detail"] = detail
            if replacement is not None:
                item["mechanical_deduplication"] = replacement
            issues.append(item)

        index = 0
        while index < len(text):
            start = index
            base = text[index]
            index += 1
            while index < len(text) and text[index] in MARKS:
                index += 1
            marks = text[start + 1 : index]
            if base in MARKS:
                record("orphan_mark", start, index)
                continue
            if not marks:
                continue
            if base not in LETTERS:
                record("mark_on_non_hebrew_base", start, index)
                continue
            repeated = [c for c, n in collections.Counter(marks).items() if n > 1]
            if repeated:
                # Repeated identical combining marks are idempotent labels. This is a
                # candidate only; the main process reviews before applying anything.
                unique = "".join(dict.fromkeys(marks))
                record("duplicate_identical_marks", start, index, [f"U+{ord(c):04X}" for c in repeated], base + unique)
            vowel_set = sorted(set(marks) & VOWELS)
            if len(vowel_set) > 1:
                record("conflicting_vowels", start, index, [f"U+{ord(c):04X}" for c in vowel_set])
            dots = set(marks) & {"\u05c1", "\u05c2"}
            if len(dots) > 1:
                record("conflicting_shin_dots", start, index)
            if dots and base != "ש":
                record("shin_dot_on_other_letter", start, index)
            if "\u05bc" in marks and base in "אחער":
                record("dagesh_on_rare_letter_review_only", start, index)
            if base in "םןץ" and set(marks) & VOWELS:
                record("vowel_on_final_letter_review_only", start, index)

        for line_match in re.finditer(r"[^\r\n]+", text):
            line = line_match.group()
            nheb = sum(c in LETTERS for c in line)
            if nheb >= 40 and not any(c in TASK_MARKS for c in line):
                record("unmarked_long_line_review_only", *line_match.span())

        if kind == "training_modern":
            for word in WORD.finditer(text):
                dotted = unicodedata.normalize("NFC", word.group())
                undotted = "".join(c for c in dotted if c in LETTERS)
                if len(undotted) < 2:
                    continue
                variants[undotted][dotted] += 1
                if len(occurrences[(undotted, dotted)]) < 10:
                    occurrences[(undotted, dotted)].append(
                        {
                            "path": relative.as_posix(),
                            "offset": word.start(),
                            "line": text.count("\n", 0, word.start()) + 1,
                            "context": text[max(0, word.start() - 80) : word.end() + 80],
                        }
                    )
    contrast = []
    for word, forms in variants.items():
        total = sum(forms.values())
        if total < 20 or len(forms) < 2:
            continue
        dominant, count = forms.most_common(1)[0]
        if count / total < 0.9:
            continue
        for alternative, n in forms.items():
            if alternative == dominant:
                continue
            contrast.append(
                {
                    "undotted": word,
                    "total": total,
                    "dominant": dominant,
                    "dominant_count": count,
                    "alternative": alternative,
                    "alternative_count": n,
                    "context_examples": occurrences[(word, alternative)],
                    "warning": "Frequency is a triage signal, not proof: morphology and context can differ.",
                }
            )
    contrast.sort(key=lambda x: (x["dominant_count"], -x["alternative_count"]), reverse=True)
    summary = {
        "corpus_revision": subprocess.check_output(["git", "-C", str(CORPUS), "rev-parse", "HEAD"], text=True).strip(),
        "working_tree_dirty": bool(
            subprocess.check_output(["git", "-C", str(CORPUS), "status", "--porcelain"], text=True).strip()
        ),
        "scope": "All .txt files; current training roles separated from validation/test/unused.",
        "counts_by_role": dict(counts),
        "documents": documents,
        "limitations": [
            "No linguistic rules were applied to alter text.",
            "Review-only flags are not established errors.",
            "Minority word variants are not automatically incorrect.",
            "Source offsets count Python Unicode code points in original UTF-8-decoded files.",
        ],
    }
    (OUT / "integrity.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "issues.json").write_text(json.dumps(issues, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "modern-variants.json").write_text(json.dumps(contrast, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "documents": len(documents),
                "issues": len(issues),
                "variant_pairs": len(contrast),
                "counts_by_role": dict(counts),
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("hebrew_diacritized"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audit(args.root, args.out)


if __name__ == "__main__":
    main()

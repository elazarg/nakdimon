import json
from pathlib import Path
import re

from nakdimon_train.data.annotations import (
    fixed_text,
    letter_anchors,
    render_annotations,
)

BASE = Path(__file__).parent
STRIP = re.compile("[\u05b0-\u05bd\u05bf\u05c1\u05c2\u05c7]")
inputs = json.loads((BASE / "challenge-inputs.json").read_text(encoding="utf-8"))
report = {
    "design": "24 deliberately difficult full-spelling sentences; one independent fresh agent per prompt; not a population estimate or causal tokenizer experiment",
    "conditions": {},
}
for condition in ["a", "b"]:
    outputs = {
        r["id"]: r["text"]
        for r in json.loads(
            (BASE / f"probe-{condition}.json").read_text(encoding="utf-8")
        )
    }
    changed = []
    word_changes = 0
    words = 0
    for row in inputs:
        original = row["text"]
        output = outputs[row["id"]]
        stripped = STRIP.sub("", output)
        originals, actuals = original.split(), stripped.split()
        if len(originals) != len(actuals):
            raise ValueError(
                f"Condition {condition}, case {row['id']}: word count changed; positional metric is not valid"
            )
        words += len(originals)
        pairs = [(a, b) for a, b in zip(originals, actuals) if a != b]
        word_changes += len(pairs)
        if original != stripped:
            changed.append(
                {
                    "id": row["id"],
                    "original": original,
                    "output": output,
                    "undotted_output": stripped,
                    "word_changes": pairs,
                }
            )
    report["conditions"][condition] = {
        "sentences": len(inputs),
        "words": words,
        "base_changed_sentences": len(changed),
        "base_changed_words": word_changes,
        "changes": changed,
    }
(BASE / "probe-results.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(
    json.dumps(
        {
            k: {x: y for x, y in v.items() if x != "changes"}
            for k, v in report["conditions"].items()
        }
    )
)

indexed = json.loads((BASE / "challenge-indexed.json").read_text(encoding="utf-8"))
annotations = json.loads((BASE / "probe-c.json").read_text(encoding="utf-8"))
by_id = {row["id"]: row["annotations"] for row in annotations}
if len(by_id) != len(annotations) or set(by_id) != {
    row["id"] for row in indexed["cases"]
}:
    raise ValueError("Indexed outputs must cover each challenge case exactly once")
cases, rendered = [], []
for row in indexed["cases"]:
    if row["anchors"] != letter_anchors(row["text"]):
        raise ValueError("Recorded anchors differ from the immutable input")
    output = render_annotations(row["text"], by_id[row["id"]])
    if fixed_text(output) != row["text"]:
        raise ValueError("Indexed annotation changed the input")
    cases.append(
        {
            "id": row["id"],
            "accepted": True,
            "letters": len(row["anchors"]),
            "base_preserved": True,
        }
    )
    rendered.append({"id": row["id"], "text": output})
indexed_report = {
    "cases": cases,
    "outputs": rendered,
    "note": "Structural preservation only; linguistic accuracy not established",
}
(BASE / "probe-c-results.json").write_text(
    json.dumps(indexed_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print(
    json.dumps(
        {
            "c": {
                "validated_sentences": len(cases),
                "validated_letter_anchors": sum(row["letters"] for row in cases),
            }
        }
    )
)

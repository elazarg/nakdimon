"""Public tokenizer proxy measurements; no claim about the chat model tokenizer."""

import json
from pathlib import Path
import sys
import unicodedata

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE / "analysis-deps"))
import tiktoken

inputs = json.loads((BASE / "challenge-inputs.json").read_text(encoding="utf-8"))
a = json.loads((BASE / "probe-a.json").read_text(encoding="utf-8"))
b = json.loads((BASE / "probe-b.json").read_text(encoding="utf-8"))
versions = {
    "undotted_input": inputs,
    "ordinary_dotted": a,
    "spelling_preserved_dotted": b,
}
report = {
    "tiktoken_version": tiktoken.__version__,
    "limitations": [
        "Public proxy tokenizers, not verified tokenization of the agent model.",
        "Counts measure fragmentation and representational cost, not causation.",
        "Ordinary and spelling-preserved generations differ in marks too; they are not a controlled lexical likelihood comparison.",
        "The generation experiment holds the model family fixed and varies prompts, not tokenizer or training distribution.",
    ],
    "encodings": {},
}
for name in ["o200k_base", "cl100k_base"]:
    encoder = tiktoken.get_encoding(name)
    counts = {}
    for label, rows in versions.items():
        texts = [unicodedata.normalize("NFC", row["text"]) for row in rows]
        counts[label] = {
            "tokens": sum(len(encoder.encode(text)) for text in texts),
            "codepoints": sum(map(len, texts)),
            "sentences": len(texts),
        }
    counts["matched_examples"] = [
        {"text": s, "tokens": len(encoder.encode(s)), "ids": encoder.encode(s)}
        for s in [
            "מילים",
            "מִלִּים",
            "מִילִּים",
            "חוקים",
            "חֻקִּים",
            "חוּקִּים",
            "כיתה",
            "כִּתָּה",
            "כִּיתָּה",
        ]
    ]
    report["encodings"][name] = counts
(BASE / "tokenizer-results.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(
    json.dumps(
        {
            name: {
                key: value for key, value in counts.items() if key != "matched_examples"
            }
            for name, counts in report["encodings"].items()
        }
    )
)

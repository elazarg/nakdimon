"""Read-only, whole-corpus model disagreement triage with raw-file offsets.

The frozen model is evidence for review, never gold. Every document and Hebrew
letter is accounted for; all threshold-qualified word candidates are retained.
Training-set agreement is especially uninformative because the model has seen
much of this corpus. Historical register, qere/ketiv and unannotated passages
can cause confident but inappropriate suggestions. This does not edit labels,
train a model, evaluate benchmark accuracy or select a checkpoint on test data.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
from dataclasses import asdict
import hashlib
import heapq
import json
from pathlib import Path
import subprocess
import shutil
import time
import unicodedata

import numpy as np
import torch

from nakdimon import hebrew
from nakdimon.encode import Inventory
from nakdimon.runtime import _ownership_cuts, _window_starts
from nakdimon.spec import load_spec
from nakdimon_train.data.audit import WORD, role
from nakdimon_train.recurrent import NakdimonRecurrent, RecurrentConfig

VOWELS = set(chr(i) for i in range(0x05B0, 0x05BC)) | {"\u05c7"}
TASK_MARKS = VOWELS | {"\u05bc", "\u05bf", "\u05c1", "\u05c2"}
HEADS = ("niqqud", "dagesh", "sin")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def decode_tables(inventory):
    return [inventory._niqqud_decode, inventory._dagesh_decode, inventory._sin_decode]


def gold_channels(letter, marks, inventory, notes):
    """Decode one cluster without losing offsets or silently resolving conflicts.

    Qamats qatan and holam haser are folded only in the scoring view. This
    bypasses the runtime parser's unsupported U+05C7 without changing corpus
    bytes. Conflicting channels are marked -1 and explicitly counted.
    """
    applicable = [hebrew.can_niqqud(letter), hebrew.can_dagesh(letter), hebrew.can_sin(letter)]
    labels = [hebrew.RAFE if flag else "" for flag in applicable]
    invalid = [False, False, False]
    vowels = [m for m in marks if m in VOWELS]
    dots = [m for m in marks if m in {"\u05c1", "\u05c2"}]
    dageshes = marks.count("\u05bc")
    if len(vowels) > 1 or (vowels and "\u05bf" in marks):
        invalid[0] = True
        notes["unscorable_conflicting_vowel_clusters"] += 1
    elif vowels:
        labels[0] = vowels[0]
        if labels[0] == "\u05c7":
            labels[0] = "\u05b8"
            notes["qamats_qatan_folded_for_scoring_only"] += 1
        if labels[0] == "\u05ba":
            labels[0] = "\u05b9"
            notes["holam_haser_folded_for_scoring_only"] += 1
    if len(dots) > 1:
        invalid[2] = True
        notes["unscorable_conflicting_shin_dot_clusters"] += 1
    elif dots:
        labels[2] = dots[0]
    if dageshes > 1:
        invalid[1] = True
        if letter == "ו":
            invalid[0] = True
        notes["unscorable_duplicate_dagesh_clusters"] += 1
    elif dageshes:
        labels[1] = "\u05bc"
        if letter == "ו" and not vowels:
            labels[0], labels[1] = "\u05bc", hebrew.RAFE
    maps = [inventory.niqqud_encode, inventory.dagesh_encode, inventory.sin_encode]
    return [
        -1 if bad else table.get(value, -1) if allowed else 0
        for value, table, allowed, bad in zip(labels, maps, applicable, invalid)
    ]


def prepare(text, inventory):
    words = list(WORD.finditer(text))
    ids, gold, anchors, positions, word_ids = [], [], [], [], []
    notes = Counter()
    strip = set(load_spec()["text_cleanup"]["strip"])
    cursor = word_index = 0
    previous_space = False
    while cursor < len(text):
        start = cursor
        base = text[cursor]
        cursor += 1
        if "א" <= base <= "ת":
            while cursor < len(text) and unicodedata.category(text[cursor]).startswith("M"):
                cursor += 1
            marks = text[start + 1 : cursor]
            while word_index < len(words) and words[word_index].end() <= start:
                word_index += 1
            assert word_index < len(words) and words[word_index].start() <= start < words[word_index].end()
            positions.append(len(ids))
            anchors.append((start, cursor))
            word_ids.append(word_index)
            ids.append(inventory.letters_encode[hebrew.normalize_char(base)])
            gold.append(gold_channels(base, marks, inventory, notes))
            previous_space = False
        elif base in TASK_MARKS or (unicodedata.category(base).startswith("M") and "\u0591" <= base <= "\u05c7"):
            notes["orphan_hebrew_marks_excluded_from_model_input"] += 1
        elif base in strip:
            notes["cleanup_characters_excluded_from_model_input"] += 1
        elif base.isspace():
            if not previous_space:
                ids.append(inventory.letters_encode[" "])
                gold.append([0, 0, 0])
                previous_space = True
        else:
            ids.append(inventory.letters_encode[hebrew.normalize_char(base)])
            gold.append([0, 0, 0])
            previous_space = False
    assert len(anchors) == sum("א" <= c <= "ת" for c in text)
    return {
        "ids": np.asarray(ids, dtype=np.int64),
        "gold": np.asarray(gold, dtype=np.int16).reshape(-1, 3),
        "positions": np.asarray(positions, dtype=np.int64),
        "anchors": anchors,
        "word_ids": np.asarray(word_ids, dtype=np.int64),
        "words": words,
        "notes": notes,
    }


@torch.inference_mode()
def score(model, document, *, window, overlap, batch_size, device):
    ids, gold = document["ids"], document["gold"]
    length = len(ids)
    predicted = np.zeros((length, 3), dtype=np.int16)
    p_pred = np.zeros((length, 3), dtype=np.float32)
    p_gold = np.zeros((length, 3), dtype=np.float32)
    if not length:
        return predicted, p_pred, p_gold, 0
    starts = _window_starts(length, window, overlap)
    cuts = _ownership_cuts(starts, window, length)
    assigned = 0
    for batch_start in range(0, len(starts), batch_size):
        batch_starts = starts[batch_start : batch_start + batch_size]
        batch_ids = np.zeros((len(batch_starts), window), dtype=np.int64)
        batch_gold = np.zeros((len(batch_starts), window, 3), dtype=np.int64)
        for row, start in enumerate(batch_starts):
            width = min(window, length - start)
            batch_ids[row, :width] = ids[start : start + width]
            batch_gold[row, :width] = np.maximum(gold[start : start + width], 0)
        logits = model(torch.from_numpy(batch_ids).to(device))
        targets = torch.from_numpy(batch_gold).to(device)
        classes, maxima, gold_probs = [], [], []
        for head, output in enumerate(logits):
            probs = torch.softmax(output.float(), dim=-1)
            maximum, prediction = probs.max(dim=-1)
            classes.append(prediction.cpu().numpy())
            maxima.append(maximum.cpu().numpy())
            gold_probs.append(probs.gather(-1, targets[:, :, head, None]).squeeze(-1).cpu().numpy())
        for row, start in enumerate(batch_starts):
            end = cuts[batch_start + row]
            lo, hi = assigned - start, end - start
            for head in range(3):
                predicted[assigned:end, head] = classes[head][row, lo:hi]
                p_pred[assigned:end, head] = maxima[head][row, lo:hi]
                p_gold[assigned:end, head] = gold_probs[head][row, lo:hi]
            assigned = end
    assert assigned == length
    return predicted, p_pred, p_gold, len(starts)


def model_word(text, anchors, anchor_indices, positions, predicted, tables):
    output = []
    for anchor_index in anchor_indices:
        start, end = anchors[anchor_index]
        letter = text[start]
        niqqud, dagesh, sin = [tables[h][int(predicted[positions[anchor_index], h])] for h in range(3)]
        marks = (
            (dagesh if hebrew.can_dagesh(letter) else "")
            + (sin if hebrew.can_sin(letter) else "")
            + (niqqud if hebrew.can_niqqud(letter) else "")
        ).replace(hebrew.RAFE, "")
        immutable = "".join(c for c in text[start + 1 : end] if c not in TASK_MARKS)
        output.append(letter + marks + immutable)
    return "".join(output)


def process(path, corpus, model, inventory, args):
    started = time.monotonic()
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    relative = path.relative_to(corpus)
    kind = "quarantine" if relative.parts[0] == "quarantine" else role(relative)
    document = prepare(text, inventory)
    predicted, p_pred, p_gold, windows = score(
        model, document, window=args.window, overlap=args.overlap, batch_size=args.batch_size, device=args.device
    )
    positions = document["positions"]
    gold = document["gold"][positions]
    prediction, confidence, gold_probability = predicted[positions], p_pred[positions], p_gold[positions]
    eligible = gold > 0
    disagrees = eligible & (prediction != gold)
    strong = disagrees & (prediction > 0) & (confidence >= args.min_prediction) & (gold_probability <= args.max_gold)
    margins = np.log(np.maximum(confidence, 1e-30)) - np.log(np.maximum(gold_probability, 1e-30))
    selected_anchor_ids, selected_heads = np.where(strong)
    by_word = {}
    for anchor_id, head in zip(selected_anchor_ids.tolist(), selected_heads.tolist()):
        by_word.setdefault(int(document["word_ids"][anchor_id]), []).append((anchor_id, head))
    tables = decode_tables(inventory)
    candidates = []
    sha = digest(raw)
    newline_offsets = [i for i, char in enumerate(text) if char == "\n"]
    for word_id, selected in by_word.items():
        match = document["words"][word_id]
        lo = int(np.searchsorted(document["word_ids"], word_id, side="left"))
        hi = int(np.searchsorted(document["word_ids"], word_id, side="right"))
        strong_heads = []
        for anchor_id, head in selected:
            start, end = document["anchors"][anchor_id]
            strong_heads.append({
                "offset": start, "end": end, "head": HEADS[head],
                "gold_label": tables[head][int(gold[anchor_id, head])],
                "model_label": tables[head][int(prediction[anchor_id, head])],
                "gold_probability": float(gold_probability[anchor_id, head]),
                "model_probability": float(confidence[anchor_id, head]),
                "log_probability_ratio": float(margins[anchor_id, head]),
            })
        candidates.append({
            "path": relative.as_posix(), "role": kind, "source_sha256": sha,
            "offset": match.start(), "end": match.end(), "line": bisect_left(newline_offsets, match.start()) + 1,
            "before": match.group(),
            "undotted": "".join(c for c in match.group() if "א" <= c <= "ת"),
            "model_token_not_gold": model_word(text, document["anchors"], range(lo, hi), positions, predicted, tables),
            "rank_score": max(h["log_probability_ratio"] for h in strong_heads),
            "strong_disagreements": strong_heads,
            "context": text[max(0, match.start() - 120) : min(len(text), match.end() + 120)],
            "source_word_has_task_marks": any(c in TASK_MARKS for c in match.group()),
            "historical_or_unknown_register": kind in {"training_premodern", "unused_by_current_training"},
            "status": "model_outlier_requires_contextual_review_not_a_correction",
        })
    valid_probs = gold_probability[eligible]
    coverage = {
        "path": relative.as_posix(), "role": kind, "source_sha256": sha, "status": "scored",
        "bytes": len(raw), "raw_codepoints": len(text), "whitespace_tokens": len(text.split()),
        "hebrew_word_tokens": len(document["words"]), "hebrew_letters": len(positions),
        "model_input_characters": len(document["ids"]), "model_windows": windows,
        "scored_hebrew_letters": len(positions), "scorable_gold_channels": int(eligible.sum()),
        "unscorable_gold_channels": int((gold < 0).sum()),
        "channel_disagreements": int(disagrees.sum()), "strong_channel_disagreements": int(strong.sum()),
        "threshold_word_candidates": len(candidates),
        "gold_probability_quantiles": {
            str(q): float(np.quantile(valid_probs, q)) for q in (0, 0.01, 0.1, 0.5, 0.9, 0.99, 1)
        } if len(valid_probs) else {},
        "mean_gold_negative_log_probability": float(-np.log(np.maximum(valid_probs, 1e-30)).mean()) if len(valid_probs) else None,
        "scoring_normalization_and_conflict_notes": dict(document["notes"]),
        "seconds": time.monotonic() - started,
    }
    assert digest(path.read_bytes()) == sha, f"source changed while scoring: {relative}"
    return coverage, candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("hebrew_diacritized"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/research/final/model.pt"))
    parser.add_argument("--out", type=Path, default=Path("models/corpus-full/model-all"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--min-prediction", type=float, default=0.99)
    parser.add_argument("--max-gold", type=float, default=0.01)
    parser.add_argument("--limit", type=int, default=0, help="0 scores every file; positive values are explicit pilot runs")
    parser.add_argument("--resume-from", type=Path, help="reuse a completed prefix run after verifying every source hash and scoring parameter")
    args = parser.parse_args()
    assert 0 < args.min_prediction <= 1 and 0 <= args.max_gold < args.min_prediction
    assert 0 <= args.overlap < args.window and args.batch_size > 0 and args.limit >= 0
    root, out = args.root.resolve(strict=True), args.out.resolve()
    if out.is_relative_to(root) or out.exists():
        raise ValueError("output must be a NEW directory outside the corpus")
    torch.set_num_threads(4)
    checkpoint_bytes = args.checkpoint.read_bytes()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = NakdimonRecurrent(RecurrentConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.to(args.device).eval()
    inventory = Inventory(load_spec()["inventories"]["v2"])
    all_paths = sorted(root.rglob("*.txt"))
    paths = all_paths[: args.limit] if args.limit else all_paths
    prior_coverage, prior_provenance = [], None
    if args.resume_from:
        prior_provenance = json.loads((args.resume_from / "provenance.json").read_text(encoding="utf-8"))
        if prior_provenance["status"] != "completed" or prior_provenance["checkpoint_sha256"] != digest(checkpoint_bytes):
            raise ValueError("resume requires a completed run of the same checkpoint")
        for key in ("device", "batch_size", "window", "overlap", "min_prediction", "max_gold"):
            if prior_provenance["parameters"][key] != getattr(args, key):
                raise ValueError(f"resume scoring parameter differs: {key}")
        for name in ("coverage", "outliers"):
            if digest((args.resume_from / f"{name}.jsonl").read_bytes()) != prior_provenance[f"{name}_sha256"]:
                raise ValueError(f"resume artifact changed: {name}")
        with (args.resume_from / "coverage.jsonl").open(encoding="utf-8") as stream:
            prior_coverage = [json.loads(row) for row in stream]
        if [r["path"] for r in prior_coverage] != [p.relative_to(root).as_posix() for p in paths[:len(prior_coverage)]]:
            raise ValueError("resume coverage is not the exact current corpus prefix")
        for record in prior_coverage:
            if digest((root / record["path"]).read_bytes()) != record["source_sha256"]:
                raise ValueError(f"resume source hash changed: {record['path']}")
    out.mkdir(parents=True)
    provenance = {
        "schema_version": 1, "status": "running", "corpus_root": str(root), "corpus_revision": revision(root),
        "source_revision": revision(Path.cwd()), "script_sha256": digest(Path(__file__).read_bytes()),
        "checkpoint": str(args.checkpoint), "checkpoint_sha256": digest(checkpoint_bytes),
        "model_config": asdict(model.cfg), "checkpoint_experiment": checkpoint.get("experiment"),
        "torch_version": torch.__version__, "device": args.device,
        "gpu": torch.cuda.get_device_name() if args.device.startswith("cuda") else None,
        "inventory_spec_sha256": digest(json.dumps(load_spec(), ensure_ascii=False, sort_keys=True).encode()),
        "all_corpus_documents": len(all_paths), "selected_documents": len(paths),
        "parameters": {k: v for k, v in vars(args).items() if k not in {"root", "checkpoint", "out", "resume_from"}},
        "resume_source": str(args.resume_from) if args.resume_from else None,
        "resume_source_script_sha256": prior_provenance["script_sha256"] if prior_provenance else None,
        "offset_convention": "Python codepoints in original_file_bytes.decode('utf-8'), retaining CRLF; end exclusive",
        "candidate_rule": "At least one scorable applicable channel differs with model_probability >= min_prediction and gold_probability <= max_gold; no per-document cap on stored candidates.",
        "model_view": "Source Hebrew letters are unchanged; whitespace is collapsed for training-compatible context; cantillation and Hebrew combining marks are excluded from model input; raw spans preserve all marks.",
        "limitations": [
            "Model disagreement is not evidence sufficient to change any corpus annotation.",
            "The model was trained on much of this corpus; agreement is not independent label validation.",
            "Historical register, Biblical qere/ketiv, names, dialect and incomplete annotation may yield confident false positives.",
            "Held-out data are scored for corpus auditing only, not model selection, training or performance claims.",
            "Qamats qatan and holam haser are folded only in the scoring view; contradictory gold channels are excluded and counted.",
            "Every candidate needs a separate human or independent contextual review and hash-guarded mark-only proposal.",
        ],
    }
    write_json(out / "provenance.json", provenance)
    totals, roles = Counter(), {}
    top, serial = [], 0
    metric_keys = ("bytes", "raw_codepoints", "whitespace_tokens", "hebrew_word_tokens", "hebrew_letters", "model_input_characters", "model_windows", "scored_hebrew_letters", "scorable_gold_channels", "unscorable_gold_channels", "channel_disagreements", "strong_channel_disagreements", "threshold_word_candidates")
    prior_seconds = prior_provenance["seconds"] if prior_provenance else 0
    if args.resume_from:
        for record in prior_coverage:
            bucket = roles.setdefault(record["role"], Counter())
            for group in (totals, bucket):
                group["documents"] += 1
                for key in metric_keys:
                    group[key] += record[key]
        for name in ("coverage.jsonl", "outliers.jsonl"):
            shutil.copyfile(args.resume_from / name, out / name)
        with (out / "outliers.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                candidate = json.loads(line)
                serial += 1
                item = (candidate["rank_score"], serial, candidate)
                if len(top) < 2000:
                    heapq.heappush(top, item)
                elif item[:2] > top[0][:2]:
                    heapq.heapreplace(top, item)
    started = time.monotonic()
    with (out / "coverage.jsonl").open("a", encoding="utf-8", newline="\n") as coverage_stream, (out / "outliers.jsonl").open("a", encoding="utf-8", newline="\n") as candidate_stream:
        for number, path in enumerate(paths[len(prior_coverage):], len(prior_coverage) + 1):
            coverage, candidates = process(path, root, model, inventory, args)
            coverage_stream.write(json.dumps(coverage, ensure_ascii=False) + "\n")
            bucket = roles.setdefault(coverage["role"], Counter())
            for group in (totals, bucket):
                group["documents"] += 1
                for key in metric_keys:
                    group[key] += coverage[key]
            for candidate in candidates:
                candidate_stream.write(json.dumps(candidate, ensure_ascii=False) + "\n")
                serial += 1
                item = (candidate["rank_score"], serial, candidate)
                if len(top) < 2000:
                    heapq.heappush(top, item)
                elif item[:2] > top[0][:2]:
                    heapq.heapreplace(top, item)
            if number % 25 == 0 or number == len(paths):
                coverage_stream.flush()
                candidate_stream.flush()
                elapsed = time.monotonic() - started + prior_seconds
                progress = {"documents": number, "of": len(paths), "hebrew_letters": totals["hebrew_letters"], "candidates": totals["threshold_word_candidates"], "seconds": elapsed, "model_characters_per_second": totals["model_input_characters"] / max(elapsed, 1e-9)}
                write_json(out / "progress.json", progress)
                print(json.dumps(progress), flush=True)
    elapsed = time.monotonic() - started + prior_seconds
    provenance["status"] = "completed"
    provenance["seconds"] = elapsed
    provenance["totals"] = dict(totals)
    provenance["counts_by_role"] = {k: dict(v) for k, v in roles.items()}
    provenance["coverage_sha256"] = digest((out / "coverage.jsonl").read_bytes())
    provenance["outliers_sha256"] = digest((out / "outliers.jsonl").read_bytes())
    write_json(out / "provenance.json", provenance)
    with (out / "top-ranked.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for _, _, candidate in sorted(top, reverse=True):
            stream.write(json.dumps(candidate, ensure_ascii=False) + "\n")
    print(json.dumps({"status": "completed", "seconds": elapsed, "totals": dict(totals)}), flush=True)


if __name__ == "__main__":
    main()

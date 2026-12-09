"""Reproducible supervised experiments selected solely on clean validation WOR.

Run from the repository root. No tests/new files are read by this module.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from nakdimon import hebrew
from nakdimon.runtime import Diacritizer, ModelCard

from nakdimon_train.data import corpus
from nakdimon_train.data.cache import load_cached_corpus
from nakdimon_train.metrics import MajorityVocabulary, Stats
from nakdimon_train.model import ModelConfig, NakdimonV2, masked_cross_entropy, n_parameters

ROOT = Path.cwd()
OUT = ROOT / "models/research"
LOG = logging.getLogger(__name__)


class TorchSession:
    def __init__(self, model):
        self.model = model

    def get_inputs(self):
        return [SimpleNamespace(name="input")]

    def run(self, names, feeds):
        with torch.inference_mode():
            ids = torch.from_numpy(feeds["input"]).to("cuda")
            return [x.cpu().numpy() for x in self.model(ids)]


class Validation:
    def __init__(self):
        audit = json.loads((OUT / "split-audit.json").read_text(encoding="utf-8"))
        self.base = OUT / "validation"
        self.base.mkdir(parents=True, exist_ok=True)
        self.paths = []
        for relative in audit["clean_validation_paths"]:
            src = ROOT / relative
            rel = src.relative_to(ROOT / corpus.VALIDATION_PATH)
            dest = self.base / "expected" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            self.paths.append(rel)
        vocabulary = MajorityVocabulary.from_paths([ROOT / "hebrew_diacritized/modern"])
        actual = {p.relative_to(self.base / "expected") for p in (self.base / "expected").rglob("*") if p.is_file()}
        if actual != set(self.paths):
            raise ValueError("validation tree does not match clean split manifest")
        self.stats = Stats(basepath=self.base / "expected", vocabulary=vocabulary)

    def score(self, model, name, window=80, overlap=10):
        model.eval()
        d = Diacritizer.from_session(
            TorchSession(model), ModelCard(inventory="v2", window=window, overlap=overlap, pad_to_window=False)
        )
        for rel in self.paths:
            text = (self.base / "expected" / rel).read_text(encoding="utf-8")
            result = d.diacritize(hebrew.remove_niqqud(text))
            original = hebrew.clean_text(hebrew.remove_niqqud(text))
            if hebrew.remove_niqqud(result).split() != original.split():
                raise ValueError(f"input/output alignment changed for {rel}")
            dest = self.base / name / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(result, encoding="utf-8")
        result = self.stats.macro_average(name)
        model.train()
        LOG.info("validation %s %s", name, json.dumps(result))
        return result


def encoded(group, window=80, *, with_metadata=False):
    data, metadata = load_cached_corpus(group, window, root=ROOT, cache_dir=OUT)
    return (data, metadata) if with_metadata else data


def save(path, model, record, window):
    inference_window = record.get("validation_window", window)
    inference_overlap = record.get("validation_overlap", min(32, inference_window // 8))
    torch.save(
        {
            "model": model.state_dict(),
            "config": asdict(model.cfg),
            "train_config": {"window": window},
            "inference": {"window": inference_window, "overlap": inference_overlap},
            "experiment": record,
        },
        path,
    )


def fit(
    name,
    model,
    phases,
    validation,
    window=80,
    batch_size=128,
    seed=2,
    reference_optimizer=False,
    first_triangle=True,
    validation_window=None,
    validation_overlap=None,
    parent_checkpoint=None,
    use_ema=True,
):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = model.cuda().train()
    ema = copy.deepcopy(model).eval() if use_ema else None
    updates = 0
    loaded = {group: encoded(group, window, with_metadata=True) for group in dict.fromkeys(g for g, _ in phases)}
    groups = {group: data for group, (data, _) in loaded.items()}
    cache_provenance = {
        group: {key: metadata[key] for key in ("fingerprint", "cache_sha256")}
        for group, (_, metadata) in loaded.items()
    }
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    optimizer = (
        torch.optim.Adam(model.parameters(), lr=phases[0][1], eps=1e-7)
        if reference_optimizer
        else torch.optim.AdamW(
            [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0}], lr=phases[0][1]
        )
    )
    records = []
    best = -1
    start = time.monotonic()
    LOG.info("experiment %s parameters=%d phases=%s", name, n_parameters(model), phases)
    for epoch, (group, peak_lr) in enumerate(phases, 1):
        data = groups[group]
        order = rng.permutation(len(data["letters"]))
        steps = math.ceil(len(order) / batch_size)
        total_loss = 0
        for step, offset in enumerate(range(0, len(order), batch_size)):
            # Reset the rate at each corpus/epoch boundary; a short warmup
            # followed by cosine decay to 10% of that epoch's peak rate.
            warmup = min(20, max(1, steps // 10))
            factor = (
                (step + 1) / warmup
                if step < warmup
                else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
            )
            rate = peak_lr * factor
            if reference_optimizer:
                if epoch == 1 and first_triangle:
                    mid = len(order) / batch_size / 2
                    previous = step - 1
                    rate = (
                        1e-3
                        if step == 0
                        else 8e-3 - (mid - previous) / mid * (8e-3 - 3e-3)
                        if previous < mid
                        else 8e-3 - (previous - mid) / mid * (8e-3 - 1e-4)
                    )
                else:
                    rate = peak_lr
            for param_group in optimizer.param_groups:
                param_group["lr"] = rate
            ids = order[offset : offset + batch_size]
            batch = {k: torch.from_numpy(v[ids]).long().cuda() for k, v in data.items()}
            optimizer.zero_grad(set_to_none=True)
            outputs = model(batch["letters"])
            loss = sum(
                masked_cross_entropy(out, batch[key])
                for out, key in zip(outputs, ("niqqud", "dagesh", "sin"), strict=True)
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(name)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            decay = min(0.995, (1 + updates) / (10 + updates))
            if ema is not None:
                with torch.no_grad():
                    for average, current in zip(ema.parameters(), model.parameters(), strict=True):
                        average.lerp_(current, 1 - decay)
            total_loss += loss.item()
            if step % 100 == 0:
                LOG.info("%s epoch=%d group=%s step=%d/%d loss=%.4f", name, epoch, group, step + 1, steps, loss.item())
        variants = [("raw", model)] + ([("ema", ema)] if ema is not None else [])
        for variant, candidate in variants:
            score_window = validation_window or window
            score_overlap = validation_overlap if validation_overlap is not None else min(32, score_window // 8)
            metrics = validation.score(candidate, f"{name}-{variant}-e{epoch}", score_window, score_overlap)
            record = {
                "name": name,
                "variant": variant,
                "epoch": epoch,
                "group": group,
                "peak_lr": peak_lr,
                "reference_optimizer": reference_optimizer,
                "first_triangle": first_triangle,
                "use_ema": use_ema,
                "batch_size": batch_size,
                "parent_checkpoint": parent_checkpoint,
                "corpus_caches": cache_provenance,
                "seed": seed,
                "loss": total_loss / steps,
                "seconds": time.monotonic() - start,
                "parameters": n_parameters(model),
                "window": window,
                "validation_window": score_window,
                "validation_overlap": score_overlap,
                "validation": metrics,
            }
            records.append(record)
            save(OUT / f"{name}-{variant}-last.pt", candidate, record, window)
            if metrics["wor"] > best:
                best = metrics["wor"]
                save(OUT / f"{name}-best.pt", candidate, record, window)
        (OUT / f"{name}.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def main():
    global OUT

    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", choices=["finetune", "lstm", "transformer", "continuation"], default="finetune")
    parser.add_argument("--out", type=Path, default=OUT, help="research directory containing split-audit.json")
    args = parser.parse_args()
    OUT = args.out.resolve()
    names = {
        "finetune": ["ft-0.0001", "ft-0.0003", "ft-0.001"],
        "lstm": ["lstm-reset"],
        "transformer": ["transformer-reset"],
        "continuation": ["lstm-long"],
    }[args.plan]
    existing = [
        path
        for name in names
        for path in [OUT / f"{name}.json", *OUT.glob(f"{name}-*.pt")]
        if path.exists()
    ]
    if args.plan == "finetune" and (OUT / "baseline-clean.json").exists():
        existing.append(OUT / "baseline-clean.json")
    if existing:
        parser.error(f"plan outputs already exist; use a new --out directory: {existing[0]}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    validation = Validation()
    if args.plan == "continuation":
        from nakdimon_train.recurrent import NakdimonRecurrent, RecurrentConfig

        parent = OUT / "lstm-reset-best.pt"
        state = torch.load(parent, map_location="cpu", weights_only=True)
        model = NakdimonRecurrent(RecurrentConfig(**state["config"]))
        model.load_state_dict(state["model"])
        fit(
            "lstm-long",
            model,
            [("modern", 3e-4), ("modern", 1e-4), ("modern", 3e-5)],
            validation,
            window=256,
            batch_size=32,
            reference_optimizer=True,
            first_triangle=False,
            validation_window=128,
            validation_overlap=64,
            parent_checkpoint=str(parent),
        )
    elif args.plan == "finetune":
        state = torch.load(ROOT / "models/runs/20261209-v1-budget/model.pt", map_location="cpu", weights_only=True)
        base = NakdimonV2(ModelConfig(**state["config"]))
        base.load_state_dict(state["model"])
        base.cuda()
        baseline = validation.score(base, "baseline")
        (OUT / "baseline-clean.json").write_text(json.dumps(baseline, indent=2))
        del base
        torch.cuda.empty_cache()
        for lr in (1e-4, 3e-4, 1e-3):
            model = NakdimonV2(ModelConfig(**state["config"]))
            model.load_state_dict(state["model"])
            fit(f"ft-{lr:g}", model, [("modern", lr)] * 3, validation, use_ema=False)
            del model
            torch.cuda.empty_cache()
    else:
        torch.manual_seed(2)
        if args.plan == "lstm":
            from nakdimon_train.recurrent import NakdimonRecurrent, RecurrentConfig

            model = NakdimonRecurrent(RecurrentConfig())
        else:
            model = NakdimonV2()
        phases = (
            [
                ("premodern", 8e-3),
                ("automatic", 3e-3),
                ("automatic", 1e-3),
                ("modern", 1e-3),
                ("modern", 1e-3),
                ("modern", 3e-4),
            ]
            if args.plan == "lstm"
            else [
                ("premodern", 1e-3),
                ("automatic", 1e-3),
                ("automatic", 5e-4),
                ("modern", 1e-3),
                ("modern", 5e-4),
                ("modern", 2e-4),
            ]
        )
        fit(args.plan + "-reset", model, phases, validation, reference_optimizer=args.plan == "lstm")
    LOG.info("EXPERIMENT PLAN COMPLETE %s", args.plan)


if __name__ == "__main__":
    main()

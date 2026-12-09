"""Training loop for Nakdimon v2. The default baseline matches v1's data budget:
one premodern, two automatic and three modern epochs with 80-character windows.
An explicitly budgeted mixture recipe is also available.

    python -m nakdimon_train.train --out models/checkpoints/v2.pt
    python -m nakdimon_train.train --smoke --out /tmp/smoke.pt
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch

from nakdimon_train.data import corpus
from nakdimon_train.model import ModelConfig, NakdimonV2, masked_cross_entropy, n_parameters

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainConfig:
    recipe: str = "v1"
    steps: int | None = None  # derived from corpus sizes for v1; explicit for mixture
    phase_epochs: dict[str, int] = field(
        default_factory=lambda: {"premodern": 1, "automatic": 2, "modern": 3}
    )
    batch_size: int = 128
    micro_batch_size: int | None = None  # accumulate an effective batch in smaller chunks
    eval_batch_size: int = 8
    lr: float = 3e-4
    warmup_steps: int = 100
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    mixture_temperature: float = 0.5   # group prob ∝ size**T
    modern_final_frac: float = 0.15    # last fraction of steps: gold modern only
    window: int = 80
    seed: int = 2
    log_every: int = 100
    checkpoint_every: int = 1000       # periodic overwrite-save (0 = only at end)
    eval_every: int = 2000             # periodic validation accuracy (0 = only at end)
    corpus_groups: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(corpus.CORPUS_GROUPS)
    )
    validation_path: str = corpus.VALIDATION_PATH
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


SMOKE = TrainConfig(
    recipe="mixture",
    steps=300,
    batch_size=32,
    warmup_steps=30,
    window=128,
    log_every=50,
    corpus_groups={"modern": ("hebrew_diacritized/validation",)},
    validation_path="hebrew_diacritized/validation/modern",
)

SMOKE_MODEL = ModelConfig(d_model=64, n_layers=2, n_heads=2, conv_blocks=1, max_context=128)


def _lr_lambda(cfg: TrainConfig):
    def f(step: int) -> float:
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return f


class Mixture:
    """Temperature-weighted sampling across corpus groups; switches to the
    'modern' group only for the final fraction of training."""

    def __init__(self, cfg: TrainConfig, inventory) -> None:
        self.rng = np.random.default_rng(cfg.seed)
        self.groups = {
            name: corpus.encode_corpus(paths, cfg.window, inventory)
            for name, paths in cfg.corpus_groups.items()
        }
        sizes = np.array([len(g["letters"]) for g in self.groups.values()], dtype=np.float64)
        weights = sizes**cfg.mixture_temperature
        self.probs = weights / weights.sum()
        self.names = list(self.groups)
        self.final_only = "modern" if "modern" in self.groups else self.names[-1]
        for name, g in self.groups.items():
            logger.info(f"group {name}: {len(g['letters'])} windows")

    def batch(self, batch_size: int, *, final_stage: bool) -> dict[str, np.ndarray]:
        name = self.final_only if final_stage else self.rng.choice(self.names, p=self.probs)
        g = self.groups[name]
        idx = self.rng.integers(0, len(g["letters"]), size=batch_size)
        return {key: value[idx] for key, value in g.items()}


class PhasedCorpus(Mixture):
    """Visit every training window once per epoch, without replacement.

    Per-epoch permutations depend only on the seed and epoch index, allowing
    an exact restart from a saved optimizer step without storing a large order.
    """

    def __init__(self, cfg: TrainConfig, inventory) -> None:
        super().__init__(cfg, inventory)
        self.seed = cfg.seed
        self.batch_size = cfg.batch_size
        self.epochs = []
        self.total_steps = 0
        self.total_positions = 0
        for name, epochs in cfg.phase_epochs.items():
            if name not in self.groups or epochs < 1:
                raise ValueError(f"invalid training phase: {name} ({epochs} epochs)")
            size = len(self.groups[name]["letters"])
            self.total_positions += epochs * int(np.count_nonzero(self.groups[name]["letters"]))
            for epoch in range(epochs):
                end = self.total_steps + math.ceil(size / cfg.batch_size)
                self.epochs.append((name, epoch + 1, self.total_steps, end))
                self.total_steps = end
        if not self.epochs:
            raise ValueError("at least one training phase is required")
        self.current_epoch = None
        self.order = None
        logger.info(f"budget: {self.total_steps} updates, {self.total_positions:,} non-padding character exposures")

    def batch_for_step(self, step: int) -> dict[str, np.ndarray]:
        for index, (name, epoch, start, end) in enumerate(self.epochs):
            if start <= step < end:
                group = self.groups[name]
                if self.current_epoch != index:
                    rng = np.random.default_rng(np.random.SeedSequence([self.seed, index]))
                    self.order = rng.permutation(len(group["letters"]))
                    self.current_epoch = index
                    logger.info(f"phase {name}, epoch {epoch}, updates {start + 1}-{end}")
                offset = (step - start) * self.batch_size
                indices = self.order[offset:offset + self.batch_size]
                return {key: value[indices] for key, value in group.items()}
        raise IndexError(f"step {step} outside training budget")


@torch.no_grad()
def masked_accuracy(model: NakdimonV2, data: dict[str, np.ndarray], device: str, batch_size: int = 64) -> dict[str, float]:
    model.eval()
    correct = {"N": 0, "D": 0, "S": 0}
    total = {"N": 0, "D": 0, "S": 0}
    for i in range(0, len(data["letters"]), batch_size):
        ids = torch.from_numpy(data["letters"][i : i + batch_size]).long().to(device)
        outs = dict(zip("NDS", model(ids), strict=True))
        targets = {"N": data["niqqud"], "D": data["dagesh"], "S": data["sin"]}
        for key, out in outs.items():
            y = torch.from_numpy(targets[key][i : i + batch_size]).long().to(device)
            mask = y != 0
            correct[key] += int((out.argmax(-1)[mask] == y[mask]).sum())
            total[key] += int(mask.sum())
    model.train()
    return {key: correct[key] / max(1, total[key]) for key in correct}


def train(
    cfg: TrainConfig,
    model_cfg: ModelConfig | None = None,
    init_backbone: str | None = None,
    out_path: str | None = None,
    resume: str | None = None,
) -> NakdimonV2:
    if min(cfg.batch_size, cfg.window, cfg.eval_batch_size, cfg.log_every) <= 0:
        raise ValueError("steps, batch sizes, window and log_every must be positive")
    if cfg.recipe not in {"v1", "mixture"}:
        raise ValueError("recipe must be v1 or mixture")
    if cfg.recipe == "mixture" and (cfg.steps is None or cfg.steps <= 0):
        raise ValueError("the mixture recipe requires an explicit positive step budget")
    if cfg.micro_batch_size is not None and cfg.micro_batch_size <= 0:
        raise ValueError("micro_batch_size must be positive")
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; install the cuda extra and check the NVIDIA driver")
    if resume and init_backbone:
        raise ValueError("resume and init_backbone are mutually exclusive")
    resumed = torch.load(resume, map_location="cpu", weights_only=True) if resume else None
    torch.manual_seed(cfg.seed)
    inventory = corpus.load_inventory("v2")
    if cfg.recipe == "v1":
        mixture = PhasedCorpus(cfg, inventory)
        if cfg.steps is not None and cfg.steps != mixture.total_steps:
            raise ValueError("v1 steps are derived from corpus sizes; use recipe='mixture' for a fixed step budget")
        cfg = replace(cfg, steps=mixture.total_steps)
    else:
        mixture = Mixture(cfg, inventory)
    if resumed:
        previous = TrainConfig(**{"recipe": "mixture", **resumed["train_config"]})
        adjustable = {"device", "log_every", "checkpoint_every", "eval_every", "eval_batch_size", "micro_batch_size"}
        for key, value in asdict(cfg).items():
            if key not in adjustable and value != asdict(previous)[key]:
                raise ValueError(f"cannot change {key} when resuming a training schedule")
        model_cfg = ModelConfig(**resumed["config"])
    validation = corpus.encode_corpus((cfg.validation_path,), cfg.window, inventory)
    # Periodic eval runs on a fixed subset (cheap); the final eval uses the full set.
    validation_small = {key: value[:512] for key, value in validation.items()}

    model = NakdimonV2(model_cfg)
    if init_backbone:
        state = torch.load(init_backbone, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state["backbone"], strict=False)
        logger.info(f"initialized backbone from {init_backbone} (missing {len(missing)}, unexpected {len(unexpected)})")
    model = model.to(cfg.device)
    logger.info(f"model: {n_parameters(model):,} parameters on {cfg.device}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda(cfg))

    start_step = 0
    if resumed:
        model.load_state_dict(resumed["model"])
        optimizer.load_state_dict(resumed["optimizer"])
        scheduler.load_state_dict(resumed["scheduler"])
        mixture.rng.bit_generator.state = resumed["mixture_rng"]
        torch.set_rng_state(resumed["torch_rng"])
        if cfg.device.startswith("cuda") and resumed.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(resumed["cuda_rng"])
        start_step = resumed["step"]
        logger.info(f"resuming at step {start_step}/{cfg.steps}")

    def checkpoint(step: int) -> None:
        if out_path:
            save_checkpoint(model, cfg, out_path, optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(), step=step,
                            mixture_rng=mixture.rng.bit_generator.state,
                            torch_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state_all() if cfg.device.startswith("cuda") else None)

    model.train()
    final_start = int(cfg.steps * (1 - cfg.modern_final_frac))
    t0 = time.time()
    for step in range(start_step, cfg.steps):
        batch = (mixture.batch_for_step(step) if cfg.recipe == "v1"
                 else mixture.batch(cfg.batch_size, final_stage=step >= final_start))
        optimizer.zero_grad(set_to_none=True)
        micro = cfg.micro_batch_size or cfg.batch_size
        keys = ("niqqud", "dagesh", "sin")
        counts = {key: max(1, np.count_nonzero(batch[key])) for key in keys}
        loss_value = 0.0
        for offset in range(0, len(batch["letters"]), micro):
            part = {key: torch.from_numpy(value[offset:offset + micro]).long().to(cfg.device)
                    for key, value in batch.items()}
            outputs = model(part["letters"])
            # Weight each head by its supervised tokens across the entire batch,
            # so padding and rare shin labels do not change the effective loss.
            loss = sum(masked_cross_entropy(logits, part[key]) * (part[key] != 0).sum() / counts[key]
                       for logits, key in zip(outputs, keys, strict=True))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            loss.backward()
            loss_value += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()

        if step % cfg.log_every == 0 or step == cfg.steps - 1:
            logger.info(
                f"step {step + 1}/{cfg.steps} loss {loss_value:.4f} "
                f"lr {scheduler.get_last_lr()[0]:.2e} ({time.time() - t0:.0f}s)"
            )
        if cfg.checkpoint_every and (step + 1) % cfg.checkpoint_every == 0:
            checkpoint(step + 1)
        if cfg.eval_every and step and step % cfg.eval_every == 0:
            acc = masked_accuracy(model, validation_small, cfg.device, cfg.eval_batch_size)
            logger.info(f"step {step} validation(sub): N {acc['N']:.4f} D {acc['D']:.4f} S {acc['S']:.4f}")

    checkpoint(cfg.steps)
    acc = masked_accuracy(model, validation, cfg.device, cfg.eval_batch_size)
    logger.info(f"validation masked accuracy: N {acc['N']:.4f} D {acc['D']:.4f} S {acc['S']:.4f}")
    return model


def save_checkpoint(model: NakdimonV2, cfg: TrainConfig, path: str, **training_state) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(
        {"model": model.state_dict(), "config": asdict(model.cfg), "train_config": asdict(cfg), **training_state},
        temporary,
    )
    temporary.replace(destination)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="checkpoint output path (.pt)")
    parser.add_argument("--smoke", action="store_true", help="tiny model + tiny corpus, minutes on CPU")
    parser.add_argument("--recipe", choices=["v1", "mixture"], default=None,
                        help="v1: exact 1/2/3 corpus epochs (default); mixture: requires --steps")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--resume", help="resume model, optimizer, schedule and RNG state from a checkpoint")
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--init", default=None, help="optional pretrained backbone checkpoint (pretrain.py)")
    args = parser.parse_args()

    cfg = SMOKE if args.smoke else TrainConfig()
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)["train_config"]
        cfg = TrainConfig(**{"recipe": "mixture", **saved})
    for name in ("steps", "window", "batch_size", "warmup_steps", "checkpoint_every", "eval_every",
                 "micro_batch_size", "eval_batch_size", "log_every", "device", "recipe"):
        value = getattr(args, name)
        if value is not None:
            cfg = replace(cfg, **{name: value})
    model_cfg = SMOKE_MODEL if args.smoke else None

    train(cfg, model_cfg, init_backbone=args.init, out_path=args.out, resume=args.resume)
    logger.info(f"wrote {args.out}")


if __name__ == "__main__":
    main()

"""Choose inference window/overlap on clean validation with checkpoint fixed."""

import argparse
import json
from pathlib import Path

import torch

from nakdimon_train.experiments import OUT, Validation
from nakdimon_train.model import ModelConfig, NakdimonV2
from nakdimon_train.recurrent import NakdimonRecurrent, RecurrentConfig


def load_model(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    recurrent = state["config"].get("architecture") == "bilstm"
    model = (
        NakdimonRecurrent(RecurrentConfig(**state["config"]))
        if recurrent
        else NakdimonV2(ModelConfig(**state["config"]))
    )
    model.load_state_dict(state["model"])
    return model.cuda().eval(), state, recurrent


def main():
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    a = p.parse_args()
    torch.set_num_threads(4)
    model, state, recurrent = load_model(a.checkpoint)
    validation = Validation()
    records = []
    previous = state["experiment"]
    previous_window = previous.get("validation_window", previous["window"])
    previous_overlap = previous.get("validation_overlap", min(32, previous_window // 8))
    records.append(
        {
            "checkpoint": a.checkpoint,
            "window": previous_window,
            "overlap": previous_overlap,
            "validation": previous["validation"],
        }
    )
    configs = [(80, 40), (128, 64), (256, 128), (1024, 128)] if recurrent else [(80, 40), (128, 64)]
    for window, overlap in configs:
        name = f"{Path(a.checkpoint).stem}-w{window}-o{overlap}"
        score = validation.score(model, name, window, overlap)
        records.append({"checkpoint": a.checkpoint, "window": window, "overlap": overlap, "validation": score})
        (OUT / f"{Path(a.checkpoint).stem}-contexts.json").write_text(json.dumps(records, indent=2))
    print(json.dumps(max(records, key=lambda r: r["validation"]["wor"]), indent=2))


if __name__ == "__main__":
    main()

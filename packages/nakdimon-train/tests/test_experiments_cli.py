"""Separate experiment runs preserve earlier records and continuation parents."""

import sys
from dataclasses import asdict

import pytest
import torch

from nakdimon_train import experiments, recurrent


@pytest.mark.parametrize("artifact", ["lstm-reset.json", "lstm-reset-best.pt", "lstm-reset-raw-last.pt"])
def test_existing_plan_outputs_are_rejected_before_validation(tmp_path, monkeypatch, artifact):
    previous = tmp_path / artifact
    previous.write_bytes(b"previous experiment")
    monkeypatch.setattr(experiments, "OUT", tmp_path / "default")
    monkeypatch.setattr(sys, "argv", ["experiments", "--plan", "lstm", "--out", str(tmp_path)])
    monkeypatch.setattr(experiments, "Validation", lambda: pytest.fail("must reject before writing validation gold"))
    with pytest.raises(SystemExit) as error:
        experiments.main()
    assert error.value.code == 2
    assert previous.read_bytes() == b"previous experiment"


def test_continuation_uses_selected_output_parent_and_keeps_recipe(tmp_path, monkeypatch):
    model = recurrent.NakdimonRecurrent(recurrent.RecurrentConfig(d_model=8))
    parent = tmp_path / "lstm-reset-best.pt"
    torch.save({"config": asdict(model.cfg), "model": model.state_dict()}, parent)
    (tmp_path / "lstm-reset.json").write_text("[]")
    monkeypatch.setattr(experiments, "OUT", tmp_path / "default")
    monkeypatch.setattr(sys, "argv", ["experiments", "--plan", "continuation", "--out", str(tmp_path)])
    validations = []

    def validation():
        validations.append(experiments.OUT)
        return object()

    calls = []
    monkeypatch.setattr(experiments, "Validation", validation)
    monkeypatch.setattr(experiments, "fit", lambda *args, **kwargs: calls.append((args, kwargs)))
    experiments.main()
    assert validations == [tmp_path.resolve()]
    args, kwargs = calls[0]
    assert args[0] == "lstm-long"
    assert args[2] == [("modern", 3e-4), ("modern", 1e-4), ("modern", 3e-5)]
    assert kwargs == {
        "window": 256,
        "batch_size": 32,
        "reference_optimizer": True,
        "first_triangle": False,
        "validation_window": 128,
        "validation_overlap": 64,
        "parent_checkpoint": str(parent.resolve()),
    }
    for name, expected in model.state_dict().items():
        torch.testing.assert_close(args[1].state_dict()[name], expected)

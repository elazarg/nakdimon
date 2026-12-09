"""Training correctness: restart continuity, missing labels, and export parity."""
from dataclasses import replace

import numpy as np
import onnxruntime as ort
import pytest
import torch

from nakdimon_train import train as training
from nakdimon_train.export import main as export_checkpoint
from nakdimon_train.model import ModelConfig, masked_cross_entropy


@pytest.fixture
def tiny_corpus(tmp_path):
    path = tmp_path / "corpus.txt"
    path.write_text("שָׁלוֹם עוֹלָם. אֲנִי כּוֹתֵב עִבְרִית. " * 3, encoding="utf-8")
    return training.TrainConfig(
        steps=4, batch_size=4, micro_batch_size=2, eval_batch_size=2,
        window=16, warmup_steps=1, checkpoint_every=2, eval_every=0,
        device="cpu", corpus_groups={"modern": (str(path),)}, validation_path=str(path),
    )


TINY = ModelConfig(d_model=16, n_layers=1, n_heads=2, conv_blocks=1, max_context=16)


def test_empty_head_loss_is_finite():
    logits = torch.randn(2, 4, 3, requires_grad=True)
    loss = masked_cross_entropy(logits, torch.zeros(2, 4, dtype=torch.long))
    assert loss.item() == 0
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_resume_matches_uninterrupted(tiny_corpus, tmp_path, monkeypatch):
    torch.set_num_threads(1)
    full = training.train(tiny_corpus, TINY)
    path = tmp_path / "nested" / "resume.pt"
    save = training.save_checkpoint

    def interrupt_after_save(*args, **kwargs):
        save(*args, **kwargs)
        if kwargs.get("step") == 2:
            raise InterruptedError("simulated interruption")

    monkeypatch.setattr(training, "save_checkpoint", interrupt_after_save)
    with pytest.raises(InterruptedError):
        training.train(tiny_corpus, TINY, out_path=str(path))
    monkeypatch.setattr(training, "save_checkpoint", save)
    resumed = training.train(tiny_corpus, resume=str(path), out_path=str(path))
    for key, expected in full.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[key], expected, rtol=0, atol=0)
    assert torch.load(path, weights_only=True)["step"] == tiny_corpus.steps
    with pytest.raises(ValueError, match="cannot change steps"):
        training.train(replace(tiny_corpus, steps=8), resume=str(path))


def test_micro_batches_preserve_loss_weighting(tiny_corpus):
    # Dropout consumes random numbers in different shapes across chunks.
    cfg = replace(TINY, dropout=0.0)
    accumulated = training.train(tiny_corpus, cfg)
    full = training.train(replace(tiny_corpus, micro_batch_size=None), cfg)
    for key, expected in full.state_dict().items():
        torch.testing.assert_close(accumulated.state_dict()[key], expected, rtol=2e-4, atol=2e-6)


def test_train_export_dynamic_parity(tiny_corpus, tmp_path):
    checkpoint = tmp_path / "model.pt"
    model = training.train(tiny_corpus, TINY, out_path=str(checkpoint)).eval()
    out = tmp_path / "model.onnx"
    export_checkpoint(str(checkpoint), str(out))
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    for batch, length in [(1, 16), (2, 23)]:
        ids = torch.randint(1, TINY.n_letters, (batch, length), dtype=torch.int32)
        ids[:, -3:] = 0
        with torch.no_grad():
            expected = model(ids)
        actual = session.run(None, {"input": ids.numpy()})
        for want, got in zip(expected, actual, strict=True):
            np.testing.assert_allclose(got, want.numpy(), rtol=2e-4, atol=2e-5)
    import json
    card = json.loads(out.with_suffix(".onnx.json").read_text())
    assert card["window"] == tiny_corpus.window
    assert card["overlap"] < card["window"]
    assert not out.with_suffix(".onnx.data").exists()

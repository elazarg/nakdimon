"""Architectural control: padding correctness and deployable recurrent export."""

import numpy as np
import onnxruntime as ort
import torch

from nakdimon_train.recurrent import NakdimonRecurrent, RecurrentConfig, export_recurrent_onnx


def tiny_model():
    torch.manual_seed(2)
    return NakdimonRecurrent(RecurrentConfig(d_model=16, dropout=0.1)).eval()


def test_padding_does_not_change_valid_predictions():
    model = tiny_model()
    ids = torch.tensor([[3, 4, 5, 6, 7]], dtype=torch.int32)
    padded = torch.cat((ids, torch.zeros(1, 12, dtype=torch.int32)), dim=1)
    with torch.no_grad():
        expected = model(ids)
        actual = model(padded)
    for a, b in zip(expected, actual, strict=True):
        torch.testing.assert_close(a, b[:, :5], atol=1e-6, rtol=1e-6)


def test_unsorted_batch_and_empty_row_are_finite():
    model = tiny_model()
    ids = torch.tensor([[3, 4, 0, 0], [0, 0, 0, 0], [3, 4, 5, 6]], dtype=torch.int32)
    with torch.no_grad():
        batch = model(ids)
        single = model(ids[:1, :2])
    for b, s in zip(batch, single, strict=True):
        assert torch.isfinite(b).all()
        torch.testing.assert_close(b[:1, :2], s, atol=1e-6, rtol=1e-6)


def test_training_backward():
    model = tiny_model().train()
    ids = torch.tensor([[3, 4, 0, 0], [4, 5, 6, 7]], dtype=torch.int32)
    loss = sum(out.square().mean() for out in model(ids))
    loss.backward()
    assert model.layers[0].weight_hh_l0.grad is not None
    assert torch.isfinite(model.layers[0].weight_hh_l0.grad).all()


def test_dynamic_onnx_parity(tmp_path):
    model = tiny_model()
    path = tmp_path / "recurrent.onnx"
    export_recurrent_onnx(model, path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    for batch, length in [(1, 7), (3, 23)]:
        ids = torch.randint(1, 43, (batch, length), dtype=torch.int32)
        ids[0, -3:] = 0
        with torch.no_grad():
            expected = model(ids)
        actual = session.run(None, {"input": ids.numpy()})
        for a, b in zip(expected, actual, strict=True):
            np.testing.assert_allclose(a.numpy(), b, atol=2e-6, rtol=2e-5)

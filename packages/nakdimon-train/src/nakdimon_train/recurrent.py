"""A size-matched recurrent control for the Transformer research experiments.

Two bidirectional LSTMs with summed directions reproduce v1's architectural
inductive bias. Packing excludes right padding from both recurrent directions.
The architecture, input dropout and unit forget bias are generic sequence-model
choices; this module contains no linguistic rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


@dataclass(frozen=True)
class RecurrentConfig:
    n_letters: int = 43
    n_niqqud: int = 15
    n_dagesh: int = 3
    n_sin: int = 4
    d_model: int = 400
    n_layers: int = 2
    dropout: float = 0.1
    max_context: int = 80
    architecture: str = "bilstm"


class LockedDropout(nn.Module):
    """Drop input features with one mask per sequence, shared across time."""

    def __init__(self, probability: float) -> None:
        super().__init__()
        self.probability = probability

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.probability == 0:
            return x
        keep = 1.0 - self.probability
        mask = x.new_empty((x.shape[0], 1, x.shape[2])).bernoulli_(keep) / keep
        return x * mask


class NakdimonRecurrent(nn.Module):
    def __init__(self, cfg: RecurrentConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or RecurrentConfig()
        if cfg.n_layers < 1 or cfg.d_model < 1 or not 0 <= cfg.dropout < 1:
            raise ValueError("positive dimensions and dropout in [0, 1) are required")
        self.embed = nn.Embedding(cfg.n_letters, cfg.d_model, padding_idx=0)
        self.input_dropout = LockedDropout(cfg.dropout)
        self.layers = nn.ModuleList(
            nn.LSTM(cfg.d_model, cfg.d_model, batch_first=True, bidirectional=True) for _ in range(cfg.n_layers)
        )
        self.dense = nn.Linear(cfg.d_model, cfg.d_model)
        self.head_n = nn.Linear(cfg.d_model, cfg.n_niqqud)
        self.head_d = nn.Linear(cfg.d_model, cfg.n_dagesh)
        self.head_s = nn.Linear(cfg.d_model, cfg.n_sin)
        # Keras-style generic initialization, matching the original baseline:
        # Glorot input kernels, orthogonal recurrent kernels, unit forget bias.
        with torch.no_grad():
            nn.init.uniform_(self.embed.weight, -0.05, 0.05)
            self.embed.weight[0].zero_()
            for linear in (self.dense, self.head_n, self.head_d, self.head_s):
                nn.init.xavier_uniform_(linear.weight)
                nn.init.zeros_(linear.bias)
            for layer in self.layers:
                for name, parameter in layer.named_parameters():
                    if "weight_ih" in name:
                        nn.init.xavier_uniform_(parameter)
                    elif "weight_hh" in name:
                        nn.init.orthogonal_(parameter)
                    if "bias" in name:
                        parameter.zero_()
                        if "bias_ih" in name:
                            parameter[cfg.d_model : 2 * cfg.d_model].fill_(1)

    def features(self, ids: Tensor) -> Tensor:
        ids = ids.long()
        lengths = (ids != 0).sum(dim=1).clamp_min(1).cpu()
        x = self.embed(ids)
        for layer in self.layers:
            packed = pack_padded_sequence(self.input_dropout(x), lengths, batch_first=True, enforce_sorted=False)
            packed, _ = layer(packed)
            x, _ = pad_packed_sequence(packed, batch_first=True, total_length=ids.shape[1])
            forward, backward = x.chunk(2, dim=-1)
            x = forward + backward
        return self.dense(x)

    def forward(self, ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        x = self.features(ids)
        return self.head_n(x), self.head_d(x), self.head_s(x)


def export_recurrent_onnx(model: NakdimonRecurrent, path: str | Path, opset: int = 18) -> None:
    """Export packed BiLSTMs as standard ONNX LSTM operators.

    The legacy exporter supports paired pack/pad operations and dynamic batch
    and time axes, unlike the dynamo path for packed sequences. Use CPU weights.
    """
    model.eval()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.ones(2, 16, dtype=torch.int32)
    dummy[0, 9:] = 0
    torch.onnx.export(
        model,
        (dummy,),
        str(destination),
        input_names=["input"],
        output_names=["N", "D", "S"],
        dynamic_axes={
            "input": {0: "batch", 1: "length"},
            "N": {0: "batch", 1: "length"},
            "D": {0: "batch", 1: "length"},
            "S": {0: "batch", 1: "length"},
        },
        opset_version=opset,
        dynamo=False,
        external_data=False,
        verbose=False,
    )

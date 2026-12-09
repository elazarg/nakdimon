"""Both the preserved paper model and released v2 model have frozen outputs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

ort = pytest.importorskip("onnxruntime")

import nakdimon  # noqa: E402
from nakdimon.runtime import Diacritizer, ModelCard  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
V1_MODEL = REPO_ROOT / "spec" / "fixtures" / "NakdimonV1.onnx"
V2_MODEL = Path(__file__).resolve().parents[1] / "src" / "nakdimon" / "data" / "Nakdimon.onnx"


def _golden(version: str) -> dict:
    return json.loads((REPO_ROOT / "spec" / "golden" / f"predict_{version}.json").read_text(encoding="utf-8"))


def _predictor(path: Path) -> Diacritizer:
    # The historical graph performs substantial padded work. Explicit thread
    # counts keep this compatibility test from oversubscribing CI workers.
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    return Diacritizer.from_session(session, ModelCard.load(path))


@pytest.fixture(scope="module")
def v1_diacritizer() -> Diacritizer:
    assert V1_MODEL.is_file(), "paper model fixture must ship with the source checkout"
    assert hashlib.sha256(V1_MODEL.read_bytes()).hexdigest() == _golden("v1")["model_sha256"]
    return _predictor(V1_MODEL)


@pytest.fixture(scope="module")
def v2_diacritizer() -> Diacritizer:
    assert hashlib.sha256(V2_MODEL.read_bytes()).hexdigest() == _golden("v2")["model_sha256"]
    return _predictor(V2_MODEL)


@pytest.mark.parametrize("case", _golden("v1")["cases"])
def test_predict_v1_byte_exact(v1_diacritizer: Diacritizer, case: dict) -> None:
    assert v1_diacritizer.diacritize(case["input"]) == case["output"]


@pytest.mark.parametrize("case", _golden("v2")["cases"])
def test_predict_v2_byte_exact(v2_diacritizer: Diacritizer, case: dict) -> None:
    assert v2_diacritizer.diacritize(case["input"]) == case["output"]


def test_public_default_uses_released_v2_model_and_card(monkeypatch) -> None:
    monkeypatch.delenv("NAKDIMON_MODEL", raising=False)
    path = Path(nakdimon.default_model_path())
    golden = _golden("v2")
    assert path.resolve() == V2_MODEL.resolve()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == golden["model_sha256"]
    assert ModelCard.load(path) == ModelCard(**golden["card"])
    assert nakdimon.__version__ == "2.0.0"
    case = golden["cases"][1]
    assert nakdimon.diacritize(case["input"]) == case["output"]

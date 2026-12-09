"""Research artifacts retain the inference setting and exact encoding inputs."""

import json
import sys
from copy import deepcopy
from dataclasses import asdict

import numpy as np
import pytest
import torch

from nakdimon_train import context_sweep, export, recurrent
from nakdimon_train.data import cache, corpus
from nakdimon_train.experiments import save


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"train_config": {"window": 80}}, (80, 10)),
        ({}, (80, 10)),
        (
            {"train_config": {"window": 256}, "experiment": {"validation_window": 128, "validation_overlap": 64}},
            (128, 64),
        ),
        (
            {
                "train_config": {"window": 256},
                "experiment": {"validation_window": 128, "validation_overlap": 64},
                "inference": {"window": 80, "overlap": 40},
            },
            (80, 40),
        ),
    ],
)
def test_export_card_uses_selected_inference_then_validation_then_legacy(tmp_path, monkeypatch, metadata, expected):
    model = recurrent.NakdimonRecurrent(recurrent.RecurrentConfig(d_model=8))
    checkpoint = tmp_path / "model.pt"
    destination = tmp_path / "model.onnx"
    torch.save({"config": asdict(model.cfg), "model": model.state_dict(), **metadata}, checkpoint)
    # Numerical ONNX parity is covered separately; this checks checkpoint/card integration.
    monkeypatch.setattr(recurrent, "export_recurrent_onnx", lambda model, path: path.write_bytes(b"test model"))
    export.main(str(checkpoint), str(destination))
    card = json.loads(destination.with_suffix(".onnx.json").read_text())
    assert (card["window"], card["overlap"]) == expected


def test_saved_checkpoint_separates_training_window_and_inference(tmp_path):
    model = recurrent.NakdimonRecurrent(recurrent.RecurrentConfig(d_model=8))
    path = tmp_path / "model.pt"
    record = {
        "validation_window": 128,
        "validation_overlap": 64,
        "corpus_caches": {"modern": {"fingerprint": "inputs", "cache_sha256": "arrays"}},
    }
    save(path, model, record, window=256)
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["train_config"]["window"] == 256
    assert state["inference"] == {"window": 128, "overlap": 64}
    assert state["experiment"]["corpus_caches"] == record["corpus_caches"]


@pytest.mark.parametrize(
    ("previous", "expected"),
    [
        ({"window": 256, "validation_window": 128, "validation_overlap": 64}, (128, 64)),
        ({"window": 80}, (80, 10)),
    ],
)
def test_context_sweep_labels_existing_metric_with_its_validation_context(tmp_path, monkeypatch, previous, expected):
    previous["validation"] = {"wor": 0.9}
    monkeypatch.setattr(context_sweep, "OUT", tmp_path)
    monkeypatch.setattr(context_sweep, "load_model", lambda path: (object(), {"experiment": previous}, True))

    class Validation:
        def score(self, model, name, window, overlap):
            return {"wor": 0.8}

    monkeypatch.setattr(context_sweep, "Validation", Validation)
    monkeypatch.setattr(sys, "argv", ["context_sweep", "candidate.pt"])
    context_sweep.main()
    records = json.loads((tmp_path / "candidate-contexts.json").read_text())
    assert (records[0]["window"], records[0]["overlap"]) == expected
    assert records[0]["validation"] == previous["validation"]


@pytest.fixture
def corpus_cache(tmp_path, monkeypatch):
    root = tmp_path / "repository"
    source = root / "corpus" / "document.txt"
    source.parent.mkdir(parents=True)
    source.write_text("אֲנִי בָּא", encoding="utf-8")
    monkeypatch.setitem(corpus.CORPUS_GROUPS, "fixture", ("corpus",))
    calls = []
    original = corpus.encode_corpus

    def encode(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(corpus, "encode_corpus", encode)

    def load():
        return cache.load_cached_corpus("fixture", 80, root=root, cache_dir=root / "cache")

    return load, source, calls, root / "cache" / "cache-fixture-80.npz"


def test_cache_reuses_verified_arrays_and_invalidates_changed_corpus(corpus_cache):
    load, source, calls, path = corpus_cache
    first, first_metadata = load()
    second, second_metadata = load()
    assert len(calls) == 1
    assert first_metadata == second_metadata
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    assert first_metadata["cache_sha256"] == cache.file_sha256(path)
    source.write_text("בָּא אֲנִי", encoding="utf-8")
    changed, metadata = load()
    assert len(calls) == 2
    assert metadata["fingerprint"] != first_metadata["fingerprint"]
    assert not np.array_equal(changed["letters"], first["letters"])
    assert metadata["inputs"]["corpus_files"][0]["sha256"] == cache.file_sha256(source)


def test_cache_invalidates_changed_code_inventory_and_corrupt_npz(corpus_cache, monkeypatch):
    load, _, calls, path = corpus_cache
    _, initial = load()
    monkeypatch.setattr(cache, "_code_hashes", lambda: {"encoder": "changed source hash"})
    _, code_changed = load()
    assert code_changed["fingerprint"] != initial["fingerprint"]
    specification = deepcopy(cache.spec.load_spec())
    letters = specification["inventories"]["v2"]["letters"]
    a, b = letters.index("א"), letters.index("ב")
    letters[a], letters[b] = letters[b], letters[a]
    monkeypatch.setattr(cache.spec, "load_spec", lambda: specification)
    monkeypatch.setattr(corpus, "load_spec", lambda: specification)
    _, inventory_changed = load()
    assert inventory_changed["fingerprint"] != code_changed["fingerprint"]
    path.write_bytes(b"corrupt NPZ contents")
    _, repaired = load()
    assert repaired["fingerprint"] == inventory_changed["fingerprint"]
    assert repaired["cache_sha256"] == cache.file_sha256(path)
    assert len(calls) == 4


def test_cache_rebuilds_legacy_arrays_without_a_manifest(corpus_cache):
    load, _, calls, path = corpus_cache
    path.parent.mkdir(parents=True)
    np.savez(path, letters=np.zeros((1, 80), dtype=np.int32))
    data, metadata = load()
    assert len(calls) == 1
    assert set(data) == {"letters", "niqqud", "dagesh", "sin"}
    assert json.loads(path.with_suffix(".npz.json").read_text()) == metadata

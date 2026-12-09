"""Benchmark gold and comparison models cannot change after selection freezes."""

import pytest

from nakdimon_train.finalize_experiment import freeze_benchmark_inputs, verified_benchmark_inputs


@pytest.fixture
def frozen_inputs(tmp_path):
    gold = tmp_path / "corpus-test"
    (gold / "source").mkdir(parents=True)
    (gold / "source" / "one.txt").write_text("שָׁלוֹם", encoding="utf-8")
    prior = tmp_path / "prior.onnx"
    prior.write_bytes(b"prior model")
    prior.with_suffix(".onnx.json").write_text('{"window":128,"overlap":64}')
    out = tmp_path / "final"
    out.mkdir()
    expected, model = freeze_benchmark_inputs(out, gold, prior)
    return out, gold, {"benchmark_input": expected, "prior_model": model}


def test_corrected_gold_and_prior_are_independent_frozen_snapshots(frozen_inputs):
    out, gold, receipt = frozen_inputs
    path, models = verified_benchmark_inputs(out, receipt, gold)
    assert path == out / "frozen-gold"
    assert models == {"PreviousCandidate": out / "PreviousCandidate.onnx"}
    (gold / "source" / "one.txt").write_text("changed later", encoding="utf-8")
    # A future source edit cannot silently change the frozen experiment's gold.
    assert verified_benchmark_inputs(out, receipt)[0] == path
    with pytest.raises(ValueError, match="differs from frozen gold"):
        verified_benchmark_inputs(out, receipt, gold)


@pytest.mark.parametrize("change", ["label", "extra_file", "prior_weights", "prior_card"])
def test_mutated_frozen_inputs_are_rejected_before_inference(frozen_inputs, change):
    out, _, receipt = frozen_inputs
    targets = {
        "label": out / "frozen-gold" / "source" / "one.txt",
        "extra_file": out / "frozen-gold" / "source" / "two.txt",
        "prior_weights": out / "PreviousCandidate.onnx",
        "prior_card": out / "PreviousCandidate.onnx.json",
    }
    targets[change].write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        verified_benchmark_inputs(out, receipt)


def test_legacy_receipt_cannot_choose_a_new_gold_after_freeze(tmp_path):
    with pytest.raises(ValueError, match="legacy receipt"):
        verified_benchmark_inputs(tmp_path, {}, tmp_path)


def test_empty_gold_cannot_be_frozen(tmp_path):
    gold = tmp_path / "gold"
    gold.mkdir()
    with pytest.raises(ValueError, match="empty input"):
        freeze_benchmark_inputs(tmp_path, gold)

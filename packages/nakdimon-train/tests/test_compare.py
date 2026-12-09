import pytest

from nakdimon_train.compare import compare_systems, paired_bootstrap
from nakdimon_train.metrics import Stats


def test_pairing_and_equal_source_weight_are_preserved():
    scores = {"many_docs": [(0.0, 1.0)] * 9, "one_doc": [(1.0, 0.0)]}
    result = paired_bootstrap(scores)
    assert result["difference_candidate_minus_reference"] == 0
    assert result["percentile_interval"] == [0.0, 0.0]
    identical = paired_bootstrap({"source": [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)]})
    assert identical["percentile_interval"] == [0.0, 0.0]


def test_bootstrap_reproducible_and_uses_document_variation():
    scores = {"a": [(0.0, 1.0), (1.0, 0.0)], "b": [(0.0, 1.0)]}
    result = paired_bootstrap(scores)
    assert result == paired_bootstrap(scores)
    assert result["difference_candidate_minus_reference"] == 0.5
    assert result["percentile_interval"] == [0.0, 1.0]


def test_comparison_matches_stats_macro_and_rejects_alignment_failure(tmp_path):
    correct, wrong = "אֲנִי בָּא", "אני בא"
    documents = [("a", "1.txt", wrong, correct), ("a", "2.txt", correct, wrong), ("b", "1.txt", wrong, correct)]
    for source, name, ref, cand in documents:
        for system, text in [("expected", correct), ("reference", ref), ("candidate", cand)]:
            path = tmp_path / system / source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    result = compare_systems(tmp_path, "reference", "candidate", vocabulary_paths=[])
    stats = Stats(tmp_path / "expected")
    for system in ("reference", "candidate"):
        assert result["macro_wor"][system] == stats.macro_average(system)["wor"]
    assert result["paired_bootstrap"]["difference_candidate_minus_reference"] == 0.5
    assert result["source_count"] == 2 and result["document_count"] == 3
    (tmp_path / "candidate" / "a" / "1.txt").write_text("אני", encoding="utf-8")
    with pytest.raises(ValueError, match="alignment differs"):
        compare_systems(tmp_path, "reference", "candidate", vocabulary_paths=[])


def test_cleanup_cannot_hide_metric_item_misalignment(tmp_path):
    for system, text in [("expected", "א\u200fני בא"), ("reference", "אני בא"), ("candidate", "אני בא")]:
        path = tmp_path / system / "source" / "1.txt"
        path.parent.mkdir(parents=True)
        path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="metric item alignment differs"):
        compare_systems(tmp_path, "reference", "candidate", vocabulary_paths=[])

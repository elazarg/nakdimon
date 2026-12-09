import copy
import json

import pytest

from nakdimon_train.data import annotations as annotation_tools
from nakdimon_train.data.annotations import apply_manifest, fixed_text, letter_anchors, render_annotations, sha256


def records(text, marks):
    return [{**anchor, "marks": row} for anchor, row in zip(letter_anchors(text), marks, strict=True)]


def manifest_for(root, path, before, after, *, offset=None):
    data = (root / path).read_bytes()
    text = data.decode("utf-8")
    start = text.index(before) if offset is None else offset
    return {
        "schema_version": 1,
        "patches": [
            {
                "path": path,
                "sha256": sha256(data),
                "offset": start,
                "end": start + len(before),
                "before": before,
                "after": after,
                "reason": "Reviewed contextual niqqud correction",
            }
        ],
    }


def test_render_copies_every_fixed_character_and_replaces_only_niqqud():
    source = "  מלים?\r\nמילים, ABC\t12!"
    marks = [["hiriq"], ["dagesh", "hiriq"], [], [], ["hiriq"], [], ["dagesh", "hiriq"], [], []]
    result = render_annotations(source, records(source, marks), mark_order="nfc")
    assert result == "  מִלִּים?\r\nמִילִּים, ABC\t12!"
    assert fixed_text(result) == source
    assert render_annotations(result, records(result, [[]] * 9)) == source


def test_render_keeps_non_task_combining_marks_in_the_fixed_stream():
    source = "בָֽ֑ א"
    result = render_annotations(source, records(source, ["hiriq+dagesh", "none"]), mark_order="nfc")
    assert result == "בִּֽ֑ א"
    assert fixed_text(result) == fixed_text(source)


def test_legacy_mark_order_remains_readable_by_both_model_parsers():
    from nakdimon.hebrew import decompose
    from nakdimon_train.tokens import decompose_legacy

    source = "בש\r\n"
    rows = records(source, [["hiriq", "dagesh"], ["segol", "shin_dot", "dagesh"]])
    legacy = render_annotations(source, rows)
    assert legacy == "בִּשֶּׁ\r\n"
    assert decompose_legacy(legacy) == decompose(legacy)
    assert render_annotations(source, rows, mark_order="nfc") == "בִּשֶּׁ\r\n"


def test_qamats_qatan_cannot_be_rendered_as_a_parser_pseudo_letter():
    with pytest.raises(ValueError, match="qamats_qatan.*unsupported"):
        render_annotations("כל", records("כל", [["dagesh", "qamats_qatan"], []]))


def test_qamats_qatan_patch_is_rejected_before_mutation(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    target = root / "source.txt"
    original = "כָּל\r\n".encode("utf-8")
    target.write_bytes(original)
    manifest = manifest_for(root, "source.txt", "כָּל", "כׇּל")
    with pytest.raises(ValueError, match="qamats_qatan.*unsupported"):
        apply_manifest(root, manifest, apply=True, journal_path=tmp_path / "journal.json")
    assert target.read_bytes() == original
    assert not (tmp_path / "journal.json").exists()


@pytest.mark.parametrize(
    "marks",
    [
        ["hiriq", "qamats"],
        ["dagesh", "dagesh"],
        ["shin_dot", "sin_dot"],
        ["rafe", "patah"],
        ["not_a_mark"],
        ["ִ"],
        4,
    ],
)
def test_render_rejects_conflicting_duplicate_or_unknown_marks(marks):
    with pytest.raises(ValueError):
        render_annotations("ש", [{"index": 0, "marks": marks}])


def test_render_rejects_missing_repeated_reordered_or_changed_anchors():
    source = "מילים"
    valid = records(source, [[], [], [], [], []])
    for invalid in [valid[:-1], valid + [valid[-1]], [valid[1], valid[0], *valid[2:]]]:
        with pytest.raises(ValueError, match="anchor"):
            render_annotations(source, invalid)
    invalid = copy.deepcopy(valid)
    invalid[1]["letter"] = "ו"
    with pytest.raises(ValueError, match="anchor"):
        render_annotations(source, invalid)
    invalid = copy.deepcopy(valid)
    invalid[2]["offset"] += 1
    with pytest.raises(ValueError, match="anchor"):
        render_annotations(source, invalid)
    invalid = copy.deepcopy(valid)
    invalid[0]["replacement"] = "מלם"
    with pytest.raises(ValueError, match="fields"):
        render_annotations(source, invalid)


def test_apply_is_dry_by_default_and_preserves_newline_bytes(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    target = root / "source.txt"
    original = "אַת הבקשה\r\n\r\nסוף\n".encode("utf-8")
    target.write_bytes(original)
    manifest = manifest_for(root, "source.txt", "אַת", "אֶת")
    report = apply_manifest(root, manifest)
    assert report["status"] == "planned" and report["patch_count"] == 1
    assert target.read_bytes() == original
    assert list(root.iterdir()) == [target]
    journal = tmp_path / "changes.json"
    report = apply_manifest(root, manifest, apply=True, journal_path=journal)
    assert target.read_bytes() == "אֶת הבקשה\r\n\r\nסוף\n".encode("utf-8")
    stored = json.loads(journal.read_text(encoding="utf-8"))
    assert stored == report
    assert stored["status"] == "applied"
    assert stored["files"][0]["status"] == "applied"
    assert stored["files"][0]["original_sha256"] == sha256(original)
    assert stored["files"][0]["corrected_sha256"] == sha256(target.read_bytes())


@pytest.mark.parametrize("after", ["מִלִּים", "מִילִּים!", " מִילִּים", "מִי לִּים"])
def test_patch_cannot_respell_or_change_punctuation_or_whitespace(tmp_path, after):
    root = tmp_path / "corpus"
    root.mkdir()
    target = root / "source.txt"
    target.write_text("מילים", encoding="utf-8")
    manifest = manifest_for(root, "source.txt", "מילים", after)
    with pytest.raises(ValueError, match="fixed"):
        apply_manifest(root, manifest, apply=True, journal_path=tmp_path / "journal.json")
    assert target.read_text(encoding="utf-8") == "מילים"


@pytest.mark.parametrize("path", ["../outside.txt", "/absolute.txt", "C:/outside.txt", "source.txt:stream"])
def test_paths_cannot_escape_root_or_address_an_alternate_stream(tmp_path, path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "source.txt").write_text("אַת", encoding="utf-8")
    manifest = manifest_for(root, "source.txt", "אַת", "אֶת")
    manifest["patches"][0]["path"] = path
    with pytest.raises(ValueError, match="path"):
        apply_manifest(root, manifest)


def test_every_file_is_validated_before_the_first_write(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    for name in ("first.txt", "second.txt"):
        (root / name).write_text("אַת", encoding="utf-8")
    manifest = manifest_for(root, "first.txt", "אַת", "אֶת")
    manifest["patches"] += manifest_for(root, "second.txt", "אַת", "אֶת")["patches"]
    (root / "second.txt").write_text("אַת השתנתה", encoding="utf-8")
    journal = tmp_path / "journal.json"
    with pytest.raises(ValueError, match="stale"):
        apply_manifest(root, manifest, apply=True, journal_path=journal)
    assert (root / "first.txt").read_text(encoding="utf-8") == "אַת"
    assert not journal.exists()


def test_bad_slices_and_overlaps_are_rejected(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "source.txt").write_text("אַת", encoding="utf-8")
    manifest = manifest_for(root, "source.txt", "אַת", "אֶת")
    invalid = copy.deepcopy(manifest)
    invalid["patches"][0]["before"] = "אבג"
    invalid["patches"][0]["after"] = "אָבג"
    with pytest.raises(ValueError, match="slice"):
        apply_manifest(root, invalid)
    invalid = copy.deepcopy(manifest)
    invalid["patches"] *= 2
    with pytest.raises(ValueError, match="overlapping"):
        apply_manifest(root, invalid)


def test_partial_mark_clusters_cannot_be_patched(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "source.txt").write_text("אַת", encoding="utf-8")
    manifest = manifest_for(root, "source.txt", "א", "אָ")
    with pytest.raises(ValueError, match="complete final character"):
        apply_manifest(root, manifest)
    manifest = manifest_for(root, "source.txt", "ַ", "ֶ")
    with pytest.raises(ValueError, match="complete character"):
        apply_manifest(root, manifest)


def test_apply_requires_a_new_journal_outside_the_corpus(tmp_path):
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "source.txt").write_text("אַת", encoding="utf-8")
    manifest = manifest_for(root, "source.txt", "אַת", "אֶת")
    with pytest.raises(ValueError, match="journal"):
        apply_manifest(root, manifest, apply=True)
    with pytest.raises(ValueError, match="journal"):
        apply_manifest(root, manifest, apply=True, journal_path=root / "journal.json")
    journal = tmp_path / "existing.json"
    journal.write_text("existing evidence", encoding="utf-8")
    with pytest.raises(ValueError, match="journal"):
        apply_manifest(root, manifest, apply=True, journal_path=journal)
    assert journal.read_text(encoding="utf-8") == "existing evidence"


def test_partial_io_failure_retains_originals_and_progress_in_journal(tmp_path, monkeypatch):
    root = tmp_path / "corpus"
    root.mkdir()
    for name in ("first.txt", "second.txt"):
        (root / name).write_text("אַת", encoding="utf-8")
    manifest = manifest_for(root, "first.txt", "אַת", "אֶת")
    manifest["patches"] += manifest_for(root, "second.txt", "אַת", "אֶת")["patches"]
    original_write = annotation_tools._atomic_write

    def fail_second(path, data):
        if path == root / "second.txt":
            raise OSError("simulated unavailable destination")
        return original_write(path, data)

    monkeypatch.setattr(annotation_tools, "_atomic_write", fail_second)
    journal = tmp_path / "journal.json"
    with pytest.raises(OSError, match="simulated"):
        apply_manifest(root, manifest, apply=True, journal_path=journal)
    report = json.loads(journal.read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert [entry["status"] for entry in report["files"]] == ["applied", "pending"]
    assert (root / "first.txt").read_text(encoding="utf-8") == "אֶת"
    assert (root / "second.txt").read_text(encoding="utf-8") == "אַת"

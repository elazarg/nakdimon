import pytest

from nakdimon_train.data.silver import label_file


@pytest.mark.parametrize("teacher_output", ["מִלִּים וְסִפּוּרִים", "מִילִּים וְסִיפּוּרִים נוֹסָפִים"])
def test_teacher_respelling_or_token_misalignment_creates_no_training_file(tmp_path, teacher_output):
    source = tmp_path / "input.txt"
    source.write_text("מילים וסיפורים", encoding="utf-8")
    destination = tmp_path / "new-directory" / "labels.txt"
    with pytest.raises(ValueError, match="document rejected"):
        label_file(source, destination, lambda _: teacher_output)
    assert not destination.parent.exists()


def test_failed_teacher_does_not_clobber_existing_output(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("מילים", encoding="utf-8")
    destination = tmp_path / "labels.txt"
    original = "מִילִּים\r\n".encode("utf-8")
    destination.write_bytes(original)
    with pytest.raises(ValueError, match="document rejected"):
        label_file(source, destination, lambda _: "מִלִּים")
    assert destination.read_bytes() == original


def test_exact_spelling_teacher_output_remains_usable(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("מילים וסיפורים", encoding="utf-8")
    destination = tmp_path / "labels.txt"
    output = "מִילִּים וְסִיפּוּרִים"
    assert label_file(source, destination, lambda _: output) == (2, 0)
    assert destination.read_text(encoding="utf-8") == output + "\n"


def test_aligned_but_unannotated_hebrew_is_not_a_negative_label(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("הילדים קראו סיפורים", encoding="utf-8")
    destination = tmp_path / "labels.txt"
    destination.write_bytes(b"existing labels\r\n")
    with pytest.raises(ValueError, match="no niqqud"):
        label_file(source, destination, lambda text: text)
    assert destination.read_bytes() == b"existing labels\r\n"


def test_conflicting_marks_are_rejected_before_writing(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("אב", encoding="utf-8")
    destination = tmp_path / "labels.txt"
    with pytest.raises(ValueError, match="conflicting vowels"):
        label_file(source, destination, lambda _: "אַָב")
    assert not destination.exists()


def test_non_hebrew_input_does_not_require_niqqud(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("123 abc", encoding="utf-8")
    destination = tmp_path / "labels.txt"
    assert label_file(source, destination, lambda text: text) == (2, 0)


def test_unsupported_qamats_qatan_creates_no_training_file(tmp_path):
    source = tmp_path / "input.txt"
    source.write_text("כל", encoding="utf-8")
    destination = tmp_path / "labels.txt"
    with pytest.raises(ValueError, match="qamats_qatan.*unsupported"):
        label_file(source, destination, lambda _: "כׇּל")
    assert not destination.exists()

from nakdimon_train.split_audit import audit_split, normalize_undotted


def test_undotted_normalization_handles_mark_order_and_whitespace():
    assert normalize_undotted("  שָׁלוֹם\nעוֹלָם ") == "שלום עולם"
    assert normalize_undotted("שָׁלוֹם עולם") == "שלום עולם"


def test_document_overlap_excludes_only_detected_validation_documents(tmp_path):
    def write(name, text):
        path = tmp_path / name
        path.write_text(text, encoding="utf-8")
        return path

    train = [write("train.txt", "שָׁלוֹם עולם"), write("train-long.txt", "prefix abcdefghijklmnop suffix")]
    val = [
        write("exact.txt", "שָׁלוֹם\nעולם"),
        write("contained.txt", "abcdefghijklmno"),
        write("contains.txt", "longer prefix abcdefghijklmnop suffix ending"),
        write("clean.txt", "unrelated content"),
        write("short.txt", "abc"),
    ]
    result = audit_split(train, val, root=tmp_path, minimum_containment_chars=10)
    assert result["clean_validation_paths"] == ["clean.txt", "short.txt"]
    assert result["excluded_validation_paths"] == ["contained.txt", "contains.txt", "exact.txt"]
    assert {x["kind"] for x in result["overlaps"]} == {
        "undotted_exact",
        "validation_contained_in_training",
        "training_contained_in_validation",
    }

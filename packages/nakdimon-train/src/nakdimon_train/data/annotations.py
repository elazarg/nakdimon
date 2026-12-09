"""Letter-locked niqqud annotation and audited corpus corrections.

An annotator supplies marks, never replacement letters. Reviewed text patches
are also accepted, but only if removing mutable niqqud leaves the exact same
characters. No spelling repair, whitespace normalization or linguistic rules
are performed here. File offsets count Unicode code points in UTF-8 decoded
bytes, retaining CRLF. The CLI is a dry run unless ``--apply`` is supplied.

Application validates every file before writing, replaces each file atomically,
and records progress in a journal outside the corpus. It is not a filesystem
transaction across files: an I/O failure can leave a partially applied batch,
whose completed files and before/after hashes remain recorded in that journal.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import tempfile
import unicodedata


MARK_CODES = {
    "sheva": "\u05b0",
    "hataf_segol": "\u05b1",
    "hataf_patah": "\u05b2",
    "hataf_qamats": "\u05b3",
    "hiriq": "\u05b4",
    "tsere": "\u05b5",
    "segol": "\u05b6",
    "patah": "\u05b7",
    "qamats": "\u05b8",
    "holam": "\u05b9",
    "holam_haser": "\u05ba",
    "qubuts": "\u05bb",
    "dagesh": "\u05bc",
    "rafe": "\u05bf",
    "shin_dot": "\u05c1",
    "sin_dot": "\u05c2",
    "qamats_qatan": "\u05c7",
}
MUTABLE_MARKS = frozenset(MARK_CODES.values())
VOWELS = frozenset(chr(c) for c in range(0x05B0, 0x05BC)) | {"\u05c7"}
SHIN_DOTS = frozenset({"\u05c1", "\u05c2"})
_HASH = re.compile(r"[a-fA-F0-9]{64}\Z")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hebrew_letter(char: str) -> bool:
    return "א" <= char <= "ת"


def fixed_text(text: str) -> str:
    """The exact characters a correction is forbidden to change."""
    return "".join(char for char in text if char not in MUTABLE_MARKS)


def _validate_cluster(marks: Sequence[str], letter: str) -> None:
    # Both current corpus parsers stop their vowel range at U+05BB. Recognize
    # qamats qatan for fixed-text comparison, but never admit it as a new label
    # until the readers can consume it without inventing a separate character.
    if "\u05c7" in marks:
        raise ValueError("qamats_qatan is unsupported by the current corpus readers")
    if len(set(marks)) != len(marks):
        raise ValueError("duplicate mark in one character annotation")
    if sum(mark in VOWELS for mark in marks) > 1:
        raise ValueError("conflicting vowels in one character annotation")
    if sum(mark in SHIN_DOTS for mark in marks) > 1:
        raise ValueError("conflicting shin/sin dots in one character annotation")
    if any(mark in SHIN_DOTS for mark in marks) and letter != "ש":
        raise ValueError("shin/sin dots must be attached to shin")
    if "\u05bf" in marks and any(mark in VOWELS or mark == "\u05bc" for mark in marks):
        raise ValueError("rafe conflicts with an explicit vowel or dagesh")


def _decode_marks(codes: str | Sequence[str], letter: str, mark_order: str) -> str:
    if isinstance(codes, str):
        names = [] if codes in {"", "none"} else codes.split("+")
    elif isinstance(codes, (list, tuple)):
        names = list(codes)
    else:
        raise ValueError("marks must be ASCII names in a list or joined by '+'")
    if any(not isinstance(name, str) or name not in MARK_CODES for name in names):
        raise ValueError("unknown ASCII mark code")
    marks = [MARK_CODES[name] for name in names]
    _validate_cluster(marks, letter)
    if mark_order == "legacy":

        def ordering(mark):
            return (0 if mark == "\u05bc" else 1 if mark in SHIN_DOTS else 2, unicodedata.combining(mark))
    else:
        ordering = unicodedata.combining
    return "".join(sorted(marks, key=ordering))


def letter_anchors(text: str) -> list[dict]:
    """Expose fixed Hebrew-letter indices and original code-point offsets."""
    return [
        {"index": index, "offset": offset, "letter": text[offset]}
        for index, offset in enumerate(i for i, char in enumerate(text) if _hebrew_letter(char))
    ]


def render_annotations(text: str, annotations: Sequence[Mapping], *, mark_order: str = "legacy") -> str:
    """Render one indexed mark annotation per Hebrew letter onto fixed text.

    Each row is ``{"index": 0, "marks": ["hiriq", "dagesh"]}``. Indices must
    cover every Hebrew letter exactly once, in order. Optional ``offset`` and
    ``letter`` echoes are checked against the immutable anchor, never trusted
    as replacement content. All other fields are rejected. Cantillation and
    other non-task characters retain their exact sequence. ``legacy`` emits
    dagesh, shin/sin dot, then vowel for v1-readable corpus files; ``nfc`` emits
    new task marks in Unicode combining order. Neither normalizes the original
    text or any unchanged spans.
    """
    if mark_order not in {"legacy", "nfc"}:
        raise ValueError("mark_order must be 'legacy' or 'nfc'")
    if not isinstance(annotations, Sequence) or isinstance(annotations, (str, bytes)):
        raise ValueError("annotations must be a sequence of indexed mark records")
    anchors = letter_anchors(text)
    if len(annotations) != len(anchors):
        raise ValueError("annotation count does not match Hebrew-letter anchors")
    output, position = [], 0
    for anchor, annotation in zip(anchors, annotations, strict=True):
        if not isinstance(annotation, Mapping) or set(annotation) - {"index", "marks", "offset", "letter"}:
            raise ValueError("invalid character annotation fields")
        if type(annotation.get("index")) is not int or annotation["index"] != anchor["index"]:
            raise ValueError("annotation indices must match anchors exactly and in order")
        for key in ("offset", "letter"):
            if key in annotation and annotation[key] != anchor[key]:
                raise ValueError(f"annotation {key} does not match fixed anchor")
        if "marks" not in annotation:
            raise ValueError("every character annotation requires marks")
        marks = _decode_marks(annotation["marks"], anchor["letter"], mark_order)
        offset = anchor["offset"]
        output.append(text[position : offset + 1])
        position = offset + 1
        immutable_marks = []
        while position < len(text) and unicodedata.category(text[position]).startswith("M"):
            if text[position] not in MUTABLE_MARKS:
                immutable_marks.append(text[position])
            position += 1
        output.append(marks + "".join(immutable_marks))
    output.append(text[position:])
    rendered = "".join(output)
    if fixed_text(rendered) != fixed_text(text):
        raise AssertionError("renderer changed immutable content")
    validate_marks(rendered)
    return rendered


def validate_marks(text: str) -> None:
    """Check mark attachment and channel conflicts, without inferring vowels."""
    index = 0
    while index < len(text):
        char = text[index]
        index += 1
        if char in MUTABLE_MARKS:
            raise ValueError("niqqud mark without a Hebrew-letter anchor")
        if not _hebrew_letter(char):
            continue
        marks = []
        while index < len(text) and unicodedata.category(text[index]).startswith("M"):
            if text[index] in MUTABLE_MARKS:
                marks.append(text[index])
            index += 1
        _validate_cluster(marks, char)


@dataclass
class _FilePlan:
    path: Path
    relative: str
    original: bytes
    corrected: bytes
    patches: list[dict]


def _target(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or ":" in name:
        raise ValueError("patch path must be a nonempty relative file path")
    portable = PurePosixPath(name.replace("\\", "/"))
    if portable.is_absolute() or PureWindowsPath(name).drive or ".." in portable.parts:
        raise ValueError("patch path escapes corpus root")
    path = (root / Path(*portable.parts)).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("patch path must resolve to a file inside corpus root")
    return path


def _prepare(root: Path, manifest: Mapping) -> list[_FilePlan]:
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("schema_version") != 1
        or not isinstance(manifest.get("patches"), list)
    ):
        raise ValueError("expected schema_version 1 and a patches list")
    grouped: dict[Path, list[dict]] = {}
    for entry in manifest["patches"]:
        if not isinstance(entry, dict):
            raise ValueError("each patch must be an object")
        required = {"path", "sha256", "offset", "end", "before", "after", "reason"}
        if not required <= entry.keys():
            raise ValueError("patch is missing required fields")
        if not isinstance(entry["sha256"], str) or not _HASH.fullmatch(entry["sha256"]):
            raise ValueError("patch requires the original raw file SHA256")
        if not isinstance(entry["reason"], str) or not entry["reason"].strip():
            raise ValueError("patch requires a nonempty review reason")
        if any(type(entry[key]) is not int for key in ("offset", "end")):
            raise ValueError("offset and end must be integer code-point offsets")
        if any(not isinstance(entry[key], str) for key in ("before", "after")):
            raise ValueError("before and after must be text")
        if not entry["before"] or entry["before"] == entry["after"]:
            raise ValueError("patch must replace a nonempty span with a genuine change")
        if fixed_text(entry["before"]) != fixed_text(entry["after"]):
            raise ValueError("patch changes fixed letters, punctuation, whitespace or non-niqqud marks")
        if unicodedata.category(entry["before"][0]).startswith("M"):
            raise ValueError("patch must begin at a complete character, not inside its marks")
        validate_marks(entry["after"])
        path = _target(root, entry["path"])
        grouped.setdefault(path, []).append(entry.copy())
    plans = []
    for path, patches in sorted(grouped.items()):
        original = path.read_bytes()
        digest = sha256(original)
        text = original.decode("utf-8")
        patches.sort(key=lambda patch: patch["offset"])
        previous_end = 0
        for entry in patches:
            if entry["sha256"].lower() != digest:
                raise ValueError(f"stale file SHA256: {path}")
            start, end = entry["offset"], entry["end"]
            if not 0 <= start < end <= len(text) or text[start:end] != entry["before"]:
                raise ValueError(f"patch slice does not match original text: {path}")
            if start < previous_end:
                raise ValueError(f"overlapping patches: {path}")
            if end < len(text) and unicodedata.category(text[end]).startswith("M"):
                raise ValueError("patch must include the complete final character's marks")
            previous_end = end
        corrected = text
        for entry in reversed(patches):
            corrected = corrected[: entry["offset"]] + entry["after"] + corrected[entry["end"] :]
        if fixed_text(corrected) != fixed_text(text):
            raise AssertionError("patch application changed immutable file content")
        plans.append(_FilePlan(path, path.relative_to(root).as_posix(), original, corrected.encode("utf-8"), patches))
    return plans


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_journal(path: Path, report: dict) -> None:
    _atomic_write(path, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def apply_manifest(
    root: str | Path,
    manifest: Mapping,
    *,
    apply: bool = False,
    journal_path: str | Path | None = None,
) -> dict:
    """Preflight all patches; optionally apply them with a durable audit journal.

    Application requires a new journal outside the corpus, preventing accidental
    ingestion of audit metadata as training text. Dry runs do not write unless
    an explicit journal path is supplied. Existing journals are never replaced
    by a new operation. Do not run this alongside another corpus editor.
    """
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("corpus root must be a directory")
    plans = _prepare(root, manifest)
    journal = Path(journal_path).resolve() if journal_path is not None else None
    if apply and journal is None:
        raise ValueError("applying corrections requires a new journal path")
    if journal is not None and (journal.is_relative_to(root) or journal.exists()):
        raise ValueError("journal must be a new path outside the corpus root")
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "status": "planned",
        "patch_count": sum(len(plan.patches) for plan in plans),
        "file_count": len(plans),
        "files": [
            {
                "path": plan.relative,
                "original_sha256": sha256(plan.original),
                "corrected_sha256": sha256(plan.corrected),
                "status": "pending",
                "patches": plan.patches,
            }
            for plan in plans
        ],
    }
    if not apply:
        if journal is not None:
            _write_journal(journal, report)
        return report
    # Recheck the complete batch before the first mutation; per-file rechecks
    # below also catch changes made while earlier files were being committed.
    for plan in plans:
        if plan.path.read_bytes() != plan.original:
            raise ValueError(f"file changed after preflight: {plan.path}")
    report["status"] = "applying"
    _write_journal(journal, report)
    try:
        for plan, entry in zip(plans, report["files"], strict=True):
            if plan.path.read_bytes() != plan.original:
                raise ValueError(f"file changed after preflight: {plan.path}")
            _atomic_write(plan.path, plan.corrected)
            entry["status"] = "applied"
            _write_journal(journal, report)
        report["status"] = "applied"
        _write_journal(journal, report)
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        _write_journal(journal, report)
        raise
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--root", type=Path, default=Path("hebrew_diacritized"))
    parser.add_argument("--apply", action="store_true", help="apply validated edits; omitted means dry run")
    parser.add_argument("--journal", type=Path, help="new audit file outside the corpus; required with --apply")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    result = apply_manifest(args.root, manifest, apply=args.apply, journal_path=args.journal)
    # Keep stdout usable under legacy Windows console encodings; journals are UTF-8.
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()

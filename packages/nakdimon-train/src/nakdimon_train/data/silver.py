"""Silver-data pipeline: label undotted modern text with a teacher, project the
output into the corpus convention, write silver corpus files (DESIGN.md §6.2).

Every teacher goes through the convention projector: mark-level normalization
plus alignment projection, with respelled tokens rejected (never repaired).
This is where the "LLMs produce nikud that is too good" constraint is enforced
mechanically — normative/ktiv-haser output simply fails projection.

Live-API use is intentionally minimal here: check Dicta ToS before bulk runs.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path

import requests

from nakdimon import hebrew
from nakdimon_train.data.annotations import MUTABLE_MARKS, validate_marks
from nakdimon_train.data.conventions import normalize_marks, project_text

Teacher = Callable[[str], str]

DICTA_URL = "https://nakdan-2-0.loadbalancer.dicta.org.il/api"


def _dicta_word(item: dict) -> str:
    """Accept current string options and legacy [text, metadata] options."""
    if not isinstance(item, dict) or not isinstance(item.get("word"), str):
        raise ValueError("Malformed Dicta word record")
    options = item.get("options")
    if options is None:
        return item["word"]
    if not isinstance(options, list):
        raise ValueError("Malformed Dicta options")
    if not options:
        return item["word"]
    chosen = options[0]
    if isinstance(chosen, list) and chosen:
        chosen = chosen[0]
    if not isinstance(chosen, str) or not chosen:
        raise ValueError("Malformed Dicta first option")
    return chosen


def dicta_teacher(genre: str = "modern", *, keep_qamats_qatan: bool = False, timeout: float = 60.0) -> Teacher:
    def teach(text: str) -> str:
        payload = {
            "task": "nakdan",
            "genre": genre,
            "data": text,
            "addmorph": False,
            "keepqq": keep_qamats_qatan,
            "nodageshdefmem": False,
            "patachma": False,
            "keepmetagim": True,
        }
        r = requests.post(
            DICTA_URL, json=payload, headers={"content-type": "text/plain;charset=UTF-8"}, timeout=timeout
        )
        r.raise_for_status()
        response = r.json()
        if not isinstance(response, list):
            raise ValueError("Malformed Dicta response: expected word records")
        words = [_dicta_word(item) for item in response]
        return normalize_marks("".join(words), keep_qamats_qatan=keep_qamats_qatan)

    return teach


def label_file(path: Path, out_path: Path, teacher: Teacher) -> tuple[int, int]:
    """Teacher-label one undotted file; returns (kept, rejected) token counts.
    Reject the entire document if the teacher changes any token's letters.
    Bare fallback tokens cannot be stored as labels: the corpus encoder treats
    their absent marks as supervised absence, not as missing annotation.
    Entirely unannotated Hebrew is also rejected conservatively, including
    acronym-only samples; aligned partial omissions still need quality review.
    Validation happens before creating or replacing the destination.
    """
    text = " ".join(path.read_text(encoding="utf-8").split())
    undotted = hebrew.remove_niqqud(hebrew.clean_text(text))
    projected, kept, rejected = project_text(undotted, teacher(undotted))
    if rejected:
        raise ValueError(
            f"Teacher respelled or misaligned {rejected} token(s) in {path}; "
            "document rejected before writing training labels"
        )
    validate_marks(projected)
    if any("א" <= char <= "ת" for char in projected) and not any(
        char in MUTABLE_MARKS - {hebrew.RAFE} for char in projected
    ):
        raise ValueError(f"Teacher supplied no niqqud for Hebrew in {path}; document rejected before writing labels")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(projected + "\n", encoding="utf-8")
    return kept, rejected


def label_corpus(in_dir: str, out_dir: str, teacher: Teacher, *, delay_s: float = 1.0) -> None:
    total_kept = total_rejected = 0
    for path in sorted(Path(in_dir).rglob("*.txt")):
        out_path = Path(out_dir) / path.relative_to(in_dir)
        if out_path.exists():
            continue
        kept, rejected = label_file(path, out_path, teacher)
        total_kept += kept
        total_rejected += rejected
        logging.info(f"{path}: kept {kept}, rejected {rejected}")
        time.sleep(delay_s)
    logging.info(
        f"total: kept {total_kept}, rejected {total_rejected} "
        f"({total_rejected / max(1, total_kept + total_rejected):.2%} rejection)"
    )

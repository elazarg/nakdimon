"""Paired, source-stratified uncertainty for the existing macro word metric.

Call only after choosing the candidate using development data. Documents are
resampled within each observed source, retaining equal source weights and the
pairing of the two systems. No model or GPU is loaded by this helper.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from nakdimon import hebrew
from nakdimon_train.eval import DEFAULT_VOCABULARY_PATHS, _check_leakage_guard
from nakdimon_train.metrics import MajorityVocabulary, Stats


def paired_bootstrap(
    source_scores: dict[str, list[tuple[float, float]]],
    *,
    replicates: int = 2000,
    seed: int = 2,
) -> dict:
    """95% percentile interval for candidate-minus-reference macro WOR.

    Each pair is ``(reference_document_WOR, candidate_document_WOR)``. This
    resamples the document, not individual words, preserving within-document
    dependence and using identical resampled indices for both systems.
    """
    if replicates < 1 or not source_scores:
        raise ValueError("positive replicates and at least one source are required")
    rng = np.random.default_rng(seed)
    draws = np.zeros(replicates, dtype=np.float64)
    point_differences = []
    for source in sorted(source_scores):
        values = np.asarray(source_scores[source], dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 2 or not len(values):
            raise ValueError(f"source {source!r} must contain nonempty score pairs")
        if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
            raise ValueError("word accuracies must be finite values between zero and one")
        differences = values[:, 1] - values[:, 0]
        indices = rng.integers(0, len(values), size=(replicates, len(values)))
        draws += differences[indices].mean(axis=1) / len(source_scores)
        point_differences.append(float(differences.mean()))
    low, high = np.quantile(draws, [0.025, 0.975])
    difference = float(np.mean(point_differences))
    return {
        "method": "paired document bootstrap within each source; equal fixed source weights",
        "replicates": replicates,
        "seed": seed,
        "confidence_level": 0.95,
        "difference_candidate_minus_reference": difference,
        "difference_percentage_points": 100 * difference,
        "percentile_interval": [float(low), float(high)],
        "percentile_interval_percentage_points": [float(100 * low), float(100 * high)],
        "limitations": [
            "Conditional on the observed source genres; sources are not resampled.",
            "Does not quantify training-seed variability, model-selection uncertainty or distribution shift.",
            "Assumes documents are suitable independent resampling units within each source; shared provenance can weaken this assumption.",
            "A percentile bootstrap interval is not a posterior probability or proof of superiority.",
        ],
    }


def _alignment_tokens(text: str) -> list[str]:
    return hebrew.clean_text(hebrew.remove_niqqud(text)).split()


def compare_systems(
    benchmark_root: str | Path,
    reference: str,
    candidate: str,
    *,
    vocabulary_paths: list[str | Path] | None = None,
    replicates: int = 2000,
    seed: int = 2,
) -> dict:
    """Use exactly ``Stats.metric_wor`` and its source/document macro weights.

    Missing outputs raise rather than silently changing the sample. Both cleaned
    token alignment and the actual parsed item streams are checked before the
    historical metric is called, so cleanup cannot conceal misaligned inputs.
    """
    for system in (reference, candidate):
        if system in {"", ".", "..", "expected"} or Path(system).name != system:
            raise ValueError("system names must be sibling directory names other than expected")
    if reference == candidate:
        raise ValueError("reference and candidate must be different systems")
    root = Path(benchmark_root)
    _check_leakage_guard(str(root), [reference, candidate])
    paths = DEFAULT_VOCABULARY_PATHS if vocabulary_paths is None else vocabulary_paths
    vocabulary = MajorityVocabulary.from_paths([Path(p) for p in paths]) if paths else None
    stats = Stats(basepath=root / "expected", vocabulary=vocabulary)
    reference_groups = stats.iter_documents_by_folder(["expected", reference])
    candidate_groups = stats.iter_documents_by_folder(["expected", candidate])
    source_scores = {}
    per_source, per_document = [], []
    for reference_docs, candidate_docs in zip(reference_groups, candidate_groups, strict=True):
        if not reference_docs:
            raise ValueError("benchmark source folders must not be empty")
        source = reference_docs[0].source
        scores = []
        for ref_pack, cand_pack in zip(reference_docs, candidate_docs, strict=True):
            if (ref_pack.source, ref_pack.name) != (cand_pack.source, cand_pack.name):
                raise ValueError("reference and candidate document order differs")
            expected_tokens = _alignment_tokens(ref_pack.expected.text)
            for system, pack in ((reference, ref_pack), (candidate, cand_pack)):
                if _alignment_tokens(pack.actual.text) != expected_tokens:
                    raise ValueError(f"undotted token alignment differs: {system}/{source}/{pack.name}")
                if [item.letter for item in pack.actual.hebrew_items()] != [
                    item.letter for item in pack.expected.hebrew_items()
                ]:
                    raise ValueError(f"metric item alignment differs: {system}/{source}/{pack.name}")
            ref_wor = stats.metric_wor(ref_pack)
            cand_wor = stats.metric_wor(cand_pack)
            scores.append((ref_wor, cand_wor))
            per_document.append(
                {
                    "source": source,
                    "document": ref_pack.name,
                    "reference_wor": ref_wor,
                    "candidate_wor": cand_wor,
                    "difference": cand_wor - ref_wor,
                }
            )
        if source in source_scores:
            raise ValueError(f"duplicate source name {source!r}")
        source_scores[source] = scores
        values = np.asarray(scores)
        ref_wor, cand_wor = values.mean(axis=0)
        per_source.append(
            {
                "source": source,
                "documents": len(scores),
                "reference_wor": float(ref_wor),
                "candidate_wor": float(cand_wor),
                "difference": float(cand_wor - ref_wor),
            }
        )
    bootstrap = paired_bootstrap(source_scores, replicates=replicates, seed=seed)
    return {
        "schema_version": 1,
        "benchmark_root": str(root.resolve()),
        "reference": reference,
        "candidate": candidate,
        "metric": "Stats.metric_wor; mean of document means within each source, then equal mean over sources",
        "vocabulary_paths": [str(Path(p)) for p in paths],
        "source_count": len(per_source),
        "document_count": len(per_document),
        "alignment": "passed cleaned undotted token equality and parsed letter-stream equality for both systems",
        "macro_wor": {
            reference: float(np.mean([s["reference_wor"] for s in per_source])),
            candidate: float(np.mean([s["candidate_wor"] for s in per_source])),
        },
        "per_source": per_source,
        "per_document": per_document,
        "paired_bootstrap": bootstrap,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-root", type=Path, required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--vocabulary", nargs="*", default=DEFAULT_VOCABULARY_PATHS)
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = compare_systems(
        args.benchmark_root,
        args.reference,
        args.candidate,
        vocabulary_paths=args.vocabulary,
        replicates=args.replicates,
        seed=args.seed,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Content-verified corpus caches with reproducible encoding provenance."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from nakdimon import encode, hebrew, spec

from nakdimon_train.data import corpus


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _json_sha256(value: object) -> str:
    serialized = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _code_hashes() -> dict[str, str]:
    paths = {module.__name__: Path(module.__file__) for module in (corpus, encode, hebrew, spec)}
    paths[__name__] = Path(__file__)
    return {name: file_sha256(path) for name, path in sorted(paths.items())}


def cache_inputs(group: str, window: int, root: Path) -> dict:
    """Hash every input to corpus encoding, including normalization and labels."""
    root = root.resolve()
    paths = [root / relative for relative in corpus.CORPUS_GROUPS[group]]
    specification = spec.load_spec()
    return {
        "schema_version": 1,
        "group": group,
        "window": window,
        "inventory": "v2",
        "fold_qq": True,
        "corpus_paths": list(corpus.CORPUS_GROUPS[group]),
        "corpus_files": [
            {"path": path.resolve().relative_to(root).as_posix(), "sha256": file_sha256(path)}
            for path in corpus.iter_files(paths)
        ],
        "code_sha256": _code_hashes(),
        "spec_sha256": _json_sha256(specification),
        "inventory_sha256": _json_sha256(specification["inventories"]["v2"]),
    }


def load_cached_corpus(group: str, window: int, *, root: Path, cache_dir: Path) -> tuple[dict[str, np.ndarray], dict]:
    """Reuse only a cache whose inputs and NPZ contents both match its manifest.

    Old caches without manifests are rebuilt. The sidecar retains the full
    content manifest; callers can store its fingerprint and NPZ hash with their
    checkpoint without relying on filenames or file modification timestamps.
    """
    inputs = cache_inputs(group, window, root)
    fingerprint = _json_sha256(inputs)
    cache = cache_dir / f"cache-{group}-{window}.npz"
    sidecar = cache.with_suffix(cache.suffix + ".json")
    if cache.exists() and sidecar.exists():
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
            if (
                metadata["fingerprint"] == fingerprint
                and _json_sha256(metadata["inputs"]) == fingerprint
                and metadata["cache_sha256"] == file_sha256(cache)
            ):
                with np.load(cache, allow_pickle=False) as data:
                    return {key: data[key] for key in data.files}, metadata
        except (KeyError, TypeError, ValueError, OSError, EOFError):
            pass  # Incomplete or corrupt cache: encode again from verified inputs.
    data = corpus.encode_corpus(
        [root / relative for relative in corpus.CORPUS_GROUPS[group]],
        window,
        corpus.load_inventory("v2"),
        fold_qq=True,
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **data)
    metadata = {"fingerprint": fingerprint, "cache_sha256": file_sha256(cache), "inputs": inputs}
    sidecar.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return data, metadata

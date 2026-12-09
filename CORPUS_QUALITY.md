# Corpus correction without respelling

This pass, dated 2026-12-09, separates three questions: whether an LLM changes
full spelling when asked for niqqud; how to prevent that mechanically; and which
existing corpus labels have enough evidence to correct. No new model was trained
on the corrected corpus during this pass, so no accuracy improvement is claimed.

## Controlled generation diagnostic

The 24 challenge sentences contain 142 whitespace-delimited words. They were
constructed before generation to expose full/defective spelling differences,
not sampled to estimate ordinary Hebrew error rates. Two fresh independent
subagents, with the session's inherited model and no model/sampling overrides,
received the same inputs. They used their own knowledge without external
diacritizers or access to other experiment outputs. Only the first response was
retained for each condition.

| Instruction | Sentences with changed letters | Words with changed letters |
|---|---:|---:|
| Add full Hebrew niqqud in context | 23/24 | 53/142 |
| Add niqqud while preserving every original character and full spelling | 0/24 | 0/142 |

For example, ordinary generation changed `סיפורים` to `סִפּוּרִים` and `המילים`
to `הַמִּלִּים`, deleting a yod in each. The latter output can be perfectly
reasonable normative Hebrew and still violate this project's input/output
contract. The preservation instruction produced forms retaining those letters.
This establishes the observed behavior on the challenge, not a universal LLM
failure rate, and does not establish the linguistic correctness of all marks.

A third fresh agent received six of the same sentences as indexed immutable
Hebrew letters and returned only ASCII mark names. All six vectors, covering
176 letter anchors, passed structural validation. The renderer copied the source
letters, spaces and punctuation exactly. This was a subsequent demonstration,
selected after A/B, rather than a preregistered comparative accuracy experiment.

Raw inputs, prompts, responses and scores are in `research/corpus_quality/`.
The model build, sampling settings and actual runtime tokenizer were not exposed
or controlled. There was no repeated sampling or selection of a favorable answer.

## What the tokenizer measurements do and do not show

Using public proxy tokenizers from `tiktoken==0.14.0`, after NFC normalization:

| Encoding | Undotted inputs | Ordinary dotted output | Full-spelling dotted output |
|---|---:|---:|---:|
| `o200k_base` | 314 | 1,156 | 1,153 |
| `cl100k_base` | 797 | 1,864 | 1,894 |

Diacritics increase fragmentation substantially. But full-spelling output was
not consistently more costly than the respelled output, and these are not
confirmed to be the generating model's tokenizer. The two dotted generations
also differ in marks, so their token counts are not a controlled likelihood
comparison. **The cause of respelling has not been identified.** The results are
consistent with a strong learned/prompted convention preference; they do not
prove that tokenization is responsible or irrelevant.

This distinction fits existing evidence: [Gorman and Pinter (2025)](https://aclanthology.org/2025.naacl-short.25.pdf)
report substantial fragmentation of Hebrew and Arabic diacritics. That paper
does not establish the cause of this experiment's spelling changes.
[Dicta's documentation](https://nakdan.dicta.org.il/about) also explicitly
distinguishes full-spelling niqqud from defective-spelling output.

## Correction mechanism

`nakdimon_train.data.annotations` implements a mark-only protocol. An annotator
returns one indexed record per Hebrew letter, with ASCII names such as `hiriq`,
`dagesh` and `shin_dot`. The renderer owns the immutable source text; annotations
cannot supply replacement letters. It rejects missing/duplicate indices,
unknown mark codes, conflicting vowels and misattached marks. An incorrect
choice of vowel remains possible and requires contextual review.

Qamats qatan (`U+05C7`) is recognized but explicitly rejected in new annotations:
the existing v1/v2 corpus parsers do not consume it as a vowel despite the v2
inventory reserving a label for it. None of the applied corrections introduces
it. The guard prevents it from becoming a spurious input character; reader
support and a separate relabeling decision are needed before enabling it.

Reviewed occurrence patches are represented by source-relative path, original
raw-file SHA-256, code-point offsets, exact before/after spans and a reason. The
writer checks every file before mutation, forbids changes to letters, punctuation,
whitespace or non-niqqud marks, rejects overlaps and stale hashes, and preserves
UTF-8 bytes and CRLF outside the changed spans. Application is explicit and
creates a new journal outside the corpus. Each file replacement is atomic;
the whole batch is not a filesystem transaction, and partial I/O failure is
recorded rather than hidden.

Legacy mark order is the default for corpus edits (dagesh, shin/sin dot, vowel),
with NFC order available explicitly. Both the original and v2 parsers are tested
on legacy-rendered multi-mark clusters. The corpus is not globally normalized.

The silver-data pipeline now rejects respelled/misaligned documents instead of
writing bare fallback words as training targets. It also rejects conflicting
marks and entirely unannotated Hebrew before creating or overwriting output.
The latter conservatively excludes acronym-only samples too. Aligned partial
omissions are still a quality-review problem; no heuristic threshold is claimed
to solve them.

## Corpus audit and scope

The original corpus revision was `1211c8f3edafd601922d4be473f678ff79c5a12c`.
The corrected corpus is local commit `28b8d99f3cd0ed245140dd487af3bb1f7ad6fc92`
on `codex/corpus-quality`, referenced by the parent `codex/v2-gpu` branch.
The read-only structural scan covered all 2,033 `.txt` documents. It separated
current training groups from validation, test and unused historical material.
There were no duplicate-identical mark clusters or conflicting vowels in the
current training groups. The 632 conflicting-vowel flags in unused material,
mostly Biblical, were retained for specialist review rather than normalized.

Modern-training word-variant statistics supplied 577 triage entries. Frequency
was used only to find candidates. Each proposed occurrence was reviewed in
context, then independently reviewed again; ambiguous, quoted, historical and
legitimate minority forms were withheld. No global word replacements are used.
The reviewers were separate model-agent contexts. Their agreement is useful
review evidence, not a guarantee of expert-human gold annotation.
Only supplied example occurrences were reviewed; occurrences beyond the
per-variant example cap are not approved by analogy.

Four automatic-source stories were entirely or substantially unannotated. They
contain 60,334 Hebrew letters, of which 47,238 occur in completely unmarked lines
(additional omissions occur in mixed lines). They have been moved **intact** to
`hebrew_diacritized/quarantine/incomplete_niqqud/`, outside the v1 Full recipe and
v2 corpus-group paths. Their original bytes, paths and hashes are recorded in
`hebrew_diacritized/qa/2026-12-09/quarantine.json`. The source is preserved for
future annotation; missing labels are no longer silently treated as negative
labels in those training paths. A fifth flagged file contains a short metadata
hashtag line and is left for source-cleanup review.

The audit and this correction pass do not certify every remaining corpus label.
Validation and held-out test text are outside the training-label edits. Previous
model results refer to the previous corpus revision; this pass does not rewrite
those experiment records.

## Applied changes and verification

The pass applied **490 reviewed mark corrections across 165 modern-training
documents**. All 490 had proposing and independent second-pass approval.
Eleven active proposals were withheld in the second pass, and one earlier
proposal was withdrawn as ambiguous. The complete occurrence manifest, reasons,
contexts and original hashes are in
`hebrew_diacritized/qa/2026-12-09/corrections.json`; the independent decision
reports are beside it. The 577 triage entries are not a complete semantic scan
of the corpus, and the manifest does not authorize changes at unreviewed matches.

Verification accounted for all original 2,033 `.txt` documents: 165 corrected,
4 quarantined byte-for-byte, and 1,864 unchanged. All **150 validation/test corpus
documents remain byte-identical**, as do the superproject's `tests/` files.
Reversing the exact applied spans reconstructs every corrected file's original
SHA-256. All letters, punctuation, whitespace and line endings are unchanged in
the corrected files. Each corrected span produces the same parsed labels in the
v1 and v2 parsers, and all 165 corrected documents pass the current corpus reader
and inventory encoder without cached data.

The targeted suite passed **51 tests**, covering the new annotation/silver
guards, training restart/accumulation, and cache/provenance. Ruff's undefined-name
and unused-import checks passed on the new data tooling. The corpus diff retains
pre-existing trailing spaces on 12 edited lines; these are intentionally
preserved by the immutable-text contract rather than stripped as formatting.
No post-correction training score is reported. Corpus-content fingerprints
invalidate the research runner's old encoded caches; any other precomputed
dataset must likewise be rebuilt after switching corpus revision.

## Reproducing the checks

From the repository root with the project environment installed:

```powershell
.venv\Scripts\python.exe -X utf8 research/corpus_quality/score_probes.py
.venv\Scripts\python.exe -X utf8 research/corpus_quality/verify_corrections.py
.venv\Scripts\python.exe -m nakdimon_train.data.audit --root hebrew_diacritized --out models/corpus-audit/new-audit
.venv\Scripts\python.exe -m pytest --noconftest packages/nakdimon-train/tests/test_annotations.py packages/nakdimon-train/tests/test_silver.py packages/nakdimon-train/tests/test_training.py packages/nakdimon-train/tests/test_research_provenance.py -q
```

`tokenizer_probe.py` needs `tiktoken==0.14.0` and downloads the public encoding
tables. It uses the retained generations and does not call an LLM.
To replay a correction manifest, use its original corpus revision in an isolated
checkout and first run `python -m nakdimon_train.data.annotations MANIFEST --root
CORPUS_ROOT`. Only add `--apply --journal NEW_EXTERNAL_JSON_PATH` after inspecting
the dry-run report. Reapplying to already-corrected files correctly fails its
original-hash check.
Replay also requires the original raw working-file bytes and line endings;
Git's newline conversion can make a checkout of the same commit differ. The
writer fails its hash check in that case instead of guessing new offsets.
The read-only correction verifier uses the compact original path/role/hash
inventory in `hebrew_diacritized/qa/2026-12-09/original-files.json`, without
depending on local caches or the application journal. It uses the same raw-byte
contract and therefore also intentionally rejects a newline-converted checkout.

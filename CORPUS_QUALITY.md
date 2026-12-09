# Corpus correction without respelling

This record covers the initial diagnostic/bounded pass on 2026-12-09 and the
corpus-wide correction pass on 2026-12-10. No new model was trained on these
corrections, so no accuracy improvement is claimed. The earlier 490 corrections
are separate from the new counts below.

## Full corpus pass: 2026-12-10

Corrected corpus revision: `cb1dfa190f345679fd38b163c89e168743484086`.

The pass scanned **all 2,033 TXT documents**, containing **4,073,317 Hebrew word
occurrences** and 16,680,634 Hebrew letters. It includes training, validation,
test, historical/unused sources, and the four quarantined stories. All 8,533
frequency-triage group headers were screened; selected occurrences received
contextual review. The GPU scored every document in approximately 7.1 minutes.
Its 222,019 high-confidence disagreement candidates are prioritization evidence,
not gold: historical Hebrew frequently disagrees with this modern-trained model.

**15,275 exact-span corrections were applied across 671 documents**, relative
to corpus revision `28b8d99f3cd0ed245140dd487af3bb1f7ad6fc92`:

| Corpus role | Changed spans | Changed documents |
|---|---:|---:|
| Modern training | 97 | 59 |
| Premodern training | 1,983 | 182 |
| Automatic-source training | 1,113 | 397 |
| Validation | 54 | 12 |
| Corpus test | 3 | 3 |
| Other sources outside current training | 711 | 14 |
| Quarantined stories | 11,314 | 4 |
| **Total** | **15,275** | **671** |

The quarantined-story changes include **11,223 newly annotated bare word
occurrences**, 90 corrections to existing annotations, and one partially
annotated metadata token. All four stories were read in context. Of the original
11,324 bare tokens, 82 are legitimate fragments (mostly apostrophe-split names)
and 19 remain explicitly unresolved. The files remain quarantined because of
those ambiguities and source defects; no guessed labels are silently promoted
into training. Three initially withheld names were resolved from the original
pointed Hebrew source in a separate adjudication addendum.

The pass also repaired **1,035 doubled-vav cases** traced to the old preprocessing
behavior. These include forms of כוונה, צוואר, תקווה, שלווה, ציווה and להיוולד.
The process used reviewed lexemes and inflections, with contextual exceptions;
it did not invert every matching string. Valid plural holam forms, proper names,
and ambiguous cases were retained. This count overlaps the table rather than
adding to it.

Two annotation-pipeline defects were fixed: current Dicta string options were
being indexed as legacy nested options, truncating a word to its first character;
and broad qamats/vav rewrites could change pronunciation while preserving every
letter. The response reader now accepts both supported shapes. Those broad vowel
rewrites are disabled by default and remain available only through the explicit
`legacy_vowel_rewrites=True` reproduction option.

Every accepted edit has a source hash, exact offsets, target and review reason.
Review depth is recorded honestly: contextual first review, independent grouped
or occurrence review, and narrowly scoped pipeline restoration are distinguished.
The 223 teacher overrides and 11 manual additions received independent contextual
review; all 90 annotated-tail changes received a second contextual review.
Other accepted teacher suggestions had one contextual review. Neither agent
agreement nor structural validation certifies expert-human gold throughout the
corpus. Biblical Jerusalem notation, valid older forms, and uncertain corrections
were preserved. The model's entire disagreement queue was **not** manually read.

Durable evidence is in [`qa/2026-12-10-full`](hebrew_diacritized/qa/2026-12-10-full):
the full baseline inventory, accepted manifest, compressed exact proposal/review
artifacts, all 44 cached teacher responses, model provenance and document coverage,
unresolved dispositions, and verification. Reversing the accepted patches must
recover every baseline file's raw SHA-256; letters, punctuation, spaces, line
endings and non-task marks remain unchanged. Corrected spans must agree between
the v1/v2 parsers and corrected documents must encode through the current reader.

**Held-out gold changed in 15 documents (57 spans).** The other 135 held-out
documents remain unchanged. Future evaluations must record this new corpus
revision and rebuild encoded caches; old and new scores are not measurements
against identical gold labels. No model architecture or linguistic training rules
were added.

Verification passed for all 2,033 documents and all 15,275 corrected spans;
all 671 changed documents encoded successfully. All 38 compressed review artifacts
and 44 cached teacher artifacts passed their recorded hashes. The targeted data,
split-audit and provenance suite passed **53 tests**, and Ruff's F checks passed.
The final structural audit decreased from 881 to 717 flags. All remaining flags
match the baseline after accounting for patch offsets; none were introduced by
this pass. They include 632 Biblical Jerusalem notation flags, 78 retained
final-letter vowel forms/source defects, six marks separated from their intended
letters in unused sources, and one hashtag metadata line.
The corpus diff flags trailing whitespace on 197 changed lines; the raw-byte
reversal and immutable-text checks establish that this whitespace is inherited
unchanged from the source, so it was deliberately preserved.

The sections below document the original diagnostic and bounded first pass;
their unchanged-held-out and intact-quarantine claims describe that earlier
revision, not the subsequent full pass.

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
.venv\Scripts\python.exe -X utf8 research/corpus_quality/verify_full_pass.py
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
The current read-only verifier uses `qa/2026-12-10-full/original-files.json` and
the archived evidence without depending on local caches or the application
journal. The historical `verify_corrections.py` is for corpus revision `28b8d99`
and the first-pass `qa/2026-12-09` inventory. Both intentionally reject a checkout
whose newline conversion changes the recorded raw-byte contract.

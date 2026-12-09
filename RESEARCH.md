# Small-model research plan

Recorded on 2026-12-09. This is a bounded experimental plan, not a claim that a
new architecture is already better. It was recorded while the first fine-tuning
experiments were running; it is not a formal, independently timestamped
preregistration. The hypotheses and selection rules below precede interpretation
of those candidate results. Append results and any departures from the plan
explicitly rather than rewriting the plan to fit an outcome.

## Objective and constraints

Improve modern-Hebrew diacritization while retaining roughly the original model
size and a standalone inference artifact. The existing Transformer has 6,391,382
parameters. The recurrent control has approximately 5.319 million, compared with
5,313,223 in the original paper. Exact counts and artifact sizes must accompany
the final comparison.

Training uses ordinary supervised sequence labeling, established optimizers,
documented schedules and optional weight averaging. No new dictionaries,
linguistic rules, hand-edited predictions or evaluation-specific rules are added.
The existing corpus conventions, label inventory and runtime normalization remain
the task definition. Inspecting weights or error patterns may motivate a
hypothesis; it is not a substitute for a reproducible training procedure.

## Evidence available before these candidates

The first v2 run inherited a 30,000-update, length-1,024 recipe. It was stopped:
that budget was about 1.97 billion padded character positions, vastly larger than
the original corpus curriculum. Its projected duration was not evidence that
such a run was necessary.

A subsequent bounded Transformer baseline used one premodern, two automatic and
three modern epochs, length 80 and batch size 128. It completed 2,826 updates and
28,769,145 non-padding character exposures in about 12 minutes 36 seconds of GPU
training on the GTX 1660 Ti. Its ONNX outputs matched its PyTorch checkpoint in
the tested dynamic shapes, with identical argmax predictions.

Previously observed `tests/new` results, in percent:

| Model | DEC | CHA | WOR | VOC |
|---|---:|---:|---:|---:|
| Original Nakdimon results | 97.91 | 96.37 | 89.75 | 91.64 |
| Earlier v2 CPU results | 95.48 | 92.06 | 77.31 | 81.00 |
| Bounded v2 GPU baseline | 95.91 | 92.84 | 79.69 | 83.06 |

These observations establish a gap, not its cause. In particular, the bounded
baseline matched corpus exposure but did **not** reproduce v1's optimization.
Its global cosine schedule reduced the learning rate from a peak of `3e-4` to
about `2.6e-5` before the modern phase and then to zero. V1 used modern-epoch
rates `1e-3`, `1e-3`, `3e-4`. Different architectures need not share optimal
rates, but this confound makes an architecture-only conclusion premature.
The original paper also reports that its Transformer, CRF and depth variants
did not substantially improve the LSTM. [Original Nakdimon paper, Appendix B](https://aclanthology.org/2022.findings-naacl.75.pdf)

## Development split and selection

The split audit compared 1,809 training documents with 39 modern validation
documents. It found three overlapping validation documents: one exact match
after removing marks and normalizing whitespace, and two containment matches.
Those three documents are excluded from model selection. The exact path lists,
normalization, containment threshold and corpus revision are recorded in
`models/research/split-audit.json`.

All candidates are selected using **whole-document macro word accuracy (WOR) on
the remaining 36 documents**, with the repository's existing metric aggregation
and the same inventory/windowing conventions. Candidate predictions must pass
the word-alignment assertion before scoring. Check validation after every epoch;
retain the best observed checkpoint, not automatically the final epoch. Report
DEC, CHA and VOC as secondary metrics without changing the primary selection
criterion after seeing results.

The bounded Transformer baseline on this audited development set is:

| DEC | CHA | WOR | VOC |
|---:|---:|---:|---:|
| 95.60% | 92.23% | 78.41% | 83.25% |

This is the development reference for the candidates below. It comes from
`models/research/baseline-clean.json`, not from the benchmark test set.

"Clean" means no overlap detected by this audit. It does not establish freedom
from near duplicates, shared sources or author effects. The split is small, and
trying several configurations introduces selection optimism. Report these
limitations and the number of tried candidates alongside any improvement.

The `tests/new` aggregate results above have already been seen. Do not inspect
its document contents or errors to choose configurations. Freeze the candidate
and its inference settings using development results, then make a final
descriptive benchmark comparison.
That comparison must not be described as evaluation on a pristine unseen test
set. No model is selected by its `tests/new` score in this experiment plan.

## Bounded candidate sequence

### 1. Repair modern-domain adaptation

Start each of three independent candidates from
`models/runs/20261209-v1-budget/model.pt`. Use only the modern training group,
three epochs, length 80, batch size 128 and seed 2. The three peak learning rates
are `1e-4`, `3e-4` and `1e-3`.

Each candidate starts with a fresh AdamW optimizer. Use weight decay 0.01 for
matrix parameters and zero for one-dimensional parameters, gradient clipping
at 1.0, and the existing masked cross-entropy objectives. Reset the learning-rate
schedule at each epoch: a short warmup of at most 20 updates, followed by cosine
decay to 10% of that epoch's peak rate. Shuffle without replacement and include
the final partial batch. Each candidate gets exactly three epochs; there is no
automatic escalation to a long run.

Hypothesis: useful modern-domain adaptation was suppressed by the nearly exhausted
global schedule. This experiment changes optimization while preserving the model
and starting weights. The running fine-tuning process predates the addition of
EMA to the experiment runner, so **these three runs do not use EMA**.

### 2. Train a controlled recurrent candidate from scratch

Use two bidirectional LSTMs with 400-dimensional embeddings and hidden states,
summed directions, a 400-dimensional dense layer and three prediction heads.
Pack sequences so right padding is excluded from recurrence. Use locked input
dropout 0.1 and Keras-like Xavier input initialization, orthogonal recurrent
initialization and unit forget bias. These are generic sequence-model choices;
there are no linguistic rules or transferred teacher weights.

Train on the same one/two/three corpus-epoch curriculum, length 80, batch size
128 and seed 2. Use Adam with epsilon `1e-7` and no weight decay. The first
premodern epoch follows the original triangular learning-rate schedule,
approximately `3e-3` to `8e-3` to `1e-4`. Preserve the original callback timing:
the first batch uses `1e-3`, and subsequent batches use the rate computed at the
end of the previous batch. The
automatic epochs use `3e-3`, `1e-3`, and the modern epochs use `1e-3`, `1e-3`,
`3e-4`. These are epoch-wise constant rates after the first triangular phase.

This is a controlled recurrent candidate, not a bitwise reproduction of v1. It
uses the v2 label inventory/parser and fixed 80-character training windows,
whereas v1 used word-aware boundaries. Gradient-norm clipping at 1.0 is retained
for stability. Report these differences when comparing the models.

Hypothesis: the recurrent inductive bias remains effective at this data and
parameter budget. This is a stronger control than assuming that replacing an
LSTM with attention is itself an improvement.

### 3. Optional Transformer control with a reset schedule

If a fresh Transformer comparison is run, retain the 6.391M architecture and the
same six corpus epochs, length, batch size and seed. Use the supervised AdamW
procedure described in candidate 1, with epoch peak rates:

`premodern: 1e-3; automatic: 1e-3, 5e-4; modern: 1e-3, 5e-4, 2e-4`.

This tests whether the recurrent/Transformer difference persists when the latter
gets an independently useful adaptation schedule. Record whether this optional
candidate was actually run; its presence here is not a result.

### Weight averaging for the subsequent scratch runs

Maintain an exponential moving average of parameters alongside each subsequent
scratch candidate, using
`decay = min(0.995, (1 + updates) / (10 + updates))`.
Evaluate raw and EMA weights after each epoch, and select using the same audited
validation WOR. Report that both versions were considered. The deployed model
still contains one set of weights with the same architecture and parameter count.
Do not average independently initialized models.

Weight averaging is an established technique; this exact adaptive EMA formula is
an experimental recipe choice, not a claim taken from the SWA paper or a promised
gain on Hebrew. [Weight-averaging research](https://arxiv.org/abs/1803.05407)

### Inference context after checkpoint selection

After choosing a recurrent checkpoint, compare context/overlap settings
`80/40`, `128/64`, `256/128` and `1024/128` on the same audited development set.
V1 trained on short sequences but performed inference on longer documents, so
limiting the recurrent candidate to 80-character inference could confound its
comparison. Select the setting by development WOR, and report every tried
setting. Freeze both weights and inference settings before the final benchmark
comparison. This additional development-set selection is part of the selection
optimism described above; it does not create a new held-out evaluation.

## Deferred ideas

Knowledge distillation is a standard possible next step: combine gold-label
cross-entropy with temperature-scaled teacher/student KL divergence, rather than
hand-writing rules or substituting teacher argmax labels for all gold labels.
[Distillation reference](https://arxiv.org/abs/1503.02531)

It is deferred here because the released v1 model's `Full` training recipe
includes validation data. Without independent provenance, it is not a clean
teacher or initializer for selecting models on this development split. A teacher
trained without the held-out documents, or a genuinely independent development
set, is needed before claiming such a comparison is uncontaminated.

Large undotted-corpus pretraining, long-context training, external teacher APIs,
and architecture sweeps are also deferred. The current experiments require no
new data acquisition and have finite epoch budgets. Compare measured elapsed time
and validation gain before committing more GPU time; a 28-hour duration is not
the default research budget.

## Evidence to append when runs finish

- Candidate, seed, parent checkpoint if any, corpus revision, exact parameter
  count, schedule, number of epochs and measured wall time.
- Every epoch's audited validation scores, identifying raw versus EMA weights
  and the checkpoint selected by WOR.
- Any plan deviations, failed candidates, exclusions or numerical problems.
- The frozen candidate's export parity and artifact size, followed by the final
  descriptive `tests/new` comparison and its already-observed-test caveat.

Candidate logs/checkpoints live under `models/research/`; they are local research
artifacts, not packaged replacement models. Candidate results are intentionally
not asserted in this initial plan.

## Prospective continuation extension: 2026-12-09

Recorded after the six-epoch recurrent run and its inference-context sweep,
before launching this continuation. This is an explicit bounded extension of
the initial plan, based only on development results. The final `tests/new`
comparison has not been viewed when this extension is recorded; the earlier
benchmark aggregates above remain already-observed evidence.

The recurrent run completed in approximately 11 minutes 45 seconds. Its modern
epochs continued to improve on the audited development set:

| Overall epoch | Raw WOR | EMA WOR |
|---|---:|---:|
| 4 | 86.889% | 86.538% |
| 5 | 87.300% | 87.546% |
| 6 | 87.610% | 87.842% |

The context sweep produced very similar scores across settings; its best setting
was context 128 with overlap 64, with WOR 87.9012% for the epoch-6 EMA checkpoint.
Freeze **128/64** for evaluating both this incumbent and every continuation
checkpoint. This observation does not establish a substantial benefit from
longer inference context.

The continued training is exactly three additional passes over the modern
training group, starting from the epoch-6 EMA weights:

- Training window 256 and batch size 32, chosen to fit GPU memory.
- Fresh Adam, epsilon `1e-7`, no weight decay; constant learning rates `3e-4`,
  `1e-4`, `3e-5` in the three respective epochs. There is no triangular phase.
- The existing dropout and gradient-norm clipping at 1.0 remain in effect.
- Initialize a fresh EMA from the starting weights and reset its update count;
  use the adaptive decay formula recorded above.
- Evaluate raw and EMA weights after every epoch using fixed inference 128/64
  and the same 36-document macro WOR. Keep the incumbent eligible to win; retain
  it if no continuation checkpoint improves that selection score.
- Stop after these three epochs, including if the final development score is
  still improving. Freeze the selected weights and inference settings before
  the final descriptive benchmark comparison.

This adds three modern corpus passes: the full candidate trajectory now has one
premodern, two automatic and six modern epochs. Record the additional optimizer
updates, non-padding character exposures and measured time with the results.
It is not an equal-training-budget comparison with the initial six-epoch run.
The changed window, batch size, optimizer state and extra adaptation are a
combined candidate; any improvement cannot be attributed causally to longer
context alone. This extension increases development-set selection and inherits
the split and selection-optimism limitations above.

## Completed development results

The following tables are transcribed from the local research JSON artifacts.
Every score here is a percentage on the audited 36-document development set;
none is a new held-out benchmark result. All candidates used seed 2. The
optional fresh Transformer control was **not run**.

### Transformer fine-tuning

All nine epoch checkpoints below were evaluated at inference context/overlap
80/10, with raw weights only. Each row is an independent restart from the bounded
Transformer baseline, whose development WOR was 78.4053%.

| Peak learning rate | Epoch 1 WOR | Epoch 2 WOR | Epoch 3 WOR | Cumulative seconds through epoch 3 |
|---|---:|---:|---:|---:|
| `1e-4` | 79.2127 | 79.9953 | 80.5739 | 163.0 |
| `3e-4` | 79.5644 | 80.7022 | 81.2539 | 180.5 |
| `1e-3` | 78.8492 | 80.2599 | 81.2822 | 180.6 |

Sources: `models/research/ft-0.0001.json`, `ft-0.0003.json`, `ft-0.001.json`.
The best fine-tuned Transformer was the `1e-3` epoch-3 checkpoint, with DEC
96.2891%, CHA 93.4409%, WOR 81.2822% and VOC 85.7039%. Adaptation improved the
baseline, but these tested Transformer recipes remained behind the recurrent
candidate. This does not establish that all Transformer configurations are
inferior.

### Recurrent training from scratch

The recurrent model contains exactly **5,319,222 parameters**. This initial
six-epoch run used inference context/overlap 80/10 for every epoch evaluation.
Times are cumulative through the EMA evaluation, so raw and EMA times must not
be added together.

| Epoch | Corpus | Learning rate | Raw WOR | EMA WOR | Cumulative seconds |
|---|---|---|---:|---:|---:|
| 1 | Premodern | Triangle described above | 66.7979 | 66.8298 | 213.8 |
| 2 | Automatic | `3e-3` | 83.0991 | 84.2741 | 378.7 |
| 3 | Automatic | `1e-3` | 85.1995 | 85.4307 | 538.8 |
| 4 | Modern | `1e-3` | 86.8893 | 86.5377 | 594.0 |
| 5 | Modern | `1e-3` | 87.3002 | 87.5458 | 648.9 |
| 6 | Modern | `3e-4` | 87.6102 | 87.8420 | 705.1 |

Source: `models/research/lstm-reset.json`. The selected checkpoint from this run
was epoch-6 EMA, saved as `models/research/lstm-reset-best.pt`.

### Context sweep with the initial recurrent checkpoint fixed

| Context / overlap | DEC | CHA | WOR | VOC |
|---|---:|---:|---:|---:|
| 80 / 10, reused epoch score | 97.5912 | 95.7484 | 87.8420 | 91.5065 |
| 80 / 40 | 97.6037 | 95.7775 | 87.8937 | 91.4906 |
| **128 / 64** | **97.6038** | **95.7776** | **87.9012** | **91.5035** |
| 256 / 128 | 97.6038 | 95.7778 | 87.8934 | 91.4957 |
| 1024 / 128 | 97.6028 | 95.7759 | 87.8934 | 91.4957 |

Source: `models/research/lstm-reset-best-contexts.json`. There were four fresh
context evaluations; 80/10 reused the existing epoch result. Selection by WOR
fixed 128/64 for the continuation comparison. The differences between the four
new settings are very small and are not evidence of a reliable context-length
advantage. The context artifact has no elapsed-time field; no precise sweep
duration is inferred from its file timestamps.

### Completed bounded continuation and winner

All three planned modern epochs completed. Every evaluation below used the
fixed inference context/overlap 128/64, while training used window 256 and batch
size 32.

| Continuation epoch | Learning rate | Raw WOR | EMA WOR | Cumulative seconds through EMA |
|---|---|---:|---:|---:|
| 1 | `3e-4` | 87.7407 | **87.9843** | 95.4 |
| 2 | `1e-4` | 87.7890 | 87.8512 | 174.0 |
| 3 | `3e-5` | 87.8474 | 87.8231 | 241.4 |

Source: `models/research/lstm-long.json`. The selection rule chooses
**continuation epoch-1 EMA**, saved as `models/research/lstm-long-best.pt`, with
inference 128/64. Its DEC is 97.6333%, CHA 95.8273%, WOR 87.9843% and VOC
91.6408%. Its WOR exceeds the eligible incumbent's 87.9012% by only **0.0831
percentage points**. Later continuation epochs did not improve it. This small
validation-selected difference is not a demonstrated generalization gain or a
causal estimate of the effect of longer training windows.

This records the winner selected by development scores. It does not claim that
the freeze/export/benchmark steps below have completed or assert their results.

### Exposure and timing accounting

The corpus-cache audit in `models/research/provenance.json` verified 9,523,106
non-padding encoded characters in a premodern pass, 7,023,212 in an automatic
pass and 1,733,205 in a modern pass. Modern windows of length 80 and 256 contain
the same 1,733,205 non-padding characters. Counts include repeated exposure
across epochs; they are not counts of unique text or supervised labels.

| Trajectory or additional work | Optimizer updates | Non-padding character exposures |
|---|---:|---:|
| Initial recurrent six epochs | 2,826 | 28,769,145 |
| Selected continuation epoch 1 only | 219 | 1,733,205 |
| **Selected checkpoint's complete training trajectory** | **3,045** | **30,502,350** |
| All three continuation epochs, additional work | 657 | 5,199,615 |
| All recurrent exploration, including later unselected epochs | 3,483 | 33,968,760 |
| All three Transformer fine-tunes, additional work | 1,548 | 15,598,845 |

Update counts follow the audited cache row counts, batch sizes and inclusion of
the final partial batch. The selected recurrent weights therefore saw one
premodern, two automatic and **four** modern passes. Six modern passes were
executed during recurrent exploration, but the final two cannot have influenced
the earlier saved winner. The Transformer parent baseline is additional work
and is not counted again in the fine-tune row.

The JSON `seconds` fields measure cumulative training-loop wall time through
validation. They exclude model construction and preloaded corpus/cache setup;
they include preceding validation and checkpoint writes. They are not pure GPU
kernel times. The initial recurrent run took 705.1 seconds by this measure; the
winning continuation checkpoint was available after another 95.4 seconds,
approximately **13 minutes 20 seconds** along its training trajectory. Completing
all three continuation epochs used 241.4 seconds instead.

The three Transformer fine-tunes totalled 524.2 seconds. Together with the full
initial recurrent run and continuation, the recorded candidate-loop times sum to
1,470.7 seconds, approximately **24 minutes 31 seconds**. That is not the total
project elapsed time: it excludes the earlier Transformer baseline, its stopped
oversized predecessor, context sweeping, cache preparation, audits and final
export/benchmark work. The earlier baseline's reported GPU-training duration has
a different timing scope and should not be presented as directly comparable to
these validation-inclusive loop times.

## Reproduction and provenance

Run the following commands in order from the repository root, using a fresh
working copy to preserve the archived research outputs. They assume the CUDA
environment is already installed, the corpus submodule is available at commit
`1211c8f3edafd601922d4be473f678ff79c5a12c`, and the bounded Transformer parent
checkpoint exists at `models/runs/20261209-v1-budget/model.pt`. The recorded
environment was Python 3.13.6, PyTorch `2.14.1+cu126`, CUDA build 12.6, Windows
and the GTX 1660 Ti. These commands describe reproduction; they do not claim that
an additional run or benchmark was performed while writing this document.

```powershell
# Audit training/validation overlap before selecting any candidate.
& .\.venv\Scripts\python.exe -P -m nakdimon_train.split_audit --root . --out models/research/split-audit.json --minimum-containment-chars 100

# Three raw-only Transformer fine-tunes from the bounded parent checkpoint.
& .\.venv\Scripts\python.exe -P -m nakdimon_train.experiments --plan finetune

# Six-epoch recurrent run from scratch, evaluating raw and EMA weights.
& .\.venv\Scripts\python.exe -P -m nakdimon_train.experiments --plan lstm

# Select inference context while holding the recurrent checkpoint fixed.
& .\.venv\Scripts\python.exe -P -m nakdimon_train.context_sweep models/research/lstm-reset-best.pt

# Explicit bounded extension: three modern epochs, training 256/32,
# fixed validation 128/64, starting from lstm-reset-best.pt.
& .\.venv\Scripts\python.exe -P -m nakdimon_train.experiments --plan continuation
```

The plans encode the rates, seeds and corpus epochs in `experiments.py`; the
continuation encodes evaluation 128/64. The commands intentionally omit the
optional `--plan transformer`, which was not run. Compare the continuation's
validation records with the incumbent at the same 128/64 setting before
freezing. For the results recorded above, epoch-1 EMA in `lstm-long-best.pt` wins.
Only after that selection, use:

```powershell
# Freeze the validation-selected weights/settings and verify ONNX export.
& .\.venv\Scripts\python.exe -P -m nakdimon_train.finalize_experiment freeze --checkpoint models/research/lstm-long-best.pt --window 128 --overlap 64 --out models/research/final

# Descriptive comparison only after successful freezing/export verification.
& .\.venv\Scripts\python.exe -P -m nakdimon_train.finalize_experiment benchmark --out models/research/final
```

`freeze` writes a selection receipt and hashes before export, copies its
selection evidence, verifies PyTorch/ONNX outputs and records the artifact size.
`benchmark` requires that receipt and successful export verification, checks the
frozen artifacts and sources, then compares the frozen candidate with the
packaged v1 reference. It does not select a model. A fresh output directory is
required for a separate freeze; existing frozen selections are not overwritten.
The final comparison remains descriptive because earlier `tests/new` aggregate
scores were already observed.

Historical execution and current reproduction source must be distinguished:

- The three fine-tunes ran in one process that had loaded `experiments.py`
  before EMA and alignment assertions were added. No exact launch-source
  snapshot was retained for that process. Their JSON records and predictions
  are raw only; subsequent CPU audits checked prediction alignment. The current
  `finetune` plan explicitly disables EMA and expresses the same training
  recipe, but is not the exact historical source or a byte-for-byte claim.
- `models/research/source-lstm/sha256.json` identifies selected source snapshots
  captured before the recurrent launch. Its `experiments.py` SHA-256 is
  `b8e47aa5e216ccd7bda4df3881200e5694082eb2ca9dc6af95293fbb67a25def`.
- `models/research/source-continuation/sha256.json` records the continuation
  launch snapshots, including the prospective plan. Its `experiments.py`
  SHA-256 is
  `bbe829ccc3bc85a1182664ed991fbdfdea055f4a656d80203c5b91fe9bc2e03e`.
- The current corpus-cache loader adds input/code fingerprints and NPZ hashes.
  Earlier training used the archived caches; the audit independently re-encoded
  them and found exact array equality. Current reproduction checks or rebuilds
  caches through the updated loader rather than attributing that later cache
  provenance mechanism to the original training processes.
- `models/research/provenance.json` records corpus/document hashes, cache
  audits, source revisions and their limitations. These selected snapshots are
  not a complete hermetic environment, and an identical seed does not establish
  bitwise reproducibility across different runtimes or hardware.

## Frozen artifact and implementation checks

The selected checkpoint was frozen at `2026-12-09T20:37:22.617663Z`, before
the final descriptive comparison. It is continuation epoch-1 EMA, with inference
window 128 and overlap 64. Its 5,319,222 parameters are 0.113% more than the
original 5,313,223. The single-file ONNX artifact is 21,287,770 bytes, compared
with 21,312,852 bytes for the packaged v1 artifact. The packaged default model
has not been replaced.

The candidate lives in `models/research/final/NakdimonV2.onnx`, with its required
`.onnx.json` sidecar, copied checkpoint, frozen selection receipt, immutable
selection evidence, and an exact `frozen-source/` source archive. Its SHA-256 is
`ebcb92c6db3872aac2cfceaacbbaa109fe0eb8c8bddc29342c87505c2fa0f1f8`.

Export verification compared PyTorch and ONNX on dynamic shapes `(1,80)`,
`(2,127)` and `(3,128)`, including mixed right-padding and an all-padding row.
Every head's argmax matched; the largest absolute logit difference was
`8.59e-6`. Four synthetic text examples, including empty input and a long input
crossing window boundaries, matched byte-for-byte between Python and the
JavaScript runtime using `onnxruntime-node`. This is not a browser/WebGPU test.

The Python runtime/training suite passed 90 tests with 9 historical pre-NFC
fixture tests skipped; 10 subsequently added provenance/cache tests also passed.
The JavaScript suite passed all 8 tests, including v1 golden ONNX predictions.
Ruff's undefined/unused-name checks and `git diff --check` passed. The legacy
TorchScript exporter emits expected deprecation and dynamic-LSTM warnings;
the shape/padding parity checks above verify the exported artifact directly.

To use the candidate from this checkout:

```python
from nakdimon.runtime import Diacritizer

model = Diacritizer("models/research/final/NakdimonV2.onnx")
print(model.diacritize("שלום עולם"))
```

## Post-freeze benchmark validity check

Before final scores were available, a post-freeze overlap audit found two of
the 110 benchmark documents overlapping training: `kol/2.txt` is contained in
`modern/kol-briut/NakdanResults32647806.txt`, and `kol/4.txt` is identical after
undotting and punctuation removal to `modern/kol-briut/NakdanResults46385531.txt`.
The exact evidence is in `models/research/final/test-overlap-audit.json`.

The planned 110-document comparison remains primary. A secondary sensitivity
analysis was recorded at `2026-12-09T20:40:04.781277Z`, before the primary metrics
existed: exclude exactly those two documents from both systems and expected
text, leaving 108 documents and the same 11 equally weighted sources (8 rather
than 10 documents in `kol`). This does not change weights, inference settings
or model selection. It is not a claim that all remaining near duplicates or
source dependencies have been eliminated.

## Final descriptive benchmark results

The frozen candidate and the packaged v1 reference were evaluated on the same
110 documents using the existing metric definitions and equal weighting of the
11 observed sources. Scores below are percentages; differences are candidate
minus reference in percentage points.

| Metric | Packaged v1 | Frozen candidate | Difference |
|---|---:|---:|---:|
| DEC | 97.9063 | 97.9645 | +0.0582 |
| CHA | 96.3675 | 96.4508 | +0.0834 |
| **WOR** | **89.7473** | **90.0681** | **+0.3207** |
| VOC | 91.6450 | 91.5997 | -0.0452 |
| OOV WOR | 63.6448 | 64.8407 | +1.1959 |
| OOV VOC | 68.3222 | 68.5265 | +0.2043 |

Source: `models/research/final/metrics.json`. The candidate's point estimate is
higher for word accuracy, but its small VOC regression means the descriptive
improvement is not uniform across metrics. OOV word accuracy is a secondary
observation, not a separately established statistically reliable improvement.

The primary word-accuracy difference is **+0.3207 percentage points**, with a
95% paired-bootstrap interval of **[-0.1230, +0.7753] percentage points**. This
interval includes zero: the result is inconclusive about superiority over v1.
It is also not an equivalence test. The uncertainty calculation used 2,000
paired document resamples within sources, seed 2, retaining equal fixed source
weights. Source: `models/research/final/comparison.json`.

That interval is conditional on the observed source genres. It does not include
training-seed variability, the uncertainty introduced by selecting among
candidates, or distribution shift. Shared document provenance can weaken the
assumption that documents are independent resampling units. No posterior
probability of superiority is inferred from this bootstrap.

### Sensitivity to the two detected training overlaps

The previously recorded secondary exclusion analysis is complete. It reused
the frozen predictions without additional inference or model-selection changes,
excluded exactly `kol/2.txt` and `kol/4.txt`, and kept the same 11 equally
weighted sources across the remaining 108 documents.

| Comparison | Packaged v1 WOR | Candidate WOR | Difference, points | 95% interval, points |
|---|---:|---:|---:|---|
| Primary: all 110 documents | 89.7473 | 90.0681 | +0.3207 | [-0.1230, +0.7753] |
| Secondary: 108 documents | 89.8295 | 90.0632 | +0.2337 | [-0.1850, +0.6647] |

Source: `models/research/final/sensitivity-results.json`. The reduced point
estimate and interval crossing zero preserve the same inconclusive conclusion.
Excluding detected overlaps does not establish that the remaining documents are
free of shared sources or other duplication. The primary 110-document result
remains unchanged; the exclusion was not used to choose a preferred headline.

The practical result is a newly trained model of essentially the original size
that reaches v1-level performance on this descriptive comparison after a short,
standard supervised training trajectory. The data do not establish a reliable
accuracy advantage. The released v1 `Full` recipe includes validation data;
the new candidate's training groups exclude the validation directory, and its
selection used the 36 documents retained by the overlap audit. The two models
also differ in data representation, optimization and selection history. This is
not a controlled experiment that attributes the score difference to architecture
or optimizer alone. Earlier benchmark aggregates had already been observed, so
these results retain the previously disclosed test-reuse limitation.

## Separate migration result: preserving the released v1 weights

An ancillary conversion rebuilt the released v1 graph using two standard ONNX
bidirectional LSTM operators, carrying over its learned weights with the required
gate-order and matrix-layout transformations. It performed no training and did
not change the frozen candidate, its selection, or the packaged default model.
The artifact is `models/research/v1-fused/NakdimonV1Fused.onnx`, with its v1
inventory sidecar. The converter is pinned to the audited released-model hash.

The converted model's outputs were byte-identical to the freshly generated v1
reference outputs on **all 110 benchmark documents**. This is evidence for an
accuracy-preserving migration on that checked set, separate from the newly
trained model comparison above. The compatibility record is
`models/research/v1-fused/benchmark/parity.json`; no new gold-score-based model
selection was performed for this conversion.

The converted graph supports dynamic batch and sequence dimensions but requires
nonzero token IDs followed only by zero padding, as supplied by the runtime.
Internal zero IDs are unsupported, although the original graph permits them.
Numerically close logits and matching predictions on the checked inputs do not
guarantee bitwise logits or identical predictions for every possible input,
particularly near prediction ties.

The recorded converted-model inference time for those 110 documents was 41.22
seconds with one CPU intra-operation thread and one inter-operation thread;
generation including file I/O took 41.41 seconds. This was one run with concurrent
workloads. Reference inference used four threads in a separate run, so these
measurements do not constitute a controlled latency comparison or a quantified
speedup claim.

The conversion and its synthetic/golden-vector checks are reproducible through
the promoted tool. Use a separate output location to retain the original audit
artifacts:

```powershell
& .\.venv\Scripts\python.exe -P -m nakdimon_train.convert_v1 --source packages/nakdimon/src/nakdimon/data/Nakdimon.onnx --out models/research/v1-fused-reproduction/NakdimonV1Fused.onnx --golden spec/golden/predict_v1.json
```

This command runs conversion and synthetic/golden checks; the separately recorded
110-document compatibility check is not part of that command. Retain the model
card and the right-padding constraint when using the converted artifact.

The promoted `nakdimon_train.convert_v1` CLI was subsequently run: its synthetic
and golden-vector checks passed, and it reproduced the identical converted ONNX
SHA-256 `95d0ec2c2571b9ad2eed28a8dd062ad301ca0d25a91494d01ad9cb9d8ec3d780`.

## Post-benchmark source and verification note

After the benchmark, the generic comparison tool gained a stricter parsed
Hebrew-letter-stream alignment guard and one focused regression test. The frozen
finalizer had already checked that alignment for all benchmark inputs, so this
additional future-input guard does not change the recorded results. The exact
original source remains in the frozen source archive; the current `compare.py`
must not be described as the source originally hashed into that receipt.
Reproducing an existing frozen receipt requires its corresponding source, while
the commands above in a fresh working copy create a new receipt from the current
source.

Across the recorded checks, 101 distinct Python tests passed, with 9 historical
pre-NFC fixture tests skipped; all 8 JavaScript tests passed. The 101 consists of
the original 90, 10 added provenance/cache tests and the new alignment regression
test, rather than a claim that all checks ran in one invocation.


## Corrected-corpus retraining plan: 2026-12-10

Recorded before launching training on corpus commit
`cb1dfa190f345679fd38b163c89e168743484086`. Preserve earlier artifacts and write
this run to `models/research-corrected-20261210`. Rebuild content-verified caches
from current sources, and rerun the training/validation overlap audit. The four
quarantined stories remain outside training. No new labels, linguistic rules,
architecture changes or teacher weights enter this training run.

Train the 5,319,222-parameter recurrent model from scratch with seed 2 and the
same six-epoch premodern/automatic/modern curriculum, optimization and raw/EMA
selection recipe described above. Initial epoch selection uses the prior 80/10
validation setting. Evaluate its selected incumbent at the previously established
128/64 setting. Run exactly three continuation epochs at training window 256,
batch 32 and modern learning rates 3e-4, 1e-4, 3e-5; evaluate at 128/64. Select
between the continuation winner and the incumbent using corrected, overlap-audited
validation macro WOR. Keep 128/64 fixed; no new context or hyperparameter sweep.

Re-score the previous frozen research model on the corrected validation labels
for comparison. Freeze the new candidate and export it before reading its test
scores. Compare with both the prior frozen research model and packaged v1 on the
same corrected 110-document corpus test gold. Also score the same predictions
against the original `tests/new` gold, and report the pre-existing 108-document
sensitivity subset excluding `kol/2.txt` and `kol/4.txt`, which overlap training.
Use paired document bootstrap intervals with equal source weights as before.
These are descriptive comparisons: the benchmark was previously observed, the
corpus audit inspected held-out labels, and no claim of an untouched test set is
made. One seed does not establish a causal or reproducible gain from corrections.

Keep model size and runtime settings fixed. Report actual elapsed training-loop
time, all validation candidates, corpus/cache/source hashes, export parity,
current-gold scores and the original-gold sensitivity. Do not replace the
packaged default merely because training finished.


## Corrected-corpus training and test results: 2026-12-10

The bounded retraining and three-way evaluation are complete. The new model
reaches **90.3174% macro word accuracy** on corrected 110-document test gold,
versus **90.0919%** for the previous research model and **89.7012%** for packaged
v1. The gain over v1 persists on original gold and after removing the two known
training overlaps. The smaller gain over the previous model is inconclusive.
No packaged default model was replaced.

Compact, committed results are in
[`research/results/20261210-corrected-corpus.json`](research/results/20261210-corrected-corpus.json).
Full local artifacts, predictions and provenance are under
`models/research-corrected-20261210/`. Corpus revision is
`cb1dfa190f345679fd38b163c89e168743484086`.

### Training, selection and size

All four content-verified caches were rebuilt from the corrected sources.
Training used 1,805 documents; all four quarantined stories remained excluded.
The overlap audit again retained 36 development documents. The recipe used
ordinary supervised labeling with Adam and EMA, unchanged architecture and
seed 2. No teacher weights or linguistic prediction rules were introduced.

| Stage / epoch | Raw validation WOR | EMA validation WOR | Cumulative loop seconds |
|---|---:|---:|---:|
| Scratch 1 | 67.2014% | 67.0929% | 179.9 |
| Scratch 2 | 84.0513% | 84.7213% | 316.3 |
| Scratch 3 | 85.8794% | 86.0195% | 455.2 |
| Scratch 4 | 87.2939% | 86.8686% | 505.2 |
| Scratch 5 | 87.7383% | 87.8488% | 553.8 |
| Scratch 6 | 87.9773% | 88.0421% | 601.1 |
| Continuation 1 | 88.1012% | 88.2162% | 54.1 |
| Continuation 2 | 88.1942% | 88.2507% | 106.9 |
| Continuation 3 | 88.2561% | 88.2889% | 162.3 |

Scratch rows use validation 80/10, matching the previous recipe. Its selected
epoch-6 EMA checkpoint scores **88.1082%** when rescored at fixed 128/64.
All continuation rows use 128/64. Continuation epoch-3 EMA wins over that
incumbent at **88.2889%**; the previous research model scores **88.3161%** on
the same corrected development labels. Thus this is the best checkpoint from
the new training trajectory, not a development-confirmed improvement over
the previous model. Weights and settings were frozen before test scoring.

| Stage | Epochs | Updates | Nonpadding character exposures | Loop seconds | Process seconds |
|---|---:|---:|---:|---:|---:|
| Scratch | 6 | 2,812 | 28,612,561 | 601.12 | 616.25 |
| Continuation | 3 | 657 | 5,199,615 | 162.32 | 177.53 |
| Total | 9 | 3,469 | 33,812,176 | 763.44 | 793.78 |

Training-loop time includes validation: **12 minutes 43 seconds** total.
Process time, including startup, was **13 minutes 14 seconds**; cache preparation
took another 84.32 seconds. The primary benchmark took 555.65 seconds, separately.
Early training overlapped implementation tests, so these are observed wall times,
not a controlled speed comparison. The selected trajectory has one premodern,
two automatic and six modern passes; the previous selected artifact had four
modern passes, although its exploration also executed six.

The model retains **5,319,222 parameters** and a **21,287,770-byte ONNX** artifact,
with inference window 128 and overlap 64. Its SHA-256 is
`8e5a1c6793319ba2624995e9317b638f4b0a95d6caf334df64c1881de20081f5`.

### Primary corrected-gold benchmark

All three systems use identical frozen 110-document gold, eleven equally
weighted sources, and the current modern-training vocabulary for OOV metrics.
Scores below are percentages.

| Metric | Released v1 | Previous research model | Corrected-corpus model |
|---|---:|---:|---:|
| DEC | 97.8938 | 97.9706 | 98.0260 |
| CHA | 96.3446 | 96.4620 | 96.5550 |
| WOR | 89.7012 | 90.0919 | 90.3174 |
| VOC | 91.5939 | 91.6186 | 91.9377 |
| OOV WOR | 63.4350 | 64.9456 | 64.7303 |
| OOV VOC | 68.1124 | 68.6314 | 68.9529 |

New minus v1 WOR is **+0.6162 percentage points**, with paired-bootstrap 95%
interval **[+0.2032, +1.0481]**. New minus previous is **+0.2255 points**, interval
**[-0.1628, +0.5911]**. These are document-bootstrap intervals conditional on the
observed sources, not uncertainty over training seeds or model selection.
OOV WOR is slightly lower than the previous model, so improvement is not uniform
across all reported metrics.

### Gold and overlap sensitivity

The original and corrected test trees have identical runtime-cleaned undotted
inputs. The same frozen predictions were therefore reused with verified hashes;
no additional training, inference changes or model selection took place. The
108-document analyses exclude exactly `kol/2.txt` and `kol/4.txt`.

| Gold / documents | v1 WOR | Previous WOR | New WOR | New minus v1, 95% interval (pp) | New minus previous, 95% interval (pp) |
|---|---:|---:|---:|---:|---:|
| original-gold-110 | 89.7473% | 90.0681% | 90.3635% | +0.6162 [+0.2032, +1.0481] | +0.2955 [-0.1100, +0.6932] |
| corrected-gold-108 | 89.7846% | 90.0883% | 90.2995% | +0.5149 [+0.1480, +0.8841] | +0.2113 [-0.1819, +0.5885] |
| original-gold-108 | 89.8295% | 90.0632% | 90.3444% | +0.5149 [+0.1480, +0.8841] | +0.2812 [-0.1220, +0.6703] |

The original-gold scores for v1 and the previous research model exactly reproduce
their earlier recorded metrics. The point gain over v1 is unchanged by gold
revision; it remains positive after the known-overlap exclusions. Every interval
against the previous research model includes zero.

This is a previously observed benchmark, and the annotation audit inspected
held-out data using model-assisted triage. The two overlap exclusions do not
establish source or document independence. One seed, changed labels, removed
incomplete documents and different selected training trajectories prevent an
isolated causal claim about the corrections. The practical conclusion is a
usable small candidate with a consistent gain over released v1 on these checks,
without established superiority over the prior research candidate.

### Verification and use

All **153 Python tests and 8 JavaScript tests passed**; nine historical pre-NFC
fixture checks were skipped. Three dynamic-shape PyTorch/ONNX checks, including
right padding and an all-padding row, preserved every argmax; maximum absolute
logit error was 1.34e-5. Four Python/JavaScript examples matched byte-for-byte,
including empty and multi-window text. Both independent audits verified selection,
cache/source provenance, frozen model/gold hashes and paired comparisons.

Use the local model together with its `.onnx.json` sidecar:

```python
from nakdimon.runtime import Diacritizer
model = Diacritizer("models/research-corrected-20261210/final/NakdimonV2.onnx")
print(model.diacritize("שלום עולם"))
```

For a new reproduction directory, rerun `nakdimon_train.split_audit --out
<run>/split-audit.json`, then `nakdimon_train.experiments --plan lstm --out <run>`
and `--plan continuation --out <run>`. As above, rescore the scratch incumbent at
128/64 and compare it with every continuation record before choosing a checkpoint.
Do not select using test results. Freeze with explicit `--selection-dir <run>`,
`--expected-dir hebrew_diacritized/test_modern`, and
`--prior-model models/research/final/NakdimonV2.onnx`. Existing plan outputs are
refused to protect old runs. The actual launch source archives and exact commands
are retained under the recorded run directory.

After freezing, run the `finalize_experiment benchmark --out <run>/final` command,
`node research/check_export_js.mjs <run>/final`, and
`python -P research/corrected_corpus_sensitivity.py --final <run>/final`.
The generalized finalizer binds gold, reference artifacts, corpus/vocabulary
hashes and the explicit selection directory before benchmark evaluation.

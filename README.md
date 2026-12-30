# shortcut-audit

**How much of your benchmark score is reachable without using your features?**

```
pip install shortcut-audit
shortcut-audit data.csv --label y --split split --group gene --reported 0.958
```

```
  group_identity    0.921  [0.903, 0.938]   disjoint n/a (chance by construction)
  group_prevalence  0.904  [0.881, 0.925]   disjoint n/a (chance by construction)
  label_prior       0.500

  Test rows whose group also appears in train: 100%

  Shortcut ceiling   0.921   (group_identity)
  Reported           0.958
  Informative margin +0.037
```

A 2026 preprint reports that **0.92 of a 0.96 AUROC** on a ClinVar missense
benchmark is reachable *without looking at the variant at all* — gene identity
alone. This is one command that would have told you.

## What it does

Fits deliberately stupid baselines on your training split, scores them on your
test split with your metric, and reports the best one.

| Baseline | Uses | Catches |
|---|---|---|
| `group_identity` | groups | Gene or protein identity standing in for example-level effect |
| `group_prevalence` | groups | Label concentration within groups |
| `homology_1nn` | sequences | Train/test sequence similarity |
| `position_only` | positions | Positional hotspots and nothing else |
| `label_prior` | — | Harness check (see below) |

It also measures the condition that makes group shortcuts available at all:
**what fraction of test rows belong to a group that also appears in train.** 100%
means a random split; 0% means a group-disjoint one.

## What it deliberately does not do

It does not tell you whether a high ceiling is a defect. If gene identity reaches
0.95 on a tuberculosis resistance set, that is real biology — resistance mutations
genuinely concentrate in *katG*. On a ClinVar pathogenicity benchmark the same
number is a confound, because the claim is about variant effects. **Same
measurement, opposite meaning, and only you know which claim you are making.**

Tools that pronounce on this are wrong half the time. This one reports and stops.

## The harness gate

If the training or test split is single-class, or the split puts every row on one
side, the report is `VOID` and **no ceiling is shown**. A broken harness must not
produce a reassuring number.

## Where this sits

| | What it does | Why this is different |
|---|---|---|
| [REFORMS](https://doi.org/10.1126/sciadv.adk3452) | 32-item human checklist | Asks whether you considered leakage; produces no number. A 2026 analysis found such checklists did not stop leaked results propagating. |
| Static leakage analysis (arXiv 2026) | Finds overlap/multi-test/preprocessing leakage in **code** | Reads code, not data |
| [GraphPart](https://doi.org/10.1093/nargab/lqad088) | **Prevents** homology leakage by partitioning | Preventive and prospective; sequence similarity only |
| **shortcut-audit** | Measures what a split already permits | Diagnostic, data-level, empirical |

Leakage has been documented in 294 papers across 17 fields
([Kapoor & Narayanan, *Patterns* 2023](https://doi.org/10.1016/j.patter.2023.100804)),
648 across 30 in a 2026 follow-up.

## Python API

```python
from shortcut_audit import audit

r = audit(y, split, groups=genes, positions=pos, reported=0.958)
print(r)                 # the block above
r.to_dict()              # machine-readable
r.to_markdown()          # a table for a paper or README
```

Every input but `y` and `split` is optional; baselines lacking their input are
reported as skipped, never silently dropped.

## Tests

```bash
python tests/test_synthetic.py        # five cases with known answers
python tests/test_homology_real.py    # 100 real NDM variants, no arguments needed
python tests/test_invariance.py       # row order must not change any number
python tests/test_tb_case.py <features.json>
```

The synthetic suite includes the case that matters most: **real signal with an
uninformative group must not be flagged.** A tool that cries leakage on
everything is worse than no tool.

`test_tb_case.py` runs a real 13,790-variant WHO tuberculosis catalogue dataset
whose answer is independently known: 121 positives, 79% of them in two genes, and
a published feature AUROC of ~0.51. The audit returns a ceiling of 0.954 against
that, reproducing the published conclusion that the gene explains more than the
feature does.

`test_invariance.py` permutes the whole dataset and requires every reported
field -- ceiling, margin, verdict, each score, each interval -- to come back
identical. A dataframe that was sorted or grouped upstream is the same dataset,
so a number that moves with row order is not a property of the data. This test
found two defects beyond the tie bug: the one-hot fit converged differently on
permuted rows, which moved the reported **ceiling** when positions were the only
feature, and the seeded bootstrap resampled positions rather than canonically
ordered pairs, so every interval drifted.

`test_homology_real.py` runs `homology_1nn` on 100 real NDM beta-lactamase
variants, rebuilt from their published mutation lists against the NDM-1
reference. Synthetic strings cannot reproduce the regime this baseline is for --
a family of close homologs whose median pairwise Jaccard is 0.93 -- and that
regime is where its tie behaviour decides the answer.

## A worked finding

[`findings/proteingym-clinical/`](findings/proteingym-clinical/) audits
ProteinGym's clinical benchmark: 62,727 ClinVar substitutions, 2,525 proteins.
Its per-gene averaging reduces gene identity to chance exactly as intended
(0.851 pooled, 0.500 per gene). Position inside the gene it does not reach --
residue index alone reaches a mean per-gene AUC of 0.671 across 1,642 genes,
within 0.073 of the lowest-scoring supervised predictor on the board.

## Honest limitations

- **Binary classification only.** No regression, no multi-class.
- **`homology_1nn` uses k-mer Jaccard, not alignment identity.** It keeps the
  dependency list to numpy and scikit-learn; it is a similarity proxy. On close
  homologs it is a coarse one: a single substitution moves at most `k` of roughly
  `L` k-mers, so the most similar training sequence is frequently not unique. On
  the 100-variant NDM set, 11 of 30 held-out rows have a tie at the top. The
  baseline averages the labels of every tied neighbour, which makes the score
  independent of input row order, but it cannot separate sequences the k-mer
  proxy cannot tell apart. Where that resolution matters, the number is a floor
  on homology leakage rather than a measurement of it.
- **`label_prior` is exactly 0.5 under AUROC by construction.** It is a harness
  check, not a discriminative baseline, and is excluded from the ceiling.
- **Group-keyed baselines cannot be split-tested.** Under a group-disjoint split a
  one-hot model sees unseen categories and returns a constant, so its score is
  chance by construction, not evidence. The tool prints `n/a` rather than a
  number that looks meaningful. Measured group overlap is reported instead.

## Licence

MIT.

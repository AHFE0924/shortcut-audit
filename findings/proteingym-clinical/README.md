# ProteinGym's clinical benchmark: what a feature-free baseline reaches

Run 30 December 2026 with `shortcut-audit` 0.1.2 against ProteinGym v1
`clinical_substitutions`: 62,727 ClinVar substitutions across 2,525 human
proteins, 51.0% pathogenic.

**Short version.** ProteinGym averages AUC per gene, and that is the right
call: it reduces gene identity to chance, which is the failure most ClinVar
benchmarks have. It does not reduce *position* to chance. A baseline that knows
only the residue index reaches a mean per-gene AUC of **0.671** across 1,642
genes, inside the benchmark's own protocol. The three lowest-scoring published
predictors sit within 0.07 to 0.15 of that.

> **Revised 30 Dec, same day.** The first version of this page scored 950 genes
> with a single 70/30 split per gene and reported 0.689. Extending to every
> gene with at least two variants of each class — 1,642 genes, 87% of variants
> — gives **0.671**, and weakens the headline comparison: position ties or
> beats ClinPred on **6.2%** of genes, not the 18% first reported. The 950-gene
> subset was the larger genes, which is where position does best. The numbers
> below are the fuller, less flattering ones.

This is not a claim that the benchmark is broken. See
[what this does not claim](#what-this-does-not-claim).

---

## 1. The per-gene averaging works

| Scoring | `group_identity` AUC |
|---|---|
| Pooled across all genes | **0.851** |
| Per gene, then averaged — ProteinGym's protocol | **0.500** exactly |

Pooled, knowing only which gene a variant sits in reaches 0.851. Pathogenic
variants are in genes that average 72% pathogenic; benign variants are in genes
that average 29%. Per-gene pathogenic rate runs from 0.011 to 0.995 (sd 0.272),
so pooling is badly confounded.

Scored per gene the feature has a single value, emits a constant, and
contributes exactly nothing.

Two design choices earn this. The per-gene averaging itself, stated in
ProteinGym's own
[`performance_clinical_benchmarks.py`](https://github.com/OATML-Markslab/ProteinGym/blob/main/proteingym/performance_clinical_benchmarks.py),
and the fact that **every one of the 2,525 proteins contains both classes** —
not one all-pathogenic or all-benign gene in the set.

The useful number to take away: **a pooled ClinVar AUC is competing against a
0.851 floor.** Pooled AUCs are common in the literature. This one is not
ProteinGym's.

## 2. Position is not covered

A supervised baseline given only the residue index, scored by within-gene
stratified k-fold (k up to 5), AUC computed per fold and averaged. Every gene
with at least two variants of each class qualifies: **1,642 genes, 54,331
variants, 87% of the benchmark**.

| | |
|---|---|
| Mean per-gene AUC, 5 seeds | **0.671** (sd 0.004) |
| Variant-weighted mean | 0.708 |
| Median gene | 0.686 |
| Labels shuffled within gene, 5 seeds | **0.502** (sd 0.002) |
| Genes above 0.70 | 47% |

### Why per-fold AUC rather than pooled out-of-fold predictions

Each fold fits its own model, so out-of-fold predictions are not on a common
scale and pooling them before ranking is not safe. Measured against shuffled
labels, where the true answer is 0.5 by construction:

| Protocol | Null | Bias |
|---|---|---|
| Pooled out-of-fold | 0.485 | **−0.015** |
| Mean of per-fold AUC | 0.506 | +0.006 |
| Mean of 5 random splits | 0.505 | +0.005 |

Pooling is biased low. This page uses per-fold averaging, which has the
smallest bias and the widest gene coverage. The residual +0.005 is not
corrected for; subtract it if you want the conservative reading.

The shuffled control is the point: destroy the position–label relationship and
the number collapses to chance, so this is structure in the data rather than
leakage in the protocol.

It grows with how well-studied the gene is:

| Variants in gene | Genes | Mean AUC |
|---|---|---|
| 2–10 | 376 | 0.605 |
| 10–20 | 541 | 0.653 |
| 20–50 | 467 | 0.679 |
| 50–150 | 209 | 0.732 |
| 150+ | 49 | **0.781** |

The 883 genes that cannot be scored have fewer than two variants of one class.
They hold 13% of the benchmark and are, by construction, the ones where any
within-gene estimate would be noise.

## 3. Against the published models, on the same genes

ProteinGym publishes per-gene AUCs for every baseline, so this compares like
with like instead of against a leaderboard headline. Both columns cover an
identical gene set, model by model.

| Track | Model | Model AUC | Position | Margin | Genes where position ties or wins |
|---|---|---|---|---|---|
| supervised | FATHMM | 0.736 | 0.663 | **0.073** | **40%** |
| supervised | DANN | 0.815 | 0.663 | 0.151 | 30% |
| supervised | MutationTaster | 0.817 | 0.663 | 0.154 | 28% |
| supervised | PolyPhen2 (HVAR) | 0.901 | 0.663 | 0.239 | 15% |
| supervised | CADD | 0.911 | 0.663 | 0.247 | 15% |
| supervised | REVEL | 0.938 | 0.662 | 0.277 | 10% |
| supervised | MetaRNN | 0.980 | 0.663 | 0.317 | 7% |
| supervised | ClinPred | 0.983 | 0.663 | 0.320 | 6% |
| zero-shot | LRT | 0.805 | 0.662 | 0.143 | 29% |
| zero-shot | SIFT | 0.887 | 0.663 | 0.224 | 19% |
| zero-shot | ESM-1b | 0.901 | 0.663 | 0.238 | 15% |
| zero-shot | EVE | 0.923 | 0.663 | 0.260 | 12% |
| zero-shot | PoET (200M) | 0.930 | 0.663 | 0.267 | 12% |

All 29 models are printed by `run_audit.py`.

The strong models clearly beat position: ClinPred is ahead on 94% of genes.
The interesting end of the table is the bottom — FATHMM, a published and still
widely cited predictor, is ahead of residue index on only 60% of them.

## What this does not claim

- **The zero-shot rows are not a fair contest, and are included for context
  only.** This baseline trains on 70% of each gene's labels. PoET, EVE, GEMME,
  ESM-1b and the other zero-shot entries see no labels at all. The supervised
  rows are the like-for-like comparison.
- **These 1,642 genes are not all 2,525.** ProteinGym's published averages run
  over every gene, so the model AUCs in section 3 differ slightly from the
  leaderboard (ESM-1b is 0.901 on this subset against 0.892 published). Every
  row compares matched genes, so the margins hold, but they do not transfer to
  leaderboard figures.
- **Position carrying signal is not by itself a defect.** Pathogenic variants
  cluster in functional domains; that clustering is real biology. A model that
  uses it is not necessarily taking a shortcut. `shortcut-audit` reports the
  ceiling and refuses to call it a confound, because only the person making a
  claim can say whether position is part of their task.
- **Nothing here is evidence about training-set overlap.** The supervised
  predictors may have seen some of these variants during training. This tool
  cannot see that and makes no claim about it.
- ProteinGym handles the gene-identity problem well. Gene-level circularity in
  ClinVar is a known issue in the literature; this write-up quantifies it on
  one benchmark and reports a second axis that the fix does not reach.

The defensible summary: **0.671 is a floor a supervised ClinVar method should be
asked to clear, and it is not currently reported anywhere.**

## Reproduce

```bash
pip install shortcut-audit pandas pyarrow scipy
python run_audit.py clinical_substitutions.parquet [zs_pergene.csv sup_pergene.csv]
```

No benchmark data is redistributed here. Fetch
`clinical_substitutions/train-00000-of-00001.parquet` (9.1 MB) from
[ProteinGym_v1 on Hugging Face](https://huggingface.co/datasets/OATML-Markslab/ProteinGym_v1),
and the two optional per-gene CSVs from
`benchmarks/clinical_{zero_shot,supervised}/substitutions/AUC/clinical_substitutions_AUC_DMS_level.csv`
in the [ProteinGym repository](https://github.com/OATML-Markslab/ProteinGym).

## Credit

ProteinGym is MIT licensed and its authors made the design choice that this
audit confirms works.

Note on where the project lives: this audit used ProteinGym v1 data and the
per-gene AUCs published in `OATML-Markslab/ProteinGym`. In December 2026 the
maintainers stated that they no longer maintain that repository and moved the
project to [github.com/ProteinGym](https://github.com/ProteinGym), where it is
being reworked. The clinical benchmark audited here has not yet been ported
there, so these numbers describe v1 as published, not whatever the rebuild
settles on.

```bibtex
@inproceedings{NEURIPS2023_cac723e5,
  author    = {Notin, Pascal and Kollasch, Aaron and Ritter, Daniel and
               van Niekerk, Lood and Paul, Steffanie and Spinner, Han and
               Rollins, Nathan and Shaw, Ada and Orenbuch, Rose and
               Weitzman, Ruben and Frazer, Jonathan and Dias, Mafalda and
               Franceschi, Dinko and Gal, Yarin and Marks, Debora},
  booktitle = {Advances in Neural Information Processing Systems},
  title     = {ProteinGym: Large-Scale Benchmarks for Protein Fitness
               Prediction and Design},
  volume    = {36},
  pages     = {64331--64379},
  year      = {2023}
}
```

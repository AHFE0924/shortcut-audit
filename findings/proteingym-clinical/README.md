# ProteinGym's clinical benchmark: what a feature-free baseline reaches

Run 30 December 2026 with `shortcut-audit` 0.1.2 against ProteinGym v1
`clinical_substitutions`: 62,727 ClinVar substitutions across 2,525 human
proteins, 51.0% pathogenic.

**Short version.** ProteinGym averages AUC per gene, and that is the right
call: it reduces gene identity to chance, which is the failure most ClinVar
benchmarks have. It does not reduce *position* to chance. A baseline that knows
only the residue index reaches a mean per-gene AUC of **0.689**, inside the
benchmark's own protocol. Several published predictors sit within 0.05 to 0.13
of that.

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

A supervised baseline given only the residue index, trained on 70% of each
gene's variants and tested on the rest. 950 genes with at least 10 variants and
both classes on each side of the split, covering 44,284 variants.

| | |
|---|---|
| Mean per-gene AUC, 5 independent splits | **0.689** (sd 0.005) |
| Variant-weighted mean | 0.735 |
| Labels shuffled within gene, 5 seeds | **0.502** (sd 0.010) |

The shuffled control is the point: destroy the position–label relationship and
the number collapses to chance, so this is structure in the data rather than
leakage in the protocol.

It grows with how well-studied the gene is:

| Variants in gene | Genes | Mean AUC |
|---|---|---|
| 10–20 | 334 | 0.649 |
| 20–50 | 383 | 0.679 |
| 50–150 | 187 | 0.764 |
| 150+ | 46 | **0.792** |

## 3. Against the published models, on the same genes

ProteinGym publishes per-gene AUCs for every baseline, so this compares like
with like instead of against a leaderboard headline. Both columns cover an
identical gene set, model by model.

| Track | Model | Model AUC | Position | Margin | Genes where position ties or wins |
|---|---|---|---|---|---|
| supervised | FATHMM | 0.736 | 0.690 | **0.046** | **47%** |
| supervised | DANN | 0.814 | 0.692 | 0.123 | 41% |
| supervised | MutationTaster | 0.823 | 0.691 | 0.133 | 37% |
| supervised | PolyPhen2 (HVAR) | 0.906 | 0.689 | 0.217 | 26% |
| supervised | CADD | 0.912 | 0.691 | 0.221 | 26% |
| supervised | REVEL | 0.945 | 0.688 | 0.257 | 21% |
| supervised | MetaRNN | 0.980 | 0.691 | 0.288 | 19% |
| supervised | ClinPred | 0.983 | 0.691 | 0.292 | 18% |
| zero-shot | LRT | 0.807 | 0.691 | 0.117 | 39% |
| zero-shot | SIFT | 0.889 | 0.690 | 0.199 | 30% |
| zero-shot | ESM-1b | 0.905 | 0.691 | 0.214 | 25% |
| zero-shot | EVE | 0.927 | 0.691 | 0.237 | 23% |
| zero-shot | PoET (200M) | 0.933 | 0.691 | 0.243 | 23% |

All 29 models are printed by `run_audit.py`.

Even against ClinPred at the top of the board, residue index alone ties or
beats it on 18% of genes.

## What this does not claim

- **The zero-shot rows are not a fair contest, and are included for context
  only.** This baseline trains on 70% of each gene's labels. PoET, EVE, GEMME,
  ESM-1b and the other zero-shot entries see no labels at all. The supervised
  rows are the like-for-like comparison.
- **These 950 genes are the larger ones.** ProteinGym's published averages run
  over all 2,525 genes, so the model AUCs in section 3 differ from the
  leaderboard (ESM-1b is 0.905 on this subset against 0.892 published). Every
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

The defensible summary: **0.689 is a floor a supervised ClinVar method should be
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

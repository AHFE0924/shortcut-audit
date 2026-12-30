"""Reproduce the ProteinGym clinical-benchmark audit.

    pip install shortcut-audit pandas pyarrow scipy
    python run_audit.py clinical_substitutions.parquet [zs_pergene.csv sup_pergene.csv]

The benchmark file is not redistributed here. Get it from
https://huggingface.co/datasets/OATML-Markslab/ProteinGym_v1
  -> clinical_substitutions/train-00000-of-00001.parquet   (9.1 MB)

The two optional CSVs are ProteinGym's own published per-gene AUCs, from
  benchmarks/clinical_{zero_shot,supervised}/substitutions/AUC/
      clinical_substitutions_AUC_DMS_level.csv
in github.com/OATML-Markslab/ProteinGym. Supply them for section 3.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from shortcut_audit import audit
from shortcut_audit.core import b_position_only

TEST_FRAC = 0.30   # for the pooled audit only
MAX_FOLDS = 5


def load(path):
    df = pd.read_parquet(path, columns=["mutant", "protein_id", "annotation",
                                        "target_seq"])
    ok = df["mutant"].str.fullmatch(r"[A-Z]\d+[A-Z]")
    if not ok.all():
        print(f"  dropping {int((~ok).sum())} rows that are not single substitutions")
    df = df[ok].copy()
    df["pos"] = df["mutant"].str.extract(r"[A-Z](\d+)[A-Z]").astype(int)
    df["y"] = (df["annotation"] == "Pathogenic").astype(int)
    over = df["pos"] > df["target_seq"].str.len()
    if over.any():
        print(f"  dropping {int(over.sum())} rows whose position exceeds the sequence")
        df = df[~over].copy()
    return df.drop(columns=["target_seq"])


def gene_auc(y, p, seed):
    """Within-gene stratified k-fold; AUC per fold, then averaged.

    Averaging per-fold AUCs rather than pooling out-of-fold predictions is
    deliberate. Each fold fits its own model, so pooled predictions are not on
    a common scale; measured against shuffled labels, pooling is biased by
    -0.015 while this is biased by +0.005. See `bias` in the write-up.
    """
    k = min(MAX_FOLDS, int(y.sum()), int((1 - y).sum()))
    if k < 2:
        return None
    aucs = []
    folds = StratifiedKFold(k, shuffle=True, random_state=seed)
    for tr_i, te_i in folds.split(np.zeros(len(y)), y):
        tr = np.zeros(len(y), bool); tr[tr_i] = True
        te = np.zeros(len(y), bool); te[te_i] = True
        if len(set(y[tr])) < 2 or len(set(y[te])) < 2:
            continue
        s = b_position_only(y, tr, te, positions=p)
        if s is not None:
            aucs.append(roc_auc_score(y[te], s))
    return float(np.mean(aucs)) if aucs else None


def within_gene_position(df, seed, shuffle_labels=False):
    """Per-gene AUC of a baseline that knows only the residue index."""
    rng = np.random.default_rng(1000 + seed)
    out = {}
    for pid, sub in df.groupby("protein_id", sort=True):
        y = sub["y"].to_numpy()
        if shuffle_labels:
            y = y.copy()
            rng.shuffle(y)
        a = gene_auc(y, sub["pos"].to_numpy().astype(float), seed)
        if a is not None:
            out[pid] = a
    return pd.Series(out, name="position_auc")


def main():
    df = load(sys.argv[1])
    print(f"\n{len(df)} variants, {df['protein_id'].nunique()} proteins, "
          f"{df['y'].mean():.1%} pathogenic")

    rate = df.groupby("protein_id")["y"].mean()
    single = int(((rate == 0) | (rate == 1)).sum())
    print(f"proteins containing only one class: {single}")
    print(f"per-gene pathogenic rate: min={rate.min():.3f} max={rate.max():.3f} "
          f"sd={rate.std():.3f}")

    print("\n" + "=" * 70)
    print("1. GENE IDENTITY, POOLED vs PER GENE")
    print("=" * 70)
    split = np.random.default_rng(0).random(len(df)) < TEST_FRAC
    print(audit(df["y"].to_numpy(), split,
                groups=df["protein_id"].to_numpy(),
                positions=df["pos"].to_numpy(),
                n_bootstrap=200, random_state=0))
    print("\nScored per gene instead, the group feature takes one value inside")
    print("each gene, emits a constant, and its AUC is exactly 0.500.")

    print("\n" + "=" * 70)
    print("2. POSITION INSIDE THE GENE")
    print("=" * 70)
    runs = [within_gene_position(df, s) for s in range(5)]
    means = [r.mean() for r in runs]
    print(f"  mean per-gene AUC over 5 splits: {np.mean(means):.4f} "
          f"(sd {np.std(means):.4f}, {len(runs[0])} genes)")
    ctrl = [within_gene_position(df, 90 + s, shuffle_labels=True).mean()
            for s in range(5)]
    print(f"  labels shuffled within gene    : {np.mean(ctrl):.4f} "
          f"(sd {np.std(ctrl):.4f})   <- must be ~0.5")

    base = runs[0]
    size = df.groupby("protein_id").size().reindex(base.index)
    print(f"  variant-weighted mean          : {np.average(base, weights=size):.4f}")
    print(f"  genes scored                   : {len(base)} of "
          f"{df['protein_id'].nunique()}  ({int(size.sum())} variants, "
          f"{100 * size.sum() / len(df):.0f}%)")
    print("\n  by gene size:")
    for lo, hi in [(2, 10), (10, 20), (20, 50), (50, 150), (150, 10 ** 9)]:
        m = (size >= lo) & (size < hi)
        if m.sum():
            label = f"{lo}-{hi}" if hi < 10 ** 8 else f"{lo}+"
            print(f"    {label:<9} {int(m.sum()):4d} genes   mean AUC "
                  f"{base[m.values].mean():.3f}")

    if len(sys.argv) < 4:
        print("\n(section 3 skipped: pass the two published per-gene CSVs)")
        return

    print("\n" + "=" * 70)
    print("3. AGAINST PUBLISHED MODELS, ON MATCHED GENES")
    print("=" * 70)
    rows = []
    for tag, path in (("zero-shot", sys.argv[2]), ("supervised", sys.argv[3])):
        pub = pd.read_csv(path).set_index("RefSeq ID")
        common = base.index.intersection(pub.index)
        for model in pub.columns:
            v = pd.to_numeric(pub.loc[common, model], errors="coerce")
            keep = v.notna()
            if keep.sum() < 100:
                continue
            rows.append({
                "track": tag, "model": model, "genes": int(keep.sum()),
                "model": model,
                "model_auc": round(v[keep].mean(), 3),
                "position_auc": round(base.loc[common][keep].mean(), 3),
                "margin": round(v[keep].mean() - base.loc[common][keep].mean(), 3),
                "position_ties_or_wins_%":
                    round(100 * (base.loc[common][keep] >= v[keep]).mean(), 1)})
    tbl = pd.DataFrame(rows).sort_values(["track", "margin"])
    with pd.option_context("display.width", 200):
        print(tbl.to_string(index=False))


if __name__ == "__main__":
    main()

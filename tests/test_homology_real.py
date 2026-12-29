"""homology_1nn on real protein sequences.

The other baselines take integers and categories, so synthetic data exercises
them honestly. homology_1nn takes sequences, and the regime that matters for it
-- a family of close homologs differing by a handful of residues -- is exactly
the regime synthetic strings do not reproduce. This file uses 100 real NDM
beta-lactamase variants reconstructed from their published mutation lists.

Run directly:  python tests/test_homology_real.py
"""
import os, re, sys
import numpy as np

sys.path.insert(0, ".")
from shortcut_audit import audit
from shortcut_audit.core import b_homology_1nn, _kmers

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "data", "ndm_variants.tsv")
FAILED = []


def check(label, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILED.append(label)


def load_variants(path=FIXTURE):
    """Rebuild each variant's protein sequence from its mutation list."""
    ref, rows = None, []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            name, _, rest = line.partition("\t")
            if name == "@reference":
                ref = rest
            else:
                rows.append((name, rest))
    if ref is None:
        raise RuntimeError("fixture has no @reference line")

    names, seqs = [], []
    for name, muts in rows:
        subs, indels = [], []
        for tok in filter(None, (t.strip() for t in muts.split(";"))):
            (subs if re.fullmatch(r"[A-Z]\d+[A-Z]", tok) else indels).append(tok)
        chars = list(ref)
        for tok in subs:
            wt, pos, mt = tok[0], int(tok[1:-1]), tok[-1]
            if chars[pos - 1] != wt:
                raise RuntimeError(f"{name}: {tok} but reference has {chars[pos-1]}")
            chars[pos - 1] = mt
        seq = "".join(chars)
        for tok in indels:
            d = re.fullmatch(r"([A-Z])(\d+)del", tok)
            i = re.fullmatch(r"ins(\d+)_([A-Z]+)", tok)
            if d:
                pos = int(d.group(2))
                if seq[pos - 1] != d.group(1):
                    raise RuntimeError(f"{name}: {tok} does not match reference")
                seq = seq[:pos - 1] + seq[pos:]
            elif i:
                pos = int(i.group(1))
                seq = seq[:pos] + i.group(2) + seq[pos:]
            else:
                raise RuntimeError(f"{name}: cannot parse {tok!r}")
        names.append(name)
        seqs.append(seq)
    return ref, names, np.array(seqs, dtype=object)


print("\n=== Test 1: the fixture rebuilds into real sequences ===")
ref, names, S = load_variants()
# load_variants raises if any listed wild-type residue disagrees with the
# reference, so reaching this line is itself the check that numbering is right.
check("reference is NDM-1 length", len(ref) == 270, f"len={len(ref)}")
check("100 variants rebuilt", len(S) == 100, f"n={len(S)}")
check("NDM-1 is the reference itself", S[names.index("NDM-1")] == ref)
check("indels change length", len({len(x) for x in S}) == 3,
      f"lengths={sorted({len(x) for x in S})}")

print("\n=== Test 2: this really is the close-homolog regime ===")
K = [_kmers(s) for s in S]
jac = [len(K[a] & K[b]) / len(K[a] | K[b])
       for a in range(len(S)) for b in range(a + 1, len(S))]
med = float(np.median(jac))
check("median pairwise Jaccard > 0.9", med > 0.9, f"median={med:.4f}")
check("some pairs are identical", max(jac) == 1.0)

print("\n=== Test 3: nearest-neighbour ties are common, not rare ===")
# This is the condition that makes tie handling matter. If this ever drops to
# zero the fixture has stopped being representative, not the code improved.
tr = np.zeros(len(S), bool); tr[:70] = True
te = ~tr
tri = np.flatnonzero(tr)
tied_queries = 0
for j in np.flatnonzero(te):
    best, n_at_best = -1.0, 0
    for i in tri:
        u = len(K[j] | K[i])
        v = (len(K[j] & K[i]) / u) if u else 0.0
        if v > best + 1e-12:
            best, n_at_best = v, 1
        elif abs(v - best) <= 1e-12:
            n_at_best += 1
    tied_queries += n_at_best > 1
check("most-similar training sequence is often not unique",
      tied_queries > 0, f"{tied_queries}/{te.sum()} test rows have a tie")

print("\n=== Test 4: the score does not depend on input row order ===")
# Regression test. Taking the first maximum made the prediction depend on the
# order of the training rows, which moved AUROC by >0.15 on identical data.
order_stable = True
for seed in range(4):
    y = np.random.default_rng(seed).integers(0, 2, len(S))
    base = b_homology_1nn(y, tr, te, sequences=S)
    for t in range(4):
        perm = np.random.default_rng(900 + t).permutation(70)
        S2, y2 = S.copy(), y.copy()
        S2[:70], y2[:70] = S[:70][perm], y[:70][perm]
        if not np.allclose(base, b_homology_1nn(y2, tr, te, sequences=S2)):
            order_stable = False
check("predictions identical under 16 training-row permutations", order_stable)

print("\n=== Test 5: real signal is found, noise is not ===")
# A label written into the sequence must be recoverable from it.
y_sig = np.array([1 if s[153] == "L" else 0 for s in S])
p_sig = b_homology_1nn(y_sig, tr, te, sequences=S)
from sklearn.metrics import roc_auc_score
auc_sig = roc_auc_score(y_sig[te], p_sig)
check("residue-determined label is recovered", auc_sig > 0.9, f"auroc={auc_sig:.3f}")

# A label independent of sequence must not be. Averaging ties is what makes
# this land on chance instead of wandering with row order.
aucs = []
for seed in range(6):
    y_n = np.random.default_rng(seed).integers(0, 2, len(S))
    aucs.append(roc_auc_score(y_n[te], b_homology_1nn(y_n, tr, te, sequences=S)))
mean_noise = float(np.mean(aucs))
check("random labels sit at chance", abs(mean_noise - 0.5) < 0.1,
      f"mean auroc={mean_noise:.3f} over {len(aucs)} seeds")

print("\n=== Test 6: audit() reports the baseline end to end ===")
r = audit(y_sig, te, sequences=S, reported=0.97, n_bootstrap=200)
print(r)
d = r.to_dict()
bl = {b["name"]: b for b in d["baselines"]}
check("homology_1nn present", "homology_1nn" in bl)
check("homology_1nn was not skipped", not bl["homology_1nn"]["skipped"])
check("homology_1nn carries a score and a CI",
      bl["homology_1nn"]["score"] is not None and bl["homology_1nn"]["ci"] is not None,
      f"score={bl['homology_1nn']['score']}")
check("it is the named ceiling", d["ceiling_name"] == "homology_1nn",
      f"ceiling_name={d['ceiling_name']}")
check("ceiling is set", r.ceiling is not None, f"ceiling={r.ceiling}")
check("report is not void", r.void is None)

print("\n" + "=" * 60)
if FAILED:
    print("FAILURES:", FAILED)
    sys.exit(1)
print("all real-sequence homology tests passed")

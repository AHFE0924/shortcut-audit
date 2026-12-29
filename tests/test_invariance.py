"""Nothing the tool reports may depend on the order of the input rows.

A dataframe that has been sorted, grouped or shuffled upstream is the same
dataset. If the ceiling moves when the rows move, the verdict printed next to
it is not a property of the data and cannot be defended.

Two real defects were found this way and are regression-tested here:
  * homology_1nn took the first training sequence at the maximum Jaccard, and
    on close homologs that maximum is usually shared.
  * the one-hot fit summed gradients in row order, so lbfgs converged to
    bitwise-different coefficients and AUROC, a rank statistic, jumped.
  * the bootstrap resampled positions with a seeded rng, so the row sitting at
    each position -- and therefore the interval -- depended on the ordering.

Run directly:  python tests/test_invariance.py
"""
import sys
import numpy as np

sys.path.insert(0, ".")
from shortcut_audit import audit

FAILED = []


def check(label, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILED.append(label)


def make(n=600, seed=11, n_groups=12):
    rng = np.random.default_rng(seed)
    groups = rng.integers(0, n_groups, n).astype(str)
    pos = rng.integers(1, 400, n)
    y = (rng.random(n) < (groups.astype(int) / (n_groups + 2))).astype(int)
    split = rng.random(n) < 0.3
    seqs = np.array(["".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), 60))
                     for _ in range(n)], dtype=object)
    return y, split, groups, pos, seqs


def fields(rep):
    """Every number and label the tool puts in front of a reader."""
    d = rep.to_dict()
    out = {k: d[k] for k in ("void", "ceiling", "ceiling_name", "margin",
                             "verdict", "group_overlap", "n_train", "n_test")}
    for b in d["baselines"]:
        out[b["name"] + ".score"] = b["score"]
        out[b["name"] + ".ci"] = b["ci"]
        out[b["name"] + ".disjoint"] = b["disjoint_score"]
        out[b["name"] + ".skipped"] = b["skipped"]
    return out


def same(a, b, tol=0.0):
    if type(a) is not type(b):
        if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
            return False
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(same(x, yy, tol) for x, yy in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= tol
    return a == b


def permutation_report(label, kwargs_for, n_perm=6, n=600, seed=11):
    """Run audit() on the data, then on permutations of it, and diff."""
    print(f"\n=== {label} ===")
    y, split, groups, pos, seqs = make(n=n, seed=seed)
    idx0 = np.arange(n)
    base = fields(audit(**kwargs_for(y, split, groups, pos, seqs, idx0)))

    moved = {}
    for t in range(n_perm):
        idx = np.random.default_rng(500 + t).permutation(n)
        got = fields(audit(**kwargs_for(y, split, groups, pos, seqs, idx)))
        for k, v in base.items():
            if not same(v, got[k]):
                moved.setdefault(k, []).append((v, got[k]))
    check(f"every reported field identical across {n_perm} permutations",
          not moved,
          "" if not moved else f"moved: {sorted(moved)}")
    for k, v in sorted(moved.items())[:4]:
        print(f"      {k}: {v[0][0]} -> {v[0][1]}")
    return base


# ---------------------------------------------------------------- all features
permutation_report(
    "Test 1: every baseline active (groups, positions, sequences)",
    lambda y, sp, g, p, s, i: dict(y=y[i], split=sp[i], groups=g[i],
                                   positions=p[i], sequences=s[i],
                                   reported=0.90, n_bootstrap=400))

# ------------------------------------------------- one feature kind at a time,
# so a failure names the baseline rather than the whole report
permutation_report(
    "Test 2: groups only",
    lambda y, sp, g, p, s, i: dict(y=y[i], split=sp[i], groups=g[i],
                                   reported=0.90, n_bootstrap=400))

permutation_report(
    "Test 3: positions only",
    lambda y, sp, g, p, s, i: dict(y=y[i], split=sp[i], positions=p[i],
                                   reported=0.90, n_bootstrap=400))

permutation_report(
    "Test 4: sequences only",
    lambda y, sp, g, p, s, i: dict(y=y[i], split=sp[i], sequences=s[i],
                                   reported=0.90, n_bootstrap=400))

# ------------------------------------------- few, uneven groups: the regime
# where regularisation shrinks small categories unequally
permutation_report(
    "Test 5: few uneven groups",
    lambda y, sp, g, p, s, i: dict(y=y[i], split=sp[i], groups=g[i],
                                   positions=p[i], reported=0.90,
                                   n_bootstrap=400),
    n=240, seed=3)

# --------------------------------------------------- the bootstrap on its own
print("\n=== Test 6: the interval is reproducible for a fixed seed ===")
y, split, groups, pos, seqs = make()
a = audit(y, split, groups=groups, positions=pos, reported=0.9,
          n_bootstrap=400, random_state=0)
b = audit(y, split, groups=groups, positions=pos, reported=0.9,
          n_bootstrap=400, random_state=0)
check("same seed, same interval", fields(a) == fields(b))
c = audit(y, split, groups=groups, positions=pos, reported=0.9,
          n_bootstrap=400, random_state=1)
check("a different seed does move the interval (the test can detect change)",
      fields(a)["group_identity.ci"] != fields(c)["group_identity.ci"])

print("\n" + "=" * 60)
if FAILED:
    print("FAILURES:", FAILED)
    sys.exit(1)
print("all invariance tests passed")

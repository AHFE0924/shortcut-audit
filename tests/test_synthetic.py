"""Synthetic cases with known answers (SPEC.md section 6)."""
import sys, numpy as np
sys.path.insert(0, ".")
from shortcut_audit import audit

rng = np.random.default_rng(7)
FAILED = []


def check(label, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))
    if not cond:
        FAILED.append(label)


# ---------------------------------------------------- 1: pure noise, random split
print("\n=== Test 1: pure noise, random split -> everything at chance ===")
n = 2000
y = rng.integers(0, 2, n)
groups = rng.integers(0, 50, n).astype(str)
pos = rng.integers(1, 400, n)
split = rng.random(n) < 0.3
r = audit(y, split, groups=groups, positions=pos, reported=0.52, n_bootstrap=300)
print(r)
check("ceiling near chance", abs(r.ceiling - 0.5) < 0.08, f"ceiling={r.ceiling:.3f}")
check("verdict is looks_sound", r.verdict == "looks_sound", f"verdict={r.verdict}")

# ------------------------------------- 2: label determined by group, random split
print("\n=== Test 2: label == group property, random split -> leakage ===")
n, ng = 2000, 40
gid = rng.integers(0, ng, n)
gpos = rng.permutation(ng) < (ng // 2)       # half the groups are all-positive
y = gpos[gid].astype(int)
groups = gid.astype(str)
split = rng.random(n) < 0.3
r2 = audit(y, split, groups=groups, reported=0.99, n_bootstrap=300)
print(r2)
gi = next(b for b in r2.baselines if b.name == "group_identity")
check("group_identity near perfect", gi.score > 0.95, f"score={gi.score:.3f}")
check("disjoint score marked mechanical, not evidence", gi.disjoint_mechanical)
check("verdict is shortcut_dominates", r2.verdict == "shortcut_dominates", f"verdict={r2.verdict}")
check("train/test share groups", r2.group_overlap is not None and r2.group_overlap > 0.9,
      f"overlap={r2.group_overlap}")

# --------------------- 3: label from a feature independent of group -> MUST NOT FLAG
print("\n=== Test 3: real signal, group uninformative -> must NOT flag ===")
n = 2000
feat = rng.normal(size=n)
y = (feat > 0).astype(int)
groups = rng.integers(0, 50, n).astype(str)   # independent of y
pos = rng.integers(1, 400, n)
split = rng.random(n) < 0.3
r3 = audit(y, split, groups=groups, positions=pos, reported=0.97, n_bootstrap=300)
print(r3)
check("ceiling near chance", abs(r3.ceiling - 0.5) < 0.08, f"ceiling={r3.ceiling:.3f}")
check("margin large and positive", r3.margin > 0.35, f"margin={r3.margin:+.3f}")
check("verdict is looks_sound", r3.verdict == "looks_sound", f"verdict={r3.verdict}")

# ------------------------------------------------- 4: degenerate split -> VOID
print("\n=== Test 4: single-class test set -> REPORT VOID ===")
n = 400
y = np.concatenate([np.zeros(200, int), np.ones(200, int)])
split = np.concatenate([np.zeros(200, bool), np.ones(200, bool)])  # test = all ones
r4 = audit(y, split, groups=rng.integers(0, 10, n).astype(str), n_bootstrap=0)
print(r4)
check("report is void", r4.void is not None, f"void={r4.void!r}")
check("no ceiling shown", r4.ceiling is None)

print("\n=== Test 5: all rows on one side -> VOID ===")
r5 = audit(np.array([0, 1, 0, 1]), np.array([False] * 4), n_bootstrap=0)
check("report is void", r5.void is not None, f"void={r5.void!r}")

print("\n" + "=" * 60)
if FAILED:
    print("FAILURES:", FAILED); sys.exit(1)
print("all synthetic tests passed")

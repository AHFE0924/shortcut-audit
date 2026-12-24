"""Real case: the WHO Group 3 mutation-supply dataset (SPEC.md section 6).

Known answer from the standalone analysis in ../tb-forecast-audit:
pooled AUROC of the supply feature is 0.505 and the hypothesis is dead, while
79% of the 121 positives sit in just two genes (katG, Rv0678). A correct audit
must therefore show a high group shortcut against a reported 0.505 -- i.e. a
strongly negative informative margin.
"""
import sys, json, re, numpy as np
sys.path.insert(0, ".")
from sklearn.metrics import roc_auc_score
from shortcut_audit import audit

recs = json.load(open(sys.argv[1]))
y = np.array([r["y"] for r in recs])
genes = np.array([r["gene"] for r in recs], dtype=object)
supply = np.array([r["supply"] for r in recs], dtype=float)
POS = re.compile(r"_p\.[A-Z][a-z]{2}(\d+)")
pos = np.array([int(m.group(1)) if (m := POS.search(r["var"])) else 0 for r in recs])

print(f"n={len(y)}  positives={y.sum()}  genes={len(set(genes))}")
top = sorted({g: int(y[genes == g].sum()) for g in set(genes)}.items(),
             key=lambda kv: -kv[1])[:4]
print("positives by gene:", top,
      f"-> top2 = {100*sum(v for _, v in top[:2])/y.sum():.0f}% of positives")

rng = np.random.default_rng(0)
split = rng.random(len(y)) < 0.25
reported = roc_auc_score(y[split], supply[split])
print(f"\nthe supply feature on this test split: {reported:.3f}")

r = audit(y, split, groups=genes, positions=pos,
          reported=reported, n_bootstrap=500, random_state=0)
print()
print(r)

# ---- what a correct audit must say here
fails = []
gi = next(b for b in r.baselines if b.name == "group_identity")
if gi.score is None or gi.score < 0.60:
    fails.append(f"group shortcut should be well above chance, got {gi.score}")
if r.margin is None or r.margin > -0.05:
    fails.append(f"margin should be clearly negative, got {r.margin}")
if r.verdict != "shortcut_dominates":
    fails.append(f"verdict should flag the shortcut, got {r.verdict}")
if r.group_overlap is None or r.group_overlap < 0.99:
    fails.append(f"a random split shares every gene; got {r.group_overlap}")

print()
for f in fails:
    print("  [FAIL]", f)
if not fails:
    print("  [PASS] the audit reproduces the published conclusion:")
    print("         the gene explains more than the feature does.")
sys.exit(1 if fails else 0)

# shortcut-audit — specification v1

*Working name; rename freely.*

**One sentence.** Given a dataset and the split you actually used, report how much
of your reported performance is reachable without using your features.

**The output that is the product:**

```
Shortcut ceiling   0.921   (group_identity)
Reported           0.958
Informative margin 0.037
Split sensitivity  0.921 -> 0.508 under a group-disjoint split  (Δ 0.413)
```

The last line is the leakage. If a shortcut scores 0.92 under your split and 0.51
under a group-disjoint split, your split is doing the work, not your model.

---

## 1. Why this layer is empty

| Exists | What it does | Why it is not this |
|---|---|---|
| REFORMS (Kapoor et al., Sci Adv 2024) | 32-item human checklist, 8 modules | Asks whether you considered leakage; produces no number. A 2026 analysis found such checklists did not stop leaked results propagating. |
| Static leakage analysis (arXiv 2026) | Catches overlap / multi-test / preprocessing leakage in **code** | Reads your code, not your data. Cannot tell you what your number means. |
| GraphPart (Teufel et al., NARGAB 2023) | **Prevents** homology leakage by partitioning sequences | Preventive and prospective; covers sequence similarity only. Would not catch gene-identity concentration, which is not a similarity effect. |

The gap: a **diagnostic**, **data-level**, **empirical** check on a split that
already exists.

Motivating evidence: leakage has been documented in 294 papers across 17 fields
(Kapoor & Narayanan, Patterns 2023), 648 across 30 in a 2026 follow-up. In
biology specifically, a 2026 preprint reports that 0.92 of a 0.96 AUROC on a
ClinVar missense benchmark is reachable **without looking at the variant at all**
— gene identity alone.

---

## 2. API

```python
from shortcut_audit import audit

report = audit(
    y,                       # (n,) binary labels
    split,                   # (n,) bool or {"train","test"}; the split you USED
    groups=None,             # (n,) gene / protein / family id
    positions=None,          # (n,) int, residue or nucleotide index
    sequences=None,          # (n,) str, for homology baselines
    reported=None,           # your model's score on this split, if you have it
    metric="auroc",          # or a callable (y_true, y_score) -> float
    n_bootstrap=1000,
    random_state=0,
)
print(report)                # the block shown above
report.to_dict()             # machine-readable
report.to_markdown()         # for a README or a paper
```

CLI:

```bash
shortcut-audit data.csv --label y --split split --group gene \
    --position pos --sequence seq --reported 0.958
```

Every argument except `y` and `split` is optional. Each baseline that lacks its
input is skipped and reported as `skipped (needs <input>)` — never silently
dropped.

---

## 3. The five baselines

Each fits on train only and scores on test, under the user's own split, using the
user's metric. Each exists because a specific published failure needed it.

| # | Name | Uses | Fits | Catches |
|---|---|---|---|---|
| B1 | `group_identity` | `groups` | one-hot(group) -> logistic regression | Gene/protein identity standing in for variant effect. The ClinVar 0.92 case. |
| B2 | `group_prevalence` | `groups` | no fitting: predict each group's train base rate | Label concentration within groups. Cheaper than B1 and often nearly as strong, which is itself diagnostic. |
| B3 | `homology_1nn` | `sequences` | label of nearest train sequence by identity | Train/test homology. The failure GraphPart prevents; this measures it where it was not prevented. |
| B4 | `position_only` | `positions` | position index -> logistic regression (or binned) | Positional hotspots; a model that has learned "residues 40–60 matter" and nothing else. |
| B5 | `label_prior` | — | global train base rate | Sanity floor. Must score ≈0.5 AUROC. If it does not, the metric or split is mis-specified and the whole report is void. |

**Shortcut ceiling** = max over non-skipped baselines.
**Informative margin** = `reported − ceiling`, reported only if `reported` is given.

### B5 is a hard gate
If `label_prior` deviates from chance by more than the bootstrap CI, the tool
prints `REPORT VOID` and refuses to show a ceiling. A broken harness must not
produce a reassuring number.

---

## 4. Split sensitivity — the sharpest output

For every baseline, score it twice:

1. under the **user's split**, as given;
2. under a **group-disjoint split** of the same data, same test fraction, groups
   assigned whole to one side (requires `groups`).

Report both and the delta.

Interpretation, printed verbatim by the tool:

- **Large delta** — the split is doing the work. A random split let the shortcut
  memorise groups. This is leakage.
- **Small delta, high ceiling** — not a split problem. The task itself is largely
  predictable from the group; your features have little room regardless.
- **Small delta, low ceiling** — the benchmark looks sound on these shortcuts.

The third is the only outcome that licenses trusting the headline number, and the
tool says so.

---

## 5. What v1 must NOT do

Scope creep is the main way this dies. Explicitly out:

- regression targets (classification only)
- multi-class (binary only)
- running or training the user's model
- recommending a fix
- any plot
- reading model checkpoints or code
- any dependency beyond `numpy`, `scikit-learn`, and optionally `biopython`
  (sequence identity only, and only for B3)

Hard target: `pip install shortcut-audit` and one command, under 800 lines.

---

## 6. Test cases

Real cases with known answers, so correctness is checkable rather than asserted.

### From the TB work in `../tb-forecast-audit`

| Case | Inputs | Expected |
|---|---|---|
| **Mutation-supply null** | 13,790 WHO Group 3 missense variants, `groups`=gene, supply score as the model | B1 high (katG and Rv0678 hold 79% of positives), reported 0.505, **margin strongly negative**. The tool should say the features add nothing, which is the published conclusion. |
| **Within-gene stratification** | same data, group-disjoint split | Pooled 0.505 vs within-gene 0.554 should appear as a small split-sensitivity delta with a high ceiling — case 2 above, correctly classified. |

### External validation target

| Case | Source | Expected |
|---|---|---|
| **ClinVar gene identity** | bioRxiv 2026.08.21.746180 | B1 ≈ 0.92 against a reported ≈ 0.96, margin ≈ 0.04. Reproducing a third party's published number is the strongest correctness evidence available. |

### Synthetic unit tests

1. Pure noise features, random split → every baseline ≈0.5, margin ≈ 0.
2. Label perfectly determined by group, random split → B1 ≈ 1.0, group-disjoint ≈ 0.5, delta ≈ 0.5.
3. Label determined by a feature independent of group → ceiling ≈ 0.5, margin large and positive. Must not flag a sound benchmark.
4. Deliberately skewed `label_prior` → `REPORT VOID`.

Test 3 matters most: a tool that cries leakage on everything is worse than none.

---

## 7. Build order

1. B5 + the void gate + the report object. (Nothing is trustworthy without it.)
2. B2, then B1. These two cover the documented biology failures and need no sequences.
3. Split sensitivity. This is the feature people will actually cite.
4. Synthetic tests 1–4.
5. The TB mutation-supply case end to end.
6. B4, then B3. B3 last: sequence identity is the only part needing a real dependency.
7. CLI, README, PyPI.

Steps 1–5 are a working tool. Ship there and stop; 6–7 are additive.

---

## 8. README framing

Lead with the ClinVar number, not with the method. "0.92 of a 0.96 AUROC was
reachable without looking at the variant. This tool is one command that would have
told you." Cite REFORMS, GraphPart and the static-analysis paper by name as the
adjacent layers, and say plainly what this does that they do not. Being precise
about what already exists is what makes the claim credible.

---

## 9. Correction, found by the real test case (2026-12-24)

**Section 4 of this spec was wrong, and the TB case caught it.**

The spec treated "split sensitivity" as the sharpest output: score each shortcut
under the user's split and again under a group-disjoint split, and read the delta
as leakage. For the two group-keyed baselines that delta is **vacuous**. A one-hot
model given a category it never saw in training emits a constant, so its score
under a group-disjoint split is chance *by construction* — never a measurement.
The original three-way verdict therefore collapsed: `split_leakage` fired for any
group-predictable dataset, because the delta was mechanically large. On the real
TB data it returned SPLIT LEAKAGE, when the gene concentration there is biology
(resistance really does cluster in katG), not a split artifact.

Two changes:

1. **A mechanical disjoint score is printed as `n/a`, not as a number.** Split
   sensitivity is still reported for `position_only` and `homology_1nn`, which are
   not keyed on the group and where the comparison is real.
2. **The leakage condition is measured directly instead:** the fraction of test
   rows whose group also appears in train. 100% is a random split, 0% is
   group-disjoint. That is an observation, not an inference.

The verdict is now two-valued — `looks_sound` or `shortcut_dominates` — and
`shortcut_dominates` explicitly **refuses to judge**:

> Whether that is a defect depends on your claim: if you are claiming the model
> reads the individual example, this is a confound; if the group really is the
> answer, it is the task. The tool cannot tell these apart — you can.

The three-case taxonomy in section 4 read well in prose and did not survive
contact with data. Same measurement, opposite meaning, depending on a claim the
tool cannot see. Reporting and stopping is the honest design.

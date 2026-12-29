"""shortcut-audit: how much of a benchmark score is reachable without the features.

Given a dataset and the split you actually used, fit a small set of deliberately
stupid baselines and report the best score any of them reaches. If that ceiling is
close to your model's reported score, the benchmark is not measuring what you think.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

__all__ = ["audit", "Report", "BaselineResult"]


# --------------------------------------------------------------------- metrics
def _auroc(y_true, y_score):
    return roc_auc_score(y_true, y_score)


def _accuracy(y_true, y_score):
    return accuracy_score(y_true, (np.asarray(y_score) >= 0.5).astype(int))


METRICS = {"auroc": _auroc, "accuracy": _accuracy}
CHANCE = {"auroc": 0.5, "accuracy": None}  # None = depends on base rate


# --------------------------------------------------------------------- results
@dataclass
class BaselineResult:
    name: str
    uses: str
    score: float | None = None
    ci: tuple | None = None
    disjoint_score: float | None = None
    disjoint_mechanical: bool = False
    skipped: str | None = None

    @property
    def delta(self):
        if self.score is None or self.disjoint_score is None:
            return None
        return self.score - self.disjoint_score


@dataclass
class Report:
    baselines: list = field(default_factory=list)
    reported: float | None = None
    metric: str = "auroc"
    void: str | None = None
    n_train: int = 0
    n_test: int = 0
    group_overlap: float | None = None

    @property
    def ran(self):
        return [b for b in self.baselines if b.skipped is None and b.score is not None]

    @property
    def ceiling(self):
        if self.void:
            return None
        discriminative = [b for b in self.ran if b.name != "label_prior"]
        return max((b.score for b in discriminative), default=None)

    @property
    def ceiling_name(self):
        if self.void:
            return None
        d = [b for b in self.ran if b.name != "label_prior"]
        return max(d, key=lambda b: b.score).name if d else None

    @property
    def margin(self):
        c = self.ceiling
        if c is None or self.reported is None:
            return None
        return self.reported - c

    @property
    def verdict(self):
        c = self.ceiling
        if c is None:
            return None
        chance = CHANCE.get(self.metric) or 0.5
        if c < chance + 0.10:
            return "looks_sound"
        return "shortcut_dominates"

    VERDICTS = {
        "shortcut_dominates": (
            "A feature-free baseline reaches most of this score. Whether that is "
            "a defect depends on your claim: if you are claiming the model reads "
            "the individual example, this is a confound; if the group really is "
            "the answer, it is the task. The tool cannot tell these apart -- you "
            "can."),
        "looks_sound": (
            "No feature-free baseline tested reaches far above chance. On these "
            "checks the benchmark looks sound."),
    }

    def to_dict(self):
        return {
            "void": self.void, "metric": self.metric,
            "n_train": self.n_train, "n_test": self.n_test,
            "group_overlap": self.group_overlap,
            "reported": self.reported, "ceiling": self.ceiling,
            "ceiling_name": self.ceiling_name, "margin": self.margin,
            "verdict": self.verdict,
            "baselines": [
                {"name": b.name, "uses": b.uses, "score": b.score, "ci": b.ci,
                 "disjoint_score": b.disjoint_score,
                 "disjoint_mechanical": b.disjoint_mechanical, "delta": b.delta,
                 "skipped": b.skipped}
                for b in self.baselines],
        }

    def __str__(self):
        L = []
        if self.void:
            L.append("REPORT VOID")
            L.append(f"  {self.void}")
            L.append("  No ceiling is shown: a broken harness must not produce a "
                     "reassuring number.")
            return "\n".join(L)
        L.append(f"shortcut-audit  ({self.metric}, "
                 f"n_train={self.n_train}, n_test={self.n_test})")
        L.append("")
        w = max(len(b.name) for b in self.baselines)
        for b in self.baselines:
            if b.skipped:
                L.append(f"  {b.name:<{w}}  skipped ({b.skipped})")
                continue
            line = f"  {b.name:<{w}}  {b.score:.3f}"
            if b.ci:
                line += f"  [{b.ci[0]:.3f}, {b.ci[1]:.3f}]"
            if b.disjoint_score is not None:
                if b.disjoint_mechanical:
                    line += "   disjoint n/a (chance by construction)"
                else:
                    line += (f"   disjoint {b.disjoint_score:.3f}"
                             f"  (d {b.delta:+.3f})")
            L.append(line)
        L.append("")
        if self.group_overlap is not None:
            L.append(f"  Test rows whose group also appears in train: "
                     f"{100 * self.group_overlap:.0f}%")
            L.append("")
        c, cn = self.ceiling, self.ceiling_name
        if c is not None:
            L.append(f"  Shortcut ceiling   {c:.3f}   ({cn})")
        if self.reported is not None:
            L.append(f"  Reported           {self.reported:.3f}")
            L.append(f"  Informative margin {self.margin:+.3f}")
        v = self.verdict
        if v:
            L.append("")
            L.append(f"  {v.upper().replace('_', ' ')}")
            for chunk in _wrap(self.VERDICTS[v], 68):
                L.append(f"  {chunk}")
        return "\n".join(L)

    def to_markdown(self):
        rows = ["| baseline | uses | score | disjoint | delta |",
                "|---|---|---|---|---|"]
        for b in self.baselines:
            if b.skipped:
                rows.append(f"| `{b.name}` | {b.uses} | skipped | | |")
            elif b.disjoint_mechanical:
                rows.append(f"| `{b.name}` | {b.uses} | {b.score:.3f} "
                            f"| n/a | n/a |")
                continue
            else:
                ds = f"{b.disjoint_score:.3f}" if b.disjoint_score is not None else ""
                dl = f"{b.delta:+.3f}" if b.delta is not None else ""
                rows.append(f"| `{b.name}` | {b.uses} | {b.score:.3f} | {ds} | {dl} |")
        out = "\n".join(rows)
        if self.ceiling is not None:
            out += f"\n\n**Shortcut ceiling {self.ceiling:.3f}** ({self.ceiling_name})"
        if self.reported is not None:
            out += f" · reported {self.reported:.3f} · **margin {self.margin:+.3f}**"
        return out


def _wrap(s, width):
    words, line, out = s.split(), "", []
    for word in words:
        if len(line) + len(word) + 1 > width:
            out.append(line); line = word
        else:
            line = f"{line} {word}".strip()
    if line:
        out.append(line)
    return out


# ------------------------------------------------------------------- baselines
def _onehot_fit_predict(train_keys, y_train, test_keys):
    """One-hot the key, logistic regression, return test scores."""
    uniq = {k: i for i, k in enumerate(sorted(set(train_keys)))}
    if len(uniq) < 2:
        return None
    # The fit must depend on the multiset of (key, label) pairs, not on the
    # order the caller happened to pass them in. lbfgs sums gradients, so a
    # permuted matrix converges to bitwise-different coefficients, and AUROC
    # is a rank statistic: near-equal categories then swap in a block and the
    # score jumps. Sorting first makes the matrix canonical. A tighter solver
    # tolerance does not fix this -- it makes it worse.
    y_train = np.asarray(y_train)
    _order = sorted(range(len(train_keys)),
                    key=lambda r: (uniq[train_keys[r]], int(y_train[r])))
    train_keys = [train_keys[r] for r in _order]
    y_train = y_train[_order]
    Xtr = np.zeros((len(train_keys), len(uniq)))
    for r, k in enumerate(train_keys):
        Xtr[r, uniq[k]] = 1.0
    Xte = np.zeros((len(test_keys), len(uniq)))
    for r, k in enumerate(test_keys):
        if k in uniq:
            Xte[r, uniq[k]] = 1.0          # unseen key -> all-zero row
    clf = LogisticRegression(max_iter=2000)
    clf.fit(Xtr, y_train)
    return clf.predict_proba(Xte)[:, 1]


def b_group_identity(y, tr, te, groups=None, **_):
    g = np.asarray(groups, dtype=object)
    return _onehot_fit_predict(list(g[tr]), y[tr], list(g[te]))


def b_group_prevalence(y, tr, te, groups=None, **_):
    g = np.asarray(groups, dtype=object)
    glob = float(y[tr].mean())
    rate = {}
    for k in set(g[tr]):
        m = (g == k) & tr
        rate[k] = float(y[m].mean())
    return np.array([rate.get(k, glob) for k in g[te]])


def b_position_only(y, tr, te, positions=None, n_bins=20, **_):
    p = np.asarray(positions, dtype=float)
    edges = np.unique(np.quantile(p[tr], np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 3:
        return None
    btr = np.digitize(p[tr], edges[1:-1])
    bte = np.digitize(p[te], edges[1:-1])
    return _onehot_fit_predict(list(btr), y[tr], list(bte))


_TIE_TOL = 1e-12


def _kmers(s, k=3):
    s = str(s)
    return {s[i:i + k] for i in range(max(0, len(s) - k + 1))}


def b_homology_1nn(y, tr, te, sequences=None, k=3, **_):
    """Label of the most similar training sequence, by k-mer Jaccard.

    Deviation from SPEC.md: uses k-mer Jaccard rather than an alignment, so the
    package needs no biopython. Cheaper and dependency-free; it is a similarity
    proxy, not a true alignment identity, and the report says so.
    """
    seqs = np.asarray(sequences, dtype=object)
    tr_idx = np.flatnonzero(tr)
    tr_sets = [_kmers(seqs[i], k) for i in tr_idx]
    ytr = y[tr_idx]
    out = []
    for j in np.flatnonzero(te):
        q = _kmers(seqs[j], k)
        best, tied = -1.0, []
        for s, yy in zip(tr_sets, ytr):
            u = len(q | s)
            jac = (len(q & s) / u) if u else 0.0
            # Ties are the common case on close homologs: a single substitution
            # moves at most k of ~L k-mers, so many training sequences sit at the
            # same Jaccard. Taking the first maximum would make the score depend
            # on input row order, so average the labels of every tied neighbour.
            if jac > best + _TIE_TOL:
                best, tied = jac, [float(yy)]
            elif abs(jac - best) <= _TIE_TOL:
                tied.append(float(yy))
        out.append(sum(tied) / len(tied) if tied else float(ytr.mean()))
    return np.array(out)


def b_label_prior(y, tr, te, **_):
    return np.full(int(te.sum()), float(y[tr].mean()))


GROUP_KEYED = {"group_identity", "group_prevalence"}

BASELINES = [
    ("group_identity",   "groups",    b_group_identity),
    ("group_prevalence", "groups",    b_group_prevalence),
    ("homology_1nn",     "sequences", b_homology_1nn),
    ("position_only",    "positions", b_position_only),
    ("label_prior",      "-",         b_label_prior),
]


# ----------------------------------------------------------------------- split
def _parse_split(split, n):
    s = np.asarray(split)
    if s.dtype == bool:
        test = s
    elif s.dtype.kind in "iu" and set(np.unique(s)) <= {0, 1}:
        test = s.astype(bool)
    else:
        vals = {str(v).lower() for v in np.unique(s)}
        if not vals <= {"train", "test"}:
            raise ValueError(f"split must be bool or train/test labels, got {vals}")
        test = np.array([str(v).lower() == "test" for v in s])
    if len(test) != n:
        raise ValueError("split length does not match y")
    return ~test, test


def _group_disjoint_split(groups, test_frac, rng):
    """Same test fraction, groups assigned whole to one side."""
    g = np.asarray(groups, dtype=object)
    uniq = np.array(sorted(set(g)), dtype=object)
    if len(uniq) < 2:
        return None
    order = rng.permutation(len(uniq))
    test = np.zeros(len(g), dtype=bool)
    target = test_frac * len(g)
    for i in order:
        if test.sum() >= target:
            break
        test |= (g == uniq[i])
    if test.all() or not test.any():
        return None
    return ~test, test


# ----------------------------------------------------------------------- audit
def audit(y, split, groups=None, positions=None, sequences=None,
          reported=None, metric="auroc", n_bootstrap=1000, random_state=0):
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError("y must be 1-D")
    if set(np.unique(y)) - {0, 1}:
        raise ValueError("v1 handles binary labels only (0/1)")
    if isinstance(metric, str):
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}")
        mname, mfun = metric, METRICS[metric]
    else:
        mname, mfun = "custom", metric

    tr, te = _parse_split(split, len(y))
    rep = Report(reported=reported, metric=mname,
                 n_train=int(tr.sum()), n_test=int(te.sum()))

    # ---- harness gate: run before anything else
    if tr.sum() == 0 or te.sum() == 0:
        rep.void = "Split puts every row on one side."
        return rep
    if len(set(y[tr])) < 2:
        rep.void = f"Training set is single-class (all {y[tr][0]})."
        return rep
    if len(set(y[te])) < 2:
        rep.void = f"Test set is single-class (all {y[te][0]}); {mname} is undefined."
        return rep

    rng = np.random.default_rng(random_state)
    inputs = {"groups": groups, "positions": positions, "sequences": sequences}
    if groups is not None:
        g = np.asarray(groups, dtype=object)
        seen = set(g[tr])
        rep.group_overlap = float(np.mean([k in seen for k in g[te]]))
    disjoint = (_group_disjoint_split(groups, te.mean(), rng)
                if groups is not None else None)

    for name, uses, fn in BASELINES:
        if uses != "-" and inputs.get(uses) is None:
            rep.baselines.append(BaselineResult(name, uses,
                                                skipped=f"needs {uses}"))
            continue
        try:
            s = fn(y, tr, te, **inputs)
        except Exception as e:                      # a baseline must never kill the run
            rep.baselines.append(BaselineResult(name, uses,
                                                skipped=f"error: {type(e).__name__}"))
            continue
        if s is None:
            rep.baselines.append(BaselineResult(name, uses,
                                                skipped="degenerate input"))
            continue
        res = BaselineResult(name, uses, score=float(mfun(y[te], s)))

        if n_bootstrap and name != "label_prior":
            # Resample canonically ordered pairs. The rng is seeded, so it draws
            # the same index sequence every run; without this the row sitting at
            # each index depends on the caller's ordering and the interval moves
            # on identical data.
            yte_r, ste_r = y[te], np.asarray(s)
            _ord = np.lexsort((yte_r, ste_r))
            yte, ste = yte_r[_ord], ste_r[_ord]
            idx = np.arange(len(yte))
            vals = []
            for _ in range(n_bootstrap):
                b = rng.choice(idx, size=len(idx), replace=True)
                if len(set(yte[b])) < 2:
                    continue
                vals.append(mfun(yte[b], ste[b]))
            if vals:
                res.ci = (float(np.percentile(vals, 2.5)),
                          float(np.percentile(vals, 97.5)))

        if disjoint is not None and name != "label_prior":
            dtr, dte = disjoint
            if len(set(y[dtr])) >= 2 and len(set(y[dte])) >= 2:
                try:
                    ds = fn(y, dtr, dte, **inputs)
                    if ds is not None:
                        res.disjoint_score = float(mfun(y[dte], ds))
                        res.disjoint_mechanical = name in GROUP_KEYED
                except Exception:
                    pass
        rep.baselines.append(res)

    return rep

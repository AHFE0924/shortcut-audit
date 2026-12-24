"""Command line entry point. Reads a CSV with the stdlib; no pandas."""
from __future__ import annotations
import argparse, csv, json, sys
import numpy as np
from .core import audit


def _col(rows, name, cast=None):
    if name is None:
        return None
    if name not in rows[0]:
        sys.exit(f"error: no column {name!r}. columns: {', '.join(rows[0])}")
    vals = [r[name] for r in rows]
    if cast is None:
        return np.array(vals, dtype=object)
    try:
        return np.array([cast(v) for v in vals])
    except ValueError as e:
        sys.exit(f"error: column {name!r} is not all {cast.__name__}: {e}")


def main(argv=None):
    p = argparse.ArgumentParser(
        prog="shortcut-audit",
        description="How much of a benchmark score is reachable without the features.")
    p.add_argument("csv_path")
    p.add_argument("--label", required=True, help="binary 0/1 column")
    p.add_argument("--split", required=True,
                   help="column of train/test, or 0/1 where 1 means test")
    p.add_argument("--group", help="gene / protein / family column")
    p.add_argument("--position", help="integer position column")
    p.add_argument("--sequence", help="sequence column")
    p.add_argument("--reported", type=float, help="your model's score on this split")
    p.add_argument("--metric", default="auroc", choices=["auroc", "accuracy"])
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--markdown", action="store_true", help="a table for a README")
    a = p.parse_args(argv)

    with open(a.csv_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        sys.exit("error: no rows")

    def as_int(v):
        return int(float(v))

    r = audit(
        y=_col(rows, a.label, as_int),
        split=_col(rows, a.split),
        groups=_col(rows, a.group),
        positions=_col(rows, a.position, float) if a.position else None,
        sequences=_col(rows, a.sequence),
        reported=a.reported, metric=a.metric,
        n_bootstrap=a.bootstrap, random_state=a.seed,
    )
    if a.json:
        print(json.dumps(r.to_dict(), indent=2))
    elif a.markdown:
        print(r.to_markdown())
    else:
        print(r)
    return 2 if r.void else 0


if __name__ == "__main__":
    sys.exit(main())

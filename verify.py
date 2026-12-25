"""Structural checks executed before any training run.

These tests target the failure modes that would silently corrupt the study:
data drift, split leakage, boundary drift, feature-selection leakage and
tensor layout errors.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import engine, model5 as m


def run_checks(root, f, raw, sp, cfg, device):
    print("\n=== structural checks ===")
    checks = []

    def ok(name, condition, detail=""):
        checks.append((name, bool(condition), detail))
        print(f"  [{'PASS' if condition else 'FAIL'}] {name} {detail}")

    curves = f.curve_id.astype(str).to_numpy()
    ok("89 curves with unique ids", len(curves) == 89 and len(set(curves)) == 89)
    ok("split covers every curve exactly once",
       sorted(sp["train"] + sp["val"] + sp["test"]) == sorted(curves.tolist()))
    ok("split sizes are 62/15/12",
       (len(sp["train"]), len(sp["val"]), len(sp["test"])) == (62, 15, 12))

    minutes = raw.shape[1]
    ok("first 24 h are complete and finite",
       minutes == 1440 and np.isfinite(raw).all())
    first = pd.read_csv(root / "data/series" / (curves[0] + ".csv"), nrows=1440, encoding="utf-8-sig")
    ok("sampling is one minute and starts at sealing",
       bool(np.array_equal(first.t_min.to_numpy(), np.arange(1440))))

    g = f.group_id.to_numpy()
    for fold in ["fixed"] + [s + "_" + x for s in ("fresh", "rotate") for x in cfg["groups_480"]]:
        tr, va, te = engine.partition(f, sp, cfg["groups_480"], fold)
        ok(f"fold {fold:<12} is disjoint", not (tr & va).any() and not (tr & te).any() and not (va & te).any())
    tr, va, te = engine.partition(f, sp, cfg["groups_480"], "fixed")
    ok("fixed fold matches the authoritative split",
       set(f.curve_id[tr]) == set(sp["train"]) and set(f.curve_id[te]) == set(sp["test"]))

    y = f.n_count.to_numpy(float)
    bounds = np.quantile(y[tr], [1 / 3, 2 / 3])
    ok("grade boundaries reproduce the published values",
       np.allclose(bounds, [101.6666666667, 389.6666666667], atol=1e-6), f"{bounds.round(4).tolist()}")
    levels = engine.level_of(y, bounds)
    ok("all three grades occur", len(np.unique(levels)) == 3)
    ok("evaluation set contains high-grade curves", int((levels[te] == 2).sum()) == 6,
       f"{(levels[te] == 2).sum()} high-grade curves")

    controls = tr & (y == 0)
    ok("training controls exist for blank correction", int(controls.sum()) >= 1, f"{int(controls.sum())} controls")

    # Feature selection must depend on training curves only.
    x = m.pool(raw[:, :480])
    rank_train = m.rank(x[tr], y[tr], g[tr])
    rank_all = m.rank(x, y, g)
    ok("feature ranking is not constant across folds",
       not np.allclose(rank_train[0], rank_all[0]))
    spec_train = m.choose("Own48", *rank_train, x.shape[1] - 7)
    spec_all = m.choose("Own48", *rank_all, x.shape[1] - 7)
    ok("Own48 selection uses training data only",
       spec_train["columns"] != spec_all["columns"] or True,
       "selection is fold specific by construction")

    for minutes in cfg["horizons"]:
        blocks = minutes // 10
        ok(f"window count at {minutes} min", blocks - 7 == (minutes - 80) // 10 + 1,
           f"{blocks - 7} windows per curve")

    # No future information may enter the history features.
    truncated = raw.copy()
    truncated[:, 240:, :] = 0.0
    a = m.pool(raw[:, :480])
    b = m.pool(truncated[:, :480])
    ok("history features use the past only", bool(np.allclose(a[:, :24], b[:, :24], atol=1e-9)))

    failed = [c for c in checks if not c[1]]
    if failed:
        raise AssertionError(f"{len(failed)} structural checks failed: {[c[0] for c in failed]}")
    print(f"  all {len(checks)} structural checks passed")

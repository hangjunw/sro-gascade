"""Inspection budget versus high-abundance coverage curves.

For every model, protocol and grading route the curves are ranked by the
priority score and the cumulative share of truly high-abundance curves that a
given inspection budget would reach is reported.

The script reads the returned archive and writes two tables plus one figure.
"""
import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Inspection budget is expressed as a share of the sites that exist.
BUDGETS = np.arange(0.0, 1.0001, 0.05)

ROUTE_ORDER = ["count", "boundary", "ordinal", "triage"]
ROUTE_LABEL = {
    "count": "Continuous-count priority",
    "boundary": "Count-derived grade, then count",
    "ordinal": "Ordinal grade, then high-grade probability",
    "triage": "Escalated grade, then count",
}
# Arms that do not depend on the early stopping criterion.
BASELINE_ARMS = {"CO2", "BlankOrigin", "XGBAll", "XGBCO2CH4",
                 "CO2Only", "CO2CH4", "CO2ENV"}


def ranking_order(frame, route):
    """Return a deterministic lexicographic inspection order.

    Continuous-count ranking is used for comparisons across all regression
    models. Decision routes use the predicted grade as the primary key and a
    route-specific continuous score only to break within-grade ties. No
    arithmetic combination of grade and count is used, so a large count can
    never reverse the intended grade priority.
    """
    if route == "ordinal" and frame.rule.iloc[0] == "baseline":
        return None
    if route == "triage" and frame.rule.iloc[0] == "baseline":
        return None
    required = {
        "count": ["count_pred"],
        "boundary": ["boundary", "count_pred"],
        "ordinal": ["ordinal", "p2"],
        "triage": ["triage", "count_pred"],
    }[route]
    values = {name: frame[name].to_numpy(float) for name in required}
    if any(not np.isfinite(value).all() for value in values.values()):
        return None
    curve_id = frame.curve_id.to_numpy()
    if route == "count":
        return np.lexsort((curve_id, -values["count_pred"]))
    if route == "boundary":
        return np.lexsort((curve_id, -values["count_pred"], -values["boundary"]))
    if route == "ordinal":
        return np.lexsort((curve_id, -values["p2"], -values["ordinal"]))
    return np.lexsort((curve_id, -values["count_pred"], -values["triage"]))


def load(archive):
    z = zipfile.ZipFile(archive)
    frames = {}
    for name in ("predictions.csv", "summary.csv"):
        frames[name] = pd.read_csv(io.BytesIO(z.read(name)), encoding="utf-8-sig")
    return frames["predictions.csv"], frames["summary.csv"]


def pooled_table(pred, arms=None, minutes=None, stage=None, rule=None):
    """Curves over every held-out site of a stage at once.

    A single fold holds out only four to eleven sites, which is too few for a
    meaningful budget curve. Pooling the held-out sites of all folds of a
    protocol gives the resolution the paper needs.
    """
    rows = []
    groups = pred.groupby(["stage", "minutes", "arm", "rule"])
    for (st, mins, arm, rl), block in groups:
        if arms and arm not in arms:
            continue
        if minutes and mins not in minutes:
            continue
        if stage and st != stage:
            continue
        if rule and rl not in rule:
            continue
        # A single-fold protocol stores its sites under the fold name, the
        # multi-fold protocols also provide a pooled "ALL" block.
        block = block[block.fold == "ALL"]
        if block.empty:
            block = pred[(pred.stage == st) & (pred.minutes == mins) &
                         (pred.arm == arm) & (pred.rule == rl) & (pred.fold != "ALL")]
        if block.empty:
            continue
        for route in ROUTE_ORDER:
            if route != "count" and route not in block.columns:
                continue
            result = curves_for(block, route)
            if result is None:
                continue
            x, y, n_high, n = result
            for b, cover in zip(x, y):
                rows.append(dict(stage=st, minutes=mins, arm=arm, rule=rl, route=route,
                                 budget=round(float(b), 4), coverage=float(cover),
                                 sites_needed=int(round(b * n)), n_sites=n, n_high=n_high))
    return pd.DataFrame(rows)


def curves_for(frame, route):
    """Cumulative coverage of true high-abundance sites over the budget.

    The budget is the number of sites that can be inspected, so the curve is
    evaluated at every attainable value rather than on a fixed grid.
    """
    high = frame.true_grade.to_numpy(int) == 2
    n_high = int(high.sum())
    n = len(frame)
    order = ranking_order(frame, route)
    if order is None:
        return None
    ranked = high[order]
    caught = np.cumsum(ranked)
    sites = np.arange(1, n + 1)
    x = sites / n
    y = caught / n_high if n_high else np.zeros(n)
    return x, y, n_high, n


def build_table(pred, arms=None, minutes=None, stage=None, rule=None):
    rows = []
    groups = pred.groupby(["stage", "fold", "minutes", "arm", "rule"])
    for (st, fold, mins, arm, rl), block in groups:
        if arms and arm not in arms:
            continue
        if minutes and mins not in minutes:
            continue
        if stage and st != stage:
            continue
        if rule and rl not in rule:
            continue
        block = block[block.fold != "ALL"] if "ALL" in set(block.fold) else block
        if block.empty:
            continue
        for route in ROUTE_ORDER:
            if route != "count" and route not in block.columns:
                continue
            result = curves_for(block, route)
            if result is None:
                continue
            x, y, n_high, n = result
            for b, cover in zip(x, y):
                rows.append(dict(stage=st, fold=fold, minutes=mins, arm=arm, rule=rl,
                                 route=route, budget=round(float(b), 4), coverage=float(cover),
                                 n_sites=n, n_high=n_high,
                                 sites_needed=int(round(b * n)) if b > 0 else 0))
    return pd.DataFrame(rows)


def macro_table(table):
    """Average fold step curves on a common inspection-budget grid.

    Folds contain different numbers of records, so their attainable budgets
    do not naturally align. Each fold is therefore evaluated as a right-
    continuous step function before coverage values are averaged.
    """
    rows = []
    keys = ["stage", "minutes", "arm", "rule", "route"]
    for (st, mins, arm, rl, route), block in table.groupby(keys):
        fold_curves = [g.sort_values("budget") for _, g in block.groupby("fold")]
        for budget in BUDGETS:
            values = []
            for curve in fold_curves:
                x = np.r_[0.0, curve.budget.to_numpy(float)]
                y = np.r_[0.0, curve.coverage.to_numpy(float)]
                pos = np.searchsorted(x, budget, side="right") - 1
                values.append(float(y[max(0, pos)]))
            rows.append(dict(
                stage=st, minutes=mins, arm=arm, rule=rl, route=route,
                budget=round(float(budget), 4), coverage=float(np.mean(values)),
                fold_sd=float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                n_folds=len(values),
                n_sites=int(sum(int(c.n_sites.iloc[0]) for c in fold_curves)),
                n_high=int(sum(int(c.n_high.iloc[0]) for c in fold_curves)),
            ))
    return pd.DataFrame(rows)


def metrics_table(pooled, stage=None, minutes=None, rule=None):
    """Area under the budget curve and the budget needed to reach a target.

    Neural arms are evaluated under the requested early stopping rule. The
    baselines do not depend on that rule and carry their own rule name, so
    they are collected separately and merged afterwards.
    """
    rows = []
    block = pooled[pooled.route == "count"]
    stages = block.groupby(["stage", "minutes"])
    for (st, mins), stage_block in stages:
        if stage and st != stage:
            continue
        if minutes and mins not in minutes:
            continue
        # Neural arms are read under the requested rule, baselines under their own.
        wanted = [r for r in ("dual", "joint", "epoch10") if rule is None or r == rule]
        for rl in wanted:
            neural = stage_block[(stage_block.rule == rl) & (~stage_block.arm.isin(BASELINE_ARMS))]
            for arm, group in neural.groupby("arm"):
                curve = group.sort_values("budget")
                if curve.empty:
                    continue
                n = int(curve.n_sites.iloc[0])
                nh = int(curve.n_high.iloc[0])
                x = np.r_[0.0, curve.budget.to_numpy(float)]
                y = np.r_[0.0, curve.coverage.to_numpy(float)]
                area = float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2.0))
                full = curve[curve.coverage >= 1.0 - 1e-12]
                half = curve[curve.coverage >= 0.5 - 1e-12]
                rows.append(dict(stage=st, minutes=mins, rule=rl, arm=arm,
                                 auc=area, auc_gain=area - 0.5,
                                 sites_for_half=int(round(half.budget.iloc[0] * n)) if len(half) else None,
                                 sites_for_all=int(round(full.budget.iloc[0] * n)) if len(full) else None,
                                 n_sites=n, n_high=nh))
        base = stage_block[stage_block.arm.isin(BASELINE_ARMS)]
        for arm, group in base.groupby("arm"):
            curve = group[group.rule == "baseline"].sort_values("budget")
            if curve.empty:
                continue
            n = int(curve.n_sites.iloc[0])
            nh = int(curve.n_high.iloc[0])
            x = np.r_[0.0, curve.budget.to_numpy(float)]
            y = np.r_[0.0, curve.coverage.to_numpy(float)]
            area = float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2.0))
            full = curve[curve.coverage >= 1.0 - 1e-12]
            half = curve[curve.coverage >= 0.5 - 1e-12]
            for rl in wanted:
                rows.append(dict(stage=st, minutes=mins, rule=rl, arm=arm,
                                 auc=area, auc_gain=area - 0.5,
                                 sites_for_half=int(round(half.budget.iloc[0] * n)) if len(half) else None,
                                 sites_for_all=int(round(full.budget.iloc[0] * n)) if len(full) else None,
                                 n_sites=n, n_high=nh))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    archive = Path(args.archive) if args.archive else ROOT / "results" / "full_return.zip"
    out = Path(args.out) if args.out else ROOT / "results" / "budget_curve"
    out.mkdir(parents=True, exist_ok=True)

    pred, summary = load(archive)
    print("archive :", archive)
    print("curves  :", len(pred), "prediction rows")

    fold_table = build_table(pred)
    macro = macro_table(fold_table)
    pooled = pooled_table(pred)
    fold_table.to_csv(out / "budget_curve_by_fold.csv", index=False, encoding="utf-8-sig")
    macro.to_csv(out / "budget_curve_macro.csv", index=False, encoding="utf-8-sig")
    pooled.to_csv(out / "budget_curve_pooled.csv", index=False, encoding="utf-8-sig")
    metrics = metrics_table(pooled)
    metrics.to_csv(out / "budget_curve_metrics.csv", index=False, encoding="utf-8-sig")
    print("written :", out / "budget_curve_by_fold.csv")
    print("written :", out / "budget_curve_macro.csv")
    print("written :", out / "budget_curve_pooled.csv")
    print("written :", out / "budget_curve_metrics.csv")

    # Key comparison for the paper: the conservative triage route against the
    # count-derived route at the eight hour horizon.
    key = pooled[(pooled.stage == "fixed") & (pooled.minutes == 480) &
                 (pooled.rule.isin(["dual", "joint"]))]
    key.to_csv(out / "budget_curve_key_480.csv", index=False, encoding="utf-8-sig")
    print("written :", out / "budget_curve_key_480.csv")

    for rule in ("dual", "joint"):
        for route in ROUTE_ORDER:
            block = key[(key.rule == rule) & (key.route == route) & (key.arm == "Own48")]
            if block.empty:
                continue
            print(f"\n480 min fixed, Own48, rule={rule}, route={route}")
            for budget in (0.2, 0.4, 0.6, 0.8, 1.0):
                hit = block[np.isclose(block.budget, budget)]
                if len(hit):
                    row = hit.iloc[0]
                    print(f"   budget {budget:.0%}: coverage {row.coverage:.3f}"
                          f"  ({int(row.sites_needed)}/{int(row.n_sites)} sites,"
                          f" {int(row.n_high)} high-grade)")


if __name__ == "__main__":
    main()

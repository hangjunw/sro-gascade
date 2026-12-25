import json, zipfile
import numpy as np
import pandas as pd
from src.metrics import regression_metrics, grading_metrics

KEY = ["stage", "fold", "minutes", "arm", "rule"]
COUNT_METRICS = ["mae_count", "mae_log1p", "rmse_count", "bias", "group_macro_mae"]


def curves_of(block):
    """Average the per-seed predictions of one fold into one row per curve."""
    indices = ["curve_id", "group_id", "n_count", "true_grade", "b1", "b2",
               "is_control", "species"]
    values = [k for k in ("log_pred", "p1", "p2") if k in block and block[k].notna().any()]
    a = block.groupby(indices, as_index=False)[values].mean()
    assert len(a) * block.seed.nunique() == len(block), "missing seed predictions"
    assert not a[values].isna().any().any(), "missing prediction values"
    return a, values


def grade_with_own_boundary(counts, b1, b2):
    """Grade each curve against the boundaries calibrated on its own fold."""
    counts = np.asarray(counts, dtype=float)
    level = (counts > np.asarray(b1, dtype=float)).astype(int)
    level += (counts > np.asarray(b2, dtype=float)).astype(int)
    return level


def score(a, values):
    """Count, ordinal and triage routes derived from one curve-level frame."""
    y = a.n_count.to_numpy(float)
    t = a.true_grade.to_numpy(int)
    hi = t == 2
    out = {}
    routes = []
    if "log_pred" in values:
        z = np.maximum(0, np.expm1(a.log_pred.to_numpy(float)))
        assert np.isfinite(z).all()
        a["count_pred"] = z
        a["boundary"] = grade_with_own_boundary(z, a.b1.to_numpy(float), a.b2.to_numpy(float))
        routes.append("boundary")
        out.update(regression_metrics(y, z))
        out["bias"] = float(np.mean(z - y))
        out["group_macro_mae"] = float(pd.Series(abs(y - z)).groupby(a.group_id).mean().mean())
        out["high_count_underestimation_rate"] = float(np.mean(z[hi] < y[hi])) if hi.any() else None
    if "p1" in values:
        a["ordinal"] = (a[["p1", "p2"]] > 0.5).sum(axis=1)
        routes.append("ordinal")
        out["order_violations"] = int((a.p2 > a.p1).sum())
        if "boundary" in routes:
            a["triage"] = np.maximum(a.boundary, a.ordinal)
            routes.append("triage")
            out["agreement"] = float((a.boundary == a.ordinal).mean())
    graded = {}
    for route in routes:
        g = a[route].to_numpy(int)
        high = g == 2
        k = int(np.ceil(len(g) / 3))
        tie = a.p2 if route == "ordinal" else a.count_pred
        order = np.lexsort((a.curve_id.to_numpy(), -tie.to_numpy(), -g))
        a[route + "_rank"] = np.argsort(order) + 1
        graded[route] = dict(**grading_metrics(t, g), route=route, n=len(g),
                             high_n=int(hi.sum()), missed_high=int((hi & ~high).sum()),
                             high_recall=float(high[hi].mean()) if hi.any() else None,
                             nonhigh_escalation=float(high[~hi].mean()) if (~hi).any() else None,
                             priority_share=float(high.mean()), top_k=k,
                             recall_at_k=float(hi[order[:k]].sum() / hi.sum()) if hi.any() else None)
    return a, out, graded


def summarize(out, files):
    rows, hist, cols = [], [], []
    for file in files:
        obj = json.loads(file.read_text(encoding="utf8"))
        job, meta = obj["job"], obj["meta"]
        for r in obj["results"]:
            rows.extend([dict(**job, rule=r["rule"], epoch=r["epoch"], **row) for row in r["rows"]])
        hist.extend([dict(**job, **v) for v in obj["history"]])
        if "features" in meta:
            a = meta["features"]
            for j, ch in enumerate(meta["channels"]):
                cols.extend([dict(**job, channel=ch, feature=k) for k in a["columns"][j]])

    def save(df, name):
        df.to_csv(out / (name + ".csv"), index=False, encoding="utf-8-sig")

    df = pd.DataFrame(rows)
    save(df, "predictions_by_seed")
    save(pd.DataFrame(hist), "training")
    save(pd.DataFrame(cols), "features")

    predictions, summary, fold_rows = [], [], []
    for keys, block in df.groupby(KEY):
        tag = dict(zip(KEY, keys))
        a, values = curves_of(block)
        a, metrics, graded = score(a, values)
        for route, g in graded.items():
            summary.append(dict(**tag, scope="fold", **metrics, **g))
            fold_rows.append(dict(**tag, **metrics, **g))
        predictions.append(a.assign(**tag))

    # Pooled: every held-out curve of a stage, plus the group-equal macro
    # average over folds used by the fifth-round study.
    for keys, block in df.groupby(["stage", "minutes", "arm", "rule"]):
        tag = dict(zip(["stage", "minutes", "arm", "rule"], keys))
        if block.fold.nunique() < 2:
            continue
        a, values = curves_of(block)
        a, metrics, graded = score(a, values)
        for route, g in graded.items():
            summary.append(dict(**tag, fold="ALL", scope="pooled", **metrics, **g))
        predictions.append(a.assign(**tag, fold="ALL"))

    macro = []
    folds = pd.DataFrame(fold_rows)
    for key, block in folds.groupby(["stage", "minutes", "arm", "rule", "route"]):
        stage, minutes, arm, rule, route = key
        items = block.to_dict("records")
        if len(items) < 2:
            continue
        row = dict(stage=stage, fold="ALL", minutes=minutes, arm=arm, rule=rule,
                   route=route, scope="macro", n_folds=len(items))
        for metric in COUNT_METRICS:
            vals = [i[metric] for i in items if i.get(metric) is not None]
            if vals:
                row[metric] = float(np.mean(vals))
        counts = [i["mae_count"] for i in items if i.get("mae_count") is not None]
        row["fold_sd"] = float(np.std(counts, ddof=1)) if len(counts) > 1 else 0.0
        macro.append(row)

    save(pd.concat(predictions, ignore_index=True), "predictions")
    save(pd.DataFrame(summary + macro), "summary")

    dest = out.parent / (out.name + "_return.zip")
    tmp = dest.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for path in list(out.glob("*.csv")) + list(out.glob("*.json")) + files:
            z.write(path, path.relative_to(out).as_posix())
    tmp.replace(dest)
    print("RETURN:", dest, flush=True)

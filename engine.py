"""Channel-adaptive SRO-GASCADE engine.

Two tensor sources are supported:
  packed  : 4 channels x selected statistics per channel (A/DP/Own48/Own44/...)
  compact : a genuine channel subset with the classic 14 statistics per channel
Both keep the legacy window layout, so results stay comparable with the
original 89-curve pipeline.
"""
import time, random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from src.features import group_features, select_channel_blocks
from src.models import DSG, GASCADE
from src.metrics import level_of
import model5 as m

ALL_CHANNELS = ["co2_ppm", "temp_c", "hum_rh", "ch4_ppm"]

# Neural channel ablations: classic 14 statistics per retained channel.
SUBSETS = {
    "CO2Only": ["co2_ppm"],
    "CO2CH4": ["co2_ppm", "ch4_ppm"],
    "CO2ENV": ["co2_ppm", "temp_c", "hum_rh"],
}
# Tree baselines. XGBAll reproduces the legacy flat 448-column design.
TREES = {
    "XGBCO2CH4": ["co2_ppm", "ch4_ppm"],
    "XGBAll": ALL_CHANNELS,
}
PACKED_ARMS = ("A", "DP", "Own44", "Full", "Uniform", "Random")
SELECTION_SEED = 20240101


class Identity(torch.nn.Module):
    def forward(self, x):
        return x, None


def data(root):
    f = pd.read_csv(root / "data/curves.csv", encoding="utf-8-sig")
    series = []
    for cid in f.curve_id:
        a = pd.read_csv(root / "data/series" / (cid + ".csv"), nrows=1440, encoding="utf-8-sig")
        if not np.array_equal(a.t_min, np.arange(1440)):
            raise ValueError(cid + ": expected minutes 0 to 1439 in order")
        x = a[ALL_CHANNELS].to_numpy(float)
        if not np.isfinite(x).all():
            raise ValueError(cid + ": non-finite sensor value")
        series.append(x)
    return f, np.stack(series)


def compact(raw, h, channels):
    """Legacy-style tensors for a genuine channel subset (14 statistics each)."""
    n = len(raw)
    blocks = h // 10
    tiles = raw[:, :h].reshape(n, blocks, 10, 4)
    flat = np.stack([group_features(v) for v in tiles]).reshape(n * blocks, 4 * 14).astype(np.float32)
    flat, _ = select_channel_blocks(flat, channels)
    flat = flat.reshape(n, blocks, len(channels) * 14)
    w = np.stack([flat[:, i:i + 8] for i in range(blocks - 7)], axis=1)
    return np.ascontiguousarray(w.reshape(-1, 8, len(channels) * 14)), blocks - 7


def partition(f, sp, groups, fold):
    """Return (train, validation, evaluation) curve masks for one fold.

    The fixed fold follows the authoritative 62/15/12 split. The group-held-out
    folds drop G02 and G07 entirely, exactly as in the fifth-round study, and
    use the remaining groups for training, validation and evaluation.
    """
    g = f.group_id.to_numpy()
    if fold == "fixed":
        tr, va, te = [f.curve_id.isin(sp[k]).to_numpy() for k in ("train", "val", "test")]
        if set(g[va]) != {"G04", "G08"}:
            raise ValueError("validation split must be G04+G08")
        universe = np.ones(len(f), bool)
    else:
        kind, h = fold.split("_")
        k = groups.index(h)
        i = k + (1 if kind == "fresh" else 3)
        universe = ~np.isin(g, ["G02", "G07"])
        va = np.isin(g, [groups[i % 5], groups[(i + 1) % 5]])
        te = g == h
        tr = universe & ~(va | te)
        if (va & te).any():
            raise ValueError("validation and evaluation groups overlap")
    if not (tr.astype(int) + va + te == 1)[universe].all():
        raise ValueError("splits are not disjoint")
    if (tr & va).any() or (tr & te).any() or (va & te).any():
        raise ValueError("splits overlap")
    return tr, va, te


def fit(f, raw, x, parts, rank, arm, seed, cfg, device, smoke, folder):
    tr, va, te = parts
    y = f.n_count.to_numpy(float)
    g = f.group_id.to_numpy()
    h = raw.shape[1]
    start = time.monotonic()
    rng = np.random.default_rng(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    bounds = np.quantile(y[tr], [1 / 3, 2 / 3])
    levels = level_of(y, bounds)

    def record(rule, z=None, p=None, epoch=0):
        out = f.loc[te, ["curve_id", "group_id", "n_count", "is_control", "species"]].copy()
        out["true_grade"] = levels[te]
        out["b1"], out["b2"] = bounds
        if z is not None:
            out["log_pred"] = z
        if p is not None:
            out["p1"], out["p2"] = p.T
        if not np.isfinite(out.select_dtypes("number")).all().all():
            raise ValueError("invalid prediction produced")
        return dict(rule=rule, epoch=epoch, rows=out.to_dict("records"))

    meta = dict(minutes=h, train=f.curve_id[tr].tolist(), validation=f.curve_id[va].tolist(),
                evaluation=f.curve_id[te].tolist(), bounds=bounds.tolist())

    if arm in ("CO2", "BlankOrigin"):
        d = raw[:, -1, 0] - raw[:, 0, 0]
        blank = arm == "BlankOrigin"
        controls = tr & (y == 0)
        if blank and not controls.any():
            raise ValueError("blank correction needs at least one training control curve")
        bg = float(np.median(d[controls])) if blank else 0.0
        u = (d - bg)[:, None]
        lr = LinearRegression(fit_intercept=not blank).fit(u[tr], y[tr])
        meta.update(baseline="co2_increment", background=bg, coef=float(lr.coef_[0]),
                    intercept=float(lr.intercept_), blank_corrected=blank)
        pred = np.clip(lr.predict(u[te]), 0.0, None)
        return meta, [], [record("baseline", np.log1p(pred))]

    tree = arm in TREES
    subset = SUBSETS.get(arm)
    spec = None
    if tree:
        channels = TREES[arm]
        w, n = compact(raw, h, channels)
        meta.update(layout="compact", channels=channels, token_dim=int(w.shape[2]))
    elif subset:
        channels = subset
        w, n = compact(raw, h, channels)
        meta.update(layout="compact", channels=channels, token_dim=int(w.shape[2]))
    else:
        variant = arm if arm in PACKED_ARMS else "Own48"
        sel_seed = SELECTION_SEED if variant == "Random" else seed
        spec = m.choose(variant, *rank, x.shape[1] - 7, sel_seed)
        w = m.pack(x, spec)
        n = x.shape[1] - 7
        channels = ALL_CHANNELS
        meta.update(layout="packed", channels=channels, token_dim=int(w.shape[2]), features=spec)

    target = np.repeat(np.log1p(y), n)
    row_level = np.repeat(levels, n)
    ti, vi, ei = [np.flatnonzero(np.repeat(a, n)) for a in parts]
    flat = w.reshape(len(w), -1)
    scaler = StandardScaler().fit(flat[ti])
    w = scaler.transform(flat).astype("f").reshape(w.shape)

    if tree:
        from xgboost import XGBRegressor
        X = w.reshape(len(w), 8, len(channels), 14).reshape(len(w), -1)
        reg = XGBRegressor(max_depth=3, n_estimators=3 if smoke else 400, learning_rate=0.05,
                           subsample=0.9, colsample_bytree=0.8, tree_method="hist",
                           random_state=seed, n_jobs=2)
        reg.fit(X[ti], target[ti])
        z = reg.predict(X[ei]).reshape(-1, n).mean(1)
        return meta, [], [record("baseline", z)]

    if subset:
        model = GASCADE(input_dim=int(w.shape[2]), hidden=int(cfg["hidden"]), n_classes=3,
                        n_ch=len(channels), n_stat=14, dropout=0.3).to(device)
    else:
        model = m.build(spec, device)
        if arm == "NoGate":
            model.dsg = Identity()
        if arm == "DirectGate":
            model.dsg = DSG(4, 12)
        model.to(device)
    meta["parameters"] = sum(p.numel() for p in model.parameters())

    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    bs = int(cfg["batch"])
    X = torch.as_tensor(w, device=device)
    Y = torch.as_tensor(target, dtype=torch.float32, device=device)
    O = torch.as_tensor(row_level[:, None] > np.arange(2), dtype=torch.float32, device=device)

    def objective(z, l, o):
        reg = F.mse_loss(z, Y[o])
        ordloss = F.binary_cross_entropy_with_logits(l, O[o])
        return reg if arm == "RegOnly" else ordloss if arm == "OrdOnly" else reg + ordloss

    @torch.no_grad()
    def forward(ids):
        model.eval()
        outs = []
        for ii in torch.as_tensor(ids, device=device).split(bs):
            z, a, b, _ = model(X[ii])
            outs.append((z, a[:, None] - b))
        return tuple(torch.cat(t) for t in zip(*outs))

    vg = g[va]
    history = []
    best = {}
    states = {}
    stopped = set()
    rules = ["ordinal"] if arm == "OrdOnly" else ["dual"]
    if arm in cfg["sensitivity_480"] and h == 480:
        rules += ["joint", "epoch10"]
    epochs = 1 if smoke else int(cfg["epochs"])
    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(ti)
        total = 0.0
        for ix in torch.as_tensor(perm, device=device).split(bs):
            opt.zero_grad(set_to_none=True)
            z, a, b, _ = model(X[ix])
            loss = objective(z, a[:, None] - b, ix)
            loss.backward()
            opt.step()
            total += loss.item() * len(ix)
        z, l = forward(vi)
        joint = objective(z, l, torch.as_tensor(vi, device=device)).item()
        err = abs(np.maximum(0, np.expm1(z.cpu().numpy().astype(float).reshape(-1, n).mean(1))) - y[va])
        dual = float(np.mean([err[vg == v].mean() for v in np.unique(vg)]))
        if not np.isfinite([total, dual, joint]).all():
            raise ValueError("non-finite loss")
        history.append(dict(epoch=epoch, train_loss=total / len(ti), validation_objective=joint,
                            validation_count_mae=dual if arm != "OrdOnly" else None))
        for r in rules:
            if r in stopped:
                continue
            if r == "epoch10" and epoch != (1 if smoke else 10):
                continue
            score = dual if r == "dual" else joint
            if r not in best or score < best[r][0]:
                best[r] = (score, epoch)
                states[r] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if r == "epoch10" or epoch - best[r][1] >= int(cfg["patience"]):
                stopped.add(r)
        if len(stopped) == len(rules):
            break

    results = []
    for r in rules:
        if r not in states:
            continue
        model.load_state_dict(states[r])
        z, l = forward(ei)
        z = z.cpu().numpy().astype(float).reshape(-1, n).mean(1)
        p = l.sigmoid().cpu().numpy().astype(float).reshape(-1, n, 2).mean(1)
        results.append(record(r, None if arm == "OrdOnly" else z, None if arm == "RegOnly" else p,
                              best[r][1]))
    if not smoke and arm in ("A", "DP", "Own48"):
        folder.parent.mkdir(parents=True, exist_ok=True)
        torch.save(states["dual"], folder.with_suffix(".pt"))
        np.savez(folder.with_suffix(".npz"), mean=scaler.mean_, scale=scaler.scale_)
    meta["seconds"] = time.monotonic() - start
    return meta, history, results

#!/usr/bin/env python3
"""End-to-end walk-through of the released pipeline on sample data.

Shows SRO tensor construction, channel-adaptive feature selection and the
GASCADE / XGBoost input layout. With PyTorch installed it also runs a single
GASCADE forward pass. Full-study reproduction requires the complete dataset.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import CHANNELS, N_STATS, select_channel_blocks
from src.metrics import level_of, regression_metrics
from src.sro import build_tensors

ROOT = Path(__file__).resolve().parent


def main():
    curves = pd.read_csv(ROOT / "data/curves.csv", encoding="utf-8-sig")
    split = __import__("json").loads((ROOT / "configs/split.json").read_text(encoding="utf-8"))
    split_map = {cid: role for role, ids in split.items() for cid in ids}

    ts = build_tensors(
        curves, ROOT / "data/series", horizon_min=480,
        split_map=split_map, L=10, K=8, n_step=10,
    )
    print("SRO tensor:", ts.X.shape, "meta:", {k: ts.meta[k] for k in ("horizon_min", "L", "K", "n_step", "span_min", "token_dim", "n_curves", "n_subseq")})
    assert ts.X.shape == (len(SAMPLE_CURVES) * 41, 8, 4 * N_STATS)

    flat = ts.X.reshape(-1, 4 * N_STATS)
    compact_flat, kept = select_channel_blocks(flat, ["co2_ppm", "ch4_ppm", "temp_c", "hum_rh"])
    compact = compact_flat.reshape(ts.X.shape[0], ts.X.shape[1], -1)
    print("Channel-adaptive compact layout:", compact.shape, "kept channel indices:", kept)

    # Curve-level CO2 increment and a simple linear reference, for orientation only.
    raw = np.stack([
        pd.read_csv(ROOT / "data/series" / f"{cid}.csv", encoding="utf-8-sig")[CHANNELS].to_numpy(float)[:480]
        for cid in SAMPLE_CURVES
    ])
    delta_co2 = raw[:, -10:, 0].mean(1) - raw[:, :10, 0].mean(1)
    y = curves.set_index("curve_id").loc[SAMPLE_CURVES, "n_count"].to_numpy(float)
    slope = np.dot(delta_co2, y - y.mean()) / (np.dot(delta_co2, delta_co2) + 1e-9)
    pred = np.maximum(0.0, y.mean() + slope * (delta_co2 - delta_co2.mean()))
    print("Sample-only linear CO2-increment reference:", regression_metrics(y, pred))
    print("Sample split roles:", [split_map[cid] for cid in SAMPLE_CURVES])
    print("Sample true grades (q1=101.67, q2=389.67):", level_of(y, [101.67, 389.67]).tolist())

    try:
        import torch
        from src.models import GASCADE
    except ImportError:
        print("PyTorch not installed; skipped the single GASCADE forward pass.")
        return
    torch.manual_seed(2024)
    net = GASCADE(input_dim=4 * N_STATS, hidden=128, n_ch=4, n_stat=N_STATS)
    reg, logit, bias, gate = net(torch.from_numpy(ts.X[:32]))
    print("GASCADE forward shapes:", tuple(reg.shape), tuple(logit.shape), tuple(bias.shape), tuple(gate.shape))


SAMPLE_CURVES = pd.read_csv(ROOT / "data/curves.csv", encoding="utf-8-sig")["curve_id"].astype(str).tolist()

if __name__ == "__main__":
    main()

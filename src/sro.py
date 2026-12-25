"""Sliding-window sequence reorganization (SRO)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .features import CHANNELS, N_STATS, group_features, select_channel_blocks


@dataclass
class TensorSet:
    X: np.ndarray
    index: pd.DataFrame
    meta: Dict = field(default_factory=dict)


def build_tensors(
    curves: pd.DataFrame,
    series_dir: str | Path,
    *,
    horizon_min: int,
    channel_subset: Optional[List[str]] = None,
    split_map: Optional[Dict[str, str]] = None,
    L: int = 10,
    K: int = 8,
    n_step: int = 10,
) -> TensorSet:
    """Build one early-horizon tensor set from the complete curve collection."""
    series_dir = Path(series_dir)
    split_map = split_map or {}
    if horizon_min <= 0:
        raise ValueError("horizon_min must be positive")
    if n_step % L != 0:
        raise ValueError("n_step must be a multiple of L")

    x_parts: List[np.ndarray] = []
    index_parts: List[pd.DataFrame] = []
    skipped: List[str] = []
    per_curve_m: Dict[str, int] = {}

    for _, row in curves.iterrows():
        curve_id = str(row["curve_id"])
        path = series_dir / f"{curve_id}.csv"
        if not path.exists():
            skipped.append(curve_id)
            continue

        frame = pd.read_csv(path)
        frame.columns = [str(c).strip().lstrip("\ufeff") for c in frame.columns]
        missing = [c for c in CHANNELS if c not in frame.columns]
        if missing:
            raise ValueError(f"{curve_id}: missing channels {missing}")

        values = frame[CHANNELS].to_numpy(dtype=np.float64)[: int(horizon_min)]
        if len(values) < K * L:
            skipped.append(curve_id)
            continue
        if not np.isfinite(values).all():
            raise ValueError(f"{curve_id}: non-finite values in the requested prefix")

        n_groups = len(values) // L
        tiles = values[: n_groups * L].reshape(n_groups, L, len(CHANNELS))
        flat = group_features(tiles).reshape(n_groups, -1).astype(np.float32)
        flat, _ = select_channel_blocks(flat, channel_subset)

        group_stride = n_step // L
        n_subseq = (len(values) - K * L) // n_step + 1
        n_subseq = min(n_subseq, n_groups - K + 1)
        if n_subseq < 1:
            skipped.append(curve_id)
            continue

        windows = np.lib.stride_tricks.sliding_window_view(flat, K, axis=0)
        windows = np.moveaxis(windows, -1, 1)
        curve_x = np.ascontiguousarray(windows[::group_stride][:n_subseq])

        count = float(row["n_count"])
        split = str(split_map.get(curve_id, ""))
        index_parts.append(pd.DataFrame({
            "curve_id": curve_id,
            "group_id": str(row["group_id"]),
            "start_idx": np.arange(n_subseq, dtype=np.int64) * n_step,
            "n_count": count,
            "label_log1p": float(np.log1p(count)),
            "is_control": int(row["is_control"]),
            "main_split": split,
            "n_rows_actual": int(len(values)),
            "M": int(n_subseq),
        }))
        x_parts.append(curve_x)
        per_curve_m[curve_id] = int(n_subseq)

    if not x_parts:
        raise RuntimeError("no usable curves were found")

    X = np.concatenate(x_parts, axis=0).astype(np.float32, copy=False)
    index = pd.concat(index_parts, ignore_index=True)
    index["subseq_id"] = np.arange(len(index), dtype=np.int64)

    if not np.isfinite(X).all():
        raise RuntimeError("tensor contains NaN or Inf")
    if index.groupby("curve_id")["main_split"].nunique().gt(1).any():
        raise RuntimeError("a curve appears in more than one split")

    meta = {
        "horizon_min": int(horizon_min),
        "L": int(L),
        "K": int(K),
        "n_step": int(n_step),
        "span_min": int(K * L),
        "group_stride": int(n_step // L),
        "overlap": float((K - n_step / L) / K),
        "channels": list(channel_subset or CHANNELS),
        "token_dim": int(X.shape[2]),
        "n_curves": int(len(per_curve_m)),
        "n_subseq": int(len(index)),
        "per_curve_m": per_curve_m,
        "skipped_curves": skipped,
    }
    return TensorSet(X=X, index=index, meta=meta)

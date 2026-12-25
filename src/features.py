"""Deterministic statistical mapping from raw windows to group points."""

from typing import List, Optional, Tuple

import numpy as np

CHANNELS: List[str] = ["co2_ppm", "temp_c", "hum_rh", "ch4_ppm"]
STATS: List[str] = [
    "mean", "std", "min", "max", "range", "median", "q10", "q90",
    "slope", "rms", "diff_mean", "diff_std", "lag1_autocorr", "kurtosis",
]
N_CHANNELS = len(CHANNELS)
N_STATS = len(STATS)
N_FEATURES = N_CHANNELS * N_STATS


def group_features(block: np.ndarray) -> np.ndarray:
    """Map (G, L, C) windows to (G, C, 14) statistical group points."""
    block = np.asarray(block, dtype=np.float64)
    if block.ndim != 3:
        raise ValueError(f"block must have shape (G, L, C), got {block.shape}")
    if block.shape[2] != N_CHANNELS:
        raise ValueError(f"expected {N_CHANNELS} channels, got {block.shape[2]}")

    _, length, _ = block.shape
    t = np.arange(length, dtype=np.float64) - (length - 1) / 2.0
    mean = block.mean(axis=1)
    std = block.std(axis=1, ddof=0)
    minimum = block.min(axis=1)
    maximum = block.max(axis=1)
    value_range = maximum - minimum
    median = np.median(block, axis=1)
    q10 = np.quantile(block, 0.10, axis=1)
    q90 = np.quantile(block, 0.90, axis=1)
    slope = np.einsum("glc,l->gc", block - mean[:, None, :], t) / (t ** 2).sum()
    rms = np.sqrt((block ** 2).mean(axis=1))

    diff = np.diff(block, axis=1)
    diff_mean = diff.mean(axis=1)
    diff_std = diff.std(axis=1, ddof=0)

    left = block[:, :-1, :] - mean[:, None, :]
    right = block[:, 1:, :] - mean[:, None, :]
    numerator = (left * right).sum(axis=1)
    denominator = np.sqrt((left ** 2).sum(axis=1) * (right ** 2).sum(axis=1))
    autocorr = np.where(
        denominator > 0,
        numerator / np.where(denominator > 0, denominator, 1.0),
        0.0,
    )

    fourth_moment = ((block - mean[:, None, :]) ** 4).mean(axis=1)
    kurtosis = np.where(
        std > 0,
        fourth_moment / np.where(std > 0, std, 1.0) ** 4 - 3.0,
        0.0,
    )

    features = [
        mean, std, minimum, maximum, value_range, median, q10, q90,
        slope, rms, diff_mean, diff_std, autocorr, kurtosis,
    ]
    return np.transpose(np.stack(features, axis=1), (0, 2, 1))


def select_channel_blocks(
    flat: np.ndarray,
    channel_subset: Optional[List[str]],
) -> Tuple[np.ndarray, List[int]]:
    """Keep complete 14-statistic blocks for the requested channels."""
    if channel_subset is None:
        return flat, list(range(N_CHANNELS))
    if not channel_subset:
        raise ValueError("channel_subset cannot be empty")
    unknown = [name for name in channel_subset if name not in CHANNELS]
    if unknown:
        raise ValueError(f"unknown channels: {unknown}")
    kept = [CHANNELS.index(name) for name in channel_subset]
    columns = [channel * N_STATS + stat for channel in kept for stat in range(N_STATS)]
    return flat[:, columns], kept

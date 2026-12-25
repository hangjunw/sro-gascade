"""Prediction models used by the clean experiment workspace."""

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DSG(nn.Module):
    """Dual-axis statistical gate over channel and statistic dimensions."""

    def __init__(self, n_ch: int = 4, n_stat: int = 14):
        super().__init__()
        self.n_ch = n_ch
        self.n_stat = n_stat
        self.channel_mlp = nn.Sequential(
            nn.Linear(n_ch, 8), nn.ReLU(), nn.Linear(8, n_ch)
        )
        self.stat_mlp = nn.Sequential(
            nn.Linear(n_stat, 8), nn.ReLU(), nn.Linear(8, n_stat)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch, time, _ = x.shape
        x4 = x.view(batch, time, self.n_ch, self.n_stat)
        channel_descriptor = x4.mean(dim=(1, 3))
        stat_descriptor = x4.mean(dim=(1, 2))
        channel_gate = torch.sigmoid(self.channel_mlp(channel_descriptor)).view(
            batch, 1, self.n_ch, 1
        )
        stat_gate = torch.sigmoid(self.stat_mlp(stat_descriptor)).view(
            batch, 1, 1, self.n_stat
        )
        weight_map = channel_gate * stat_gate
        return (x4 * weight_map).view(batch, time, -1), weight_map


class CoralHead(nn.Module):
    """Shared-weight ordinal head with two free biases; check monotonicity at inference."""

    def __init__(self, input_dim: int, n_classes: int = 3):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
        self.bias = nn.Parameter(torch.zeros(n_classes - 1))

    def forward(self, pooled: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.linear(pooled).squeeze(-1), self.bias


class GASCADE(nn.Module):
    """DSG-gated two-layer BiLSTM with count and ordinal heads."""

    def __init__(
        self,
        input_dim: int = 56,
        hidden: int = 128,
        n_classes: int = 3,
        n_ch: int = 4,
        n_stat: int = 14,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.dsg = DSG(n_ch=n_ch, n_stat=n_stat)
        self.lstm = nn.LSTM(
            input_dim,
            hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.reg_head = nn.Linear(2 * hidden, 1)
        self.coral = CoralHead(2 * hidden, n_classes=n_classes)

    def forward(self, x: torch.Tensor):
        x, gate = self.dsg(x)
        encoded, _ = self.lstm(x)
        pooled = encoded.mean(dim=1)
        regression = self.reg_head(pooled).squeeze(-1)
        ordinal_logit, ordinal_bias = self.coral(pooled)
        return regression, ordinal_logit, ordinal_bias, gate


def make_targets(counts: np.ndarray, levels: np.ndarray):
    counts = np.asarray(counts, dtype=np.float32)
    levels = np.asarray(levels, dtype=np.int64)
    log_counts = torch.tensor(np.log1p(counts), dtype=torch.float32)
    ordinal = torch.tensor(
        np.stack([(levels > k).astype(np.float32) for k in range(2)], axis=1),
        dtype=torch.float32,
    )
    return log_counts, ordinal


def gascade_loss(outputs, log_targets: torch.Tensor, ordinal_targets: torch.Tensor):
    regression, ordinal_logit, ordinal_bias, _ = outputs
    mse = F.mse_loss(regression, log_targets)
    logits = ordinal_logit.unsqueeze(1) - ordinal_bias.unsqueeze(0)
    bce = F.binary_cross_entropy_with_logits(logits, ordinal_targets)
    return mse + bce

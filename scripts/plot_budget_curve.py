"""Figure for the inspection budget versus high-abundance coverage curves."""
import argparse
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 13, "axes.labelsize": 13,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 160, "savefig.dpi": 320,
})

STYLE = {
    "A":            dict(color="#2F4858", ls="-", marker="o"),
    "DP":           dict(color="#33658A", ls="--", marker="s"),
    "Own48":        dict(color="#C1443C", ls="-", marker="^"),
    "XGBAll":       dict(color="#7A8B99", ls=":", marker="v"),
    "XGBCO2CH4":    dict(color="#E09F3E", ls="-", marker="D"),
    "CO2":          dict(color="#9C7BB8", ls="--", marker="P"),
    "CO2Only":      dict(color="#6A4C93", ls=":", marker="X"),
    "CO2ENV":       dict(color="#00876C", ls="-", marker="P"),
}
LABEL = {
    "A": "SRO-GASCADE (56-d)",
    "DP": "DP (48-d)",
    "Own48": "Own48 (48-d)",
    "XGBAll": "XGBoost, 4 channels",
    "XGBCO2CH4": "XGBoost, CO$_2$+CH$_4$",
    "CO2": "CO$_2$ linear",
    "CO2Only": "CO$_2$ only (14-d)",
    "CO2ENV": "CO$_2$+T+RH (42-d)",
}
# Arms whose rule does not depend on the early stopping criterion.
BASELINES = {"CO2", "BlankOrigin", "XGBAll", "XGBCO2CH4", "CO2Only", "CO2CH4", "CO2ENV"}


def read(source):
    source = Path(source)
    if source.suffix == ".zip":
        with zipfile.ZipFile(source) as z:
            return pd.read_csv(z.open("budget_curve_pooled.csv"), encoding="utf-8-sig")
    return pd.read_csv(source, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", required=True,
                        help="the returned archive or budget_curve_pooled.csv")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = read(args.archive)
    panels = [
        ("fresh", "dual", "(a) Fresh, dual selection"),
        ("rotate", "dual", "(b) Rotate, dual selection"),
        ("fixed", "dual", "(c) Fixed, dual selection"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.4))
    for ax, (stage, rule, title) in zip(axes, panels):
        block = data[(data.stage == stage) & (data.minutes == 480) &
                     (data.rule.isin([rule, "baseline"])) & (data.route == "count")]
        if block.empty:
            ax.set_visible(False)
            continue
        # A model appears once per rule; keep the requested rule and the
        # rule-independent baselines.
        block = block[(block.rule == rule) | (block.arm.isin(BASELINES))]
        n = int(block.n_sites.iloc[0])
        nh = int(block.n_high.iloc[0])
        # Under random ordering, the expected covered share of high-grade
        # records equals the inspected share of all records.
        ax.plot([0, 1], [0, 1], color="#BBBBBB", ls=":", lw=1.2,
                label="Random order", zorder=1)
        for arm, style in STYLE.items():
            curve = block[block.arm == arm].sort_values("budget")
            if curve.empty:
                continue
            x = np.r_[0.0, curve.budget.to_numpy(float)]
            y = np.r_[0.0, curve.coverage.to_numpy(float)]
            ax.plot(x, y, lw=1.6, ms=3.6, zorder=3, **style,
                    label=LABEL.get(arm, arm))
        ax.set_title(f"{title}\n{n} records, {nh} high-abundance", loc="left")
        ax.set_xlabel("Inspection budget (share of records)")
        if ax is axes[0]:
            ax.set_ylabel("High-abundance coverage")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color="#E8E8E8", lw=0.7)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.18, 1, 1))
    path = out / "figure_budget_coverage.png"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(out / "figure_budget_coverage.pdf", bbox_inches="tight")
    print("written:", path)
    print("written:", out / "figure_budget_coverage.pdf")


if __name__ == "__main__":
    main()

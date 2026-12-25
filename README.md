# SRO–GASCADE: chamber-based termite abundance estimation and agricultural scouting prioritization

Code and sample data release for the manuscript *"SRO–GASCADE for Chamber-Based Termite Abundance Estimation and Agricultural Scouting Prioritization"* submitted to **Agriculture** (Special Issue: *Sensing Technologies for the Identification and Control of Pests and Weeds*).

## What this repository contains

| Path | Content |
|---|---|
| `src/sro.py`, `src/features.py` | Sliding-window sequence reorganization (SRO; L = 10, K = 8, step = 10) and 14 statistical descriptors per channel |
| `src/models.py`, `model5.py`, `history.py` | MappedDSG dual-axis statistical gate, two-layer BiLSTM, and the shared-encoder count + CORAL-style ordinal heads |
| `engine.py`, `run.py`, `verify.py` | Channel-adaptive feature selection, fold-wise training, structural checks and the 968-job study driver |
| `report.py`, `scripts/budget_curve.py`, `scripts/plot_budget_curve.py` | Curve-level metrics, high-abundance alerting and fixed-budget inspection evaluation |
| `configs/study.json`, `configs/split.json` | Model/horizon configuration and the frozen 62/15/12 curve-level partition |
| `data/curves.csv`, `data/series/`, `data/dataset_manifest.json` | **Representative sample** of 12 curves and their four-channel minute-resolution series |

## Data availability

The repository includes **12 representative sample curves** covering all eight experimental groups (G01–G08), all three partition roles, both termite species, three blank controls and initial loads of 0–900 termites. The complete set of 89 sensor series and the full curve-level table are **not** part of this release; they are available from the corresponding author, **Hangjun Wang (whj@zafu.edu.cn)**, upon reasonable request, subject to the collaborating institution's data-sharing procedures.

The historical `label_tier` field (`nominal` / `rounded` / `exact`) has been removed from this release: it is not used in the manuscript, figures, tables or calculations. All counts in `data/curves.csv` are manual termite counts (`n_count`).

## Quick start

```bash
python -m pip install -r requirements.txt
python scripts/validate_dataset.py   # check sample data, hashes and split assignments
python demo.py                       # SRO + channel layout + model forward pass on the sample
```

`demo.py` runs with NumPy and pandas alone; PyTorch is optional for the single GASCADE forward pass. To reproduce the full study (all 968 jobs and the reported tables), place the complete 89-curve dataset under `data/` and run:

```bash
python run.py check
python run.py full
```

`run.py check` and `run.py full` intentionally require all 89 curves; they will not silently run on the 12-curve sample. The frozen partition in `configs/split.json` is retained so that a user who obtains the complete dataset can reproduce the exact split.

## Methods summary

Four minute-resolution channels (CO₂, temperature, relative humidity, CH₄) from 7.5 L sealed chambers are reorganized by SRO into 41 overlapping 80-min windows over the first 480 min (8 h). Each 10-min block is summarized by 14 statistics (56 features per window). Channel-adaptive selection keeps 12 descriptors per channel (48 inputs), chosen fold-wise by a signed Spearman relevance and redundancy criterion. GASCADE applies a mapped dual-axis statistical gate and a two-layer bidirectional LSTM, then predicts continuous log1p counts and two cumulative ordinal thresholds from a shared representation. Reporting averages window and seed predictions on the log scale and evaluates both count error and fixed-budget scouting decisions.

## License

Code: MIT License. Released sample data: CC BY 4.0. See `LICENSE`.

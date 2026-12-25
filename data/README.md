# Released sample data

This directory contains **12 representative curves** selected from the 89-curve study dataset. The complete dataset is available from the corresponding author (Hangjun Wang, whj@zafu.edu.cn) upon reasonable request.

## `curves.csv`

| Column | Meaning |
|---|---|
| `curve_id` | Curve identifier (`TGSD_Gxx_Rxx`) |
| `group_id` | Experimental group (G01–G08); corresponds to the display batches 1–7 in Table 1 of the manuscript |
| `n_count` | Manual initial termite count (0 for blank controls) |
| `is_control` | 1 = blank control, 0 = termite-infested |
| `species` | *Coptotermes formosanus* or *Reticulitermes flaviceps* |
| `duration_min` | Total recording duration of the original curve (min) |

Only the first 480 min (8 h) of each series are used by the reported model.

## `series/<curve_id>.csv`

| Column | Unit |
|---|---|
| `t_min` | min |
| `co2_ppm` | ppm |
| `temp_c` | °C |
| `hum_rh` | % RH |
| `ch4_ppm` | ppm |

Internal tensor channel order is `co2_ppm, temp_c, hum_rh, ch4_ppm`. Zero values in the raw CH₄ record are retained as measured and are not imputed.

## `dataset_manifest.json`

SHA-256 digests, column definitions and sample counts for `curves.csv` and `series/*.csv`. The historical `label_tier` column and the legacy curve-identifier mapping are intentionally excluded from this release.

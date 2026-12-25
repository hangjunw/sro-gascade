#!/usr/bin/env python3
"""Validate the released sample data, its manifest and split assignments."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    curves = pd.read_csv(ROOT / "data/curves.csv", encoding="utf-8-sig")
    split = json.loads((ROOT / "configs/split.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "data/dataset_manifest.json").read_text(encoding="utf-8"))
    errors = []

    expected_columns = ["curve_id", "group_id", "n_count", "is_control", "species", "duration_min"]
    if list(curves.columns) != expected_columns:
        errors.append(f"unexpected columns: {list(curves.columns)}")
    if manifest.get("metadata_columns") != expected_columns:
        errors.append("manifest metadata columns are inconsistent")
    if curves["curve_id"].duplicated().any():
        errors.append("duplicate curve_id values")
    if curves[expected_columns].isna().any().any():
        errors.append("missing values in required columns")
    if len(curves) != manifest.get("n_curves"):
        errors.append("curve count differs from manifest")

    id_pattern = re.compile(r"^TGSD_(G0[1-8])_R(\d{2})$")
    for row in curves.itertuples(index=False):
        match = id_pattern.fullmatch(str(row.curve_id))
        if match is None or match.group(1) != str(row.group_id):
            errors.append(f"invalid curve ID / group: {row.curve_id}, {row.group_id}")

    split_map = {}
    for role, ids in split.items():
        for cid in ids:
            if cid in split_map:
                errors.append(f"duplicate curve in split.json: {cid}")
            split_map[cid] = role
    if not all(str(cid) in split_map for cid in curves["curve_id"]):
        errors.append("released sample contains curves absent from split.json")

    group_counts = {str(k): int(v) for k, v in curves.group_id.value_counts().sort_index().items()}
    if group_counts != manifest.get("group_counts"):
        errors.append("group counts differ from manifest")
    species_counts = {str(k): int(v) for k, v in curves.species.value_counts().sort_index().items()}
    if species_counts != manifest.get("species_counts"):
        errors.append("species counts differ from manifest")

    series_files = sorted((ROOT / "data/series").glob("*.csv"))
    actual_files = {p.name for p in series_files}
    expected_files = {f"{cid}.csv" for cid in curves["curve_id"].astype(str)}
    if actual_files != expected_files:
        errors.append("series filenames do not match curves.csv")

    expected_series_columns = ["t_min", "co2_ppm", "temp_c", "hum_rh", "ch4_ppm"]
    recorded = manifest.get("files", {})
    if recorded.get("curves.csv") != hashlib.sha256((ROOT / "data/curves.csv").read_bytes()).hexdigest():
        errors.append("curves.csv SHA-256 mismatch")
    recorded_series = recorded.get("series", {})
    if set(recorded_series) != actual_files:
        errors.append("manifest series filenames do not match disk")
    for path in series_files:
        if pd.read_csv(path, nrows=0).columns.tolist() != expected_series_columns:
            errors.append(f"{path.name}: unexpected columns")
        if recorded_series.get(path.name) != hashlib.sha256(path.read_bytes()).hexdigest():
            errors.append(f"SHA-256 mismatch: {path.name}")

    report = {
        "status": "PASS" if not errors else "FAIL",
        "n_sample_curves": int(len(curves)),
        "n_series_files": int(len(series_files)),
        "group_counts": group_counts,
        "species_counts": species_counts,
        "blank_controls": int(curves.is_control.sum()),
        "errors": errors,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())

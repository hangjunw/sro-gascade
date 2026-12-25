import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, json, platform, subprocess, sys, hashlib
from importlib.metadata import version, PackageNotFoundError
from itertools import groupby
from pathlib import Path

import numpy as np
import torch

import engine, model5 as m
from report import summarize

ROOT = Path(__file__).resolve().parent
GROUPS = ["G03", "G04", "G05", "G06", "G08"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    tmp.replace(path)


def package_versions():
    out = {}
    for name in ["numpy", "scipy", "pandas", "scikit-learn", "torch", "xgboost"]:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def tasks(cfg, stage_filter, arm_filter):
    """Every training task of the study, in a stable order."""
    jobs = []
    for minutes in cfg["horizons"]:
        arms = list(cfg["main"]) + (list(cfg["ablation_480"]) if minutes == 480 else [])
        for arm in arms:
            if arm_filter and arm not in arm_filter:
                continue
            seeds = cfg["seeds"][:1] if arm in ("CO2", "BlankOrigin") else cfg["seeds"]
            for seed in seeds:
                jobs.append(dict(minutes=minutes, stage="fixed", fold="fixed", arm=arm, seed=seed))
    for stage in ("fresh", "rotate"):
        if stage_filter and stage not in stage_filter:
            continue
        for group in cfg["groups_480"]:
            for arm in cfg["main"]:
                if arm_filter and arm not in arm_filter:
                    continue
                seeds = cfg["seeds"][:1] if arm in ("CO2", "BlankOrigin") else cfg["group_seeds"]
                for seed in seeds:
                    jobs.append(dict(minutes=480, stage=stage, fold=group, arm=arm, seed=seed))
    return jobs


def fold_name(job):
    return "fixed" if job["stage"] == "fixed" else job["stage"] + "_" + job["fold"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "smoke", "full"])
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--stage", nargs="*", default=None)
    parser.add_argument("--arms", nargs="*", default=None)
    args = parser.parse_args()

    cfg = read(ROOT / "configs/study.json")
    sp = read(ROOT / "configs/split.json")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    torch.set_num_threads(int(os.environ.get("TGSD_THREADS", "4")))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if os.environ.get("TGSD_STRICT", "1") == "1":
        torch.use_deterministic_algorithms(True)
    subprocess.run([sys.executable, str(ROOT / "scripts/validate_dataset.py")], check=True, cwd=ROOT)

    f, raw = engine.data(ROOT)
    jobs = tasks(cfg, args.stage, args.arms)
    assert len(set(map(str, map(sorted, job.items())) for job in jobs)) == len(jobs), "duplicate job"
    paths = [q for pattern in ["*.py", "src/*.py", "scripts/*.py", "configs/*.json",
                               "data/dataset_manifest.json"] for q in sorted(ROOT.glob(pattern))]
    info = dict(config=cfg, split=sp, mode=args.mode, device=device,
                gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                python=platform.python_version(), system=platform.system(),
                cuda=torch.version.cuda, packages=package_versions(),
                sha256={q.relative_to(ROOT).as_posix(): hashlib.sha256(q.read_bytes()).hexdigest()
                        for q in paths}, jobs=jobs)
    print("Device:", device, info["gpu"], "| jobs:", len(jobs), flush=True)

    if args.mode == "check":
        from verify import run_checks
        run_checks(ROOT, f, raw, sp, cfg, device)
        return

    out = ROOT / "results" / args.mode
    (out / "jobs").mkdir(parents=True, exist_ok=True)
    manifest = out / "run.json"
    if manifest.exists() and read(manifest) != json.loads(json.dumps(info)):
        raise RuntimeError("Code, configuration or environment changed. "
                           "Use a fresh copy of the project to avoid mixing results.")
    write(manifest, info)

    files = []
    smoke = args.mode == "smoke"
    done = 0
    cache = {}
    for job in jobs:
        file = out / "jobs" / ("_".join(str(job[k]) for k in ("minutes", "stage", "fold", "arm", "seed")) + ".json")
        files.append(file)
        done += 1
        if file.exists():
            old = read(file)
            assert old["job"] == job and old["results"], "incomplete job file"
            continue
        fold = fold_name(job)
        minutes = job["minutes"]
        if minutes not in cache:
            cache[minutes] = m.pool(raw[:, :minutes])
        x = cache[minutes]
        parts = engine.partition(f, sp, cfg["groups_480"], fold)
        key = (minutes, fold)
        if key not in cache:
            tr = parts[0]
            cache[key] = m.rank(x[tr], f.n_count.to_numpy()[tr], f.group_id.to_numpy()[tr])
        rank = cache[key]
        print(f"[{done}/{len(jobs)}]", job, flush=True)
        meta, history, results = engine.fit(f, raw[:, :minutes], x, parts, rank, job["arm"],
                                            job["seed"], cfg, device, smoke, file)
        write(file, dict(job=job, meta=meta, history=history, results=results))
    summarize(out, files)
    print("COMPLETE", args.mode, len(files), flush=True)


if __name__ == "__main__":
    main()

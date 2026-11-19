#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.experiment_status import marker_path_for


REQUIRED_COLUMNS = [
    "epoch", "optimizer", "lr_schedule", "seed", "batch_size",
    "learning_rate", "train_loss", "test_accuracy", "gnorm",
]
NUMERIC_COLUMNS = [
    "epoch", "seed", "batch_size", "learning_rate",
    "train_loss", "test_accuracy", "gnorm",
]
OUTPUT_COLUMNS = REQUIRED_COLUMNS + ["source_path"]
OPTIMIZER_ORDER = ("SBPG", "SGD", "Adam")
SEEDS = (0, 1, 2)


def load_selection(path: Path, *, dataset: str, case: str) -> dict:
    with path.open(encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    if not isinstance(document, dict):
        raise ValueError(f"{path}: selection file must contain a YAML mapping")
    if document.get("dataset") != dataset or document.get("case") != case:
        raise ValueError(
            f"{path}: dataset/case mismatch "
            f"(file={document.get('dataset')!r}/{document.get('case')!r}, "
            f"expected={dataset!r}/{case!r})"
        )
    selected = document.get("selected")
    if not isinstance(selected, dict):
        raise ValueError(f"{path}: missing 'selected' mapping")
    return selected


def selected_schedule(selected: dict, optimizer: str, path: Path) -> str:
    schedule = selected.get(optimizer)
    if not isinstance(schedule, str):
        raise ValueError(f"{path}: no unique selected schedule for {optimizer}")
    return schedule


def read_csv(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"failed to read CSV {path}: {exc}") from exc

    if df.empty:
        raise ValueError(f"empty CSV is not a completed run: {path}")

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing required columns {missing}")

    df = df[REQUIRED_COLUMNS].copy()
    df["source_path"] = str(path)
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def collect_rows(
    csv_path: Path, optimizer: str, schedule: str, seed: int, epochs: int
) -> pd.DataFrame:
    df = read_csv(csv_path)
    rows = df[(df["optimizer"] == optimizer) & (df["lr_schedule"] == schedule)]
    label = f"{optimizer}/{schedule}/seed{seed} in {csv_path}"
    if rows.empty:
        raise ValueError(f"no rows for {label}")
    if not (rows["seed"] == seed).all():
        found = sorted(rows["seed"].dropna().unique().tolist())
        raise ValueError(f"unexpected seed values {found} for {label}")
    if rows["epoch"].isna().any():
        raise ValueError(f"non-numeric epoch for {label}")
    counts = rows["epoch"].astype(int).value_counts()
    duplicated = sorted(int(e) for e, n in counts.items() if n > 1)
    if duplicated:
        raise ValueError(f"duplicate epochs {duplicated[:10]} for {label}")
    expected = set(range(1, epochs + 1))
    present = set(int(e) for e in counts.index)
    missing = sorted(expected - present)
    extra = sorted(present - expected)
    if missing or extra:
        raise ValueError(
            f"epochs must be exactly 1..{epochs} for {label}: "
            f"missing={missing[:10]}, unexpected={extra[:10]}"
        )

    marker = marker_path_for(str(csv_path), optimizer, schedule, seed)
    if not marker.is_file():
        raise ValueError(f"missing completion marker: {marker}")
    return rows


def build_comparison(
    *,
    dataset: str,
    case: str,
    sbpg_run_dir: Path,
    baseline_selection_run_dir: Path,
    baseline_final_run_dir: Path,
    sbpg_selection: Path,
    epochs: int = 300,
) -> pd.DataFrame:
    sbpg_selected = load_selection(sbpg_selection, dataset=dataset, case=case)
    best_yaml = baseline_selection_run_dir / "best.yaml"
    baseline_selected = load_selection(best_yaml, dataset=dataset, case=case)
    schedules = {
        "SBPG": selected_schedule(sbpg_selected, "SBPG", sbpg_selection),
        "SGD": selected_schedule(baseline_selected, "SGD", best_yaml),
        "Adam": selected_schedule(baseline_selected, "Adam", best_yaml),
    }

    sources = {
        "SBPG": {seed: sbpg_run_dir / f"seed{seed}.csv" for seed in SEEDS},
    }
    for optimizer in ("SGD", "Adam"):
        sources[optimizer] = {
            0: baseline_selection_run_dir / "seed0.csv",
            1: baseline_final_run_dir / "seed1.csv",
            2: baseline_final_run_dir / "seed2.csv",
        }

    frames = [
        collect_rows(sources[optimizer][seed], optimizer, schedules[optimizer], seed, epochs)
        for optimizer in OPTIMIZER_ORDER
        for seed in SEEDS
    ]
    combined = pd.concat(frames, ignore_index=True)
    combined["epoch"] = combined["epoch"].astype(int)
    combined["seed"] = combined["seed"].astype(int)
    order = {name: index for index, name in enumerate(OPTIMIZER_ORDER)}
    combined = combined.sort_values(
        ["optimizer", "seed", "epoch"],
        key=lambda col: col.map(order) if col.name == "optimizer" else col,
        kind="stable",
    ).reset_index(drop=True)
    expected_rows = len(OPTIMIZER_ORDER) * len(SEEDS) * epochs
    if len(combined) != expected_rows:
        raise ValueError(f"expected {expected_rows} rows, got {len(combined)}")
    return combined[OUTPUT_COLUMNS]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a per-case comparison CSV of Best SBPG, SGD and Adam over seeds 0-2"
    )
    parser.add_argument("--dataset", choices=["cifar10", "cifar100"], required=True)
    parser.add_argument("--case", choices=["case1", "case2", "case3", "case4"], required=True)
    parser.add_argument("--sbpg_run_dir", type=Path, required=True)
    parser.add_argument("--baseline_selection_run_dir", type=Path, required=True)
    parser.add_argument("--baseline_final_run_dir", type=Path, required=True)
    parser.add_argument("--sbpg_selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=300)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    combined = build_comparison(
        dataset=args.dataset,
        case=args.case,
        sbpg_run_dir=args.sbpg_run_dir,
        baseline_selection_run_dir=args.baseline_selection_run_dir,
        baseline_final_run_dir=args.baseline_final_run_dir,
        sbpg_selection=args.sbpg_selection,
        epochs=args.epochs,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as handle:
        combined.to_csv(handle, index=False)
    print(f"wrote {len(combined)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

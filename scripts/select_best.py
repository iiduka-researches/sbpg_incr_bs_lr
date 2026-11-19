#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.case_spec import case_schedule_names


def final_rows(paths: list[Path], epoch: int = 300) -> list[dict[str, str]]:
    rows = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if int(row["epoch"]) == epoch:
                    rows.append(row)
    return rows


def condition_rows(
    rows: list[dict[str, str]],
    *,
    optimizer: str,
    schedules: tuple[str, ...],
    seeds: tuple[int, ...],
) -> dict[tuple[str, int], dict[str, str]]:
    expected = {(schedule, seed) for schedule in schedules for seed in seeds}
    matched: dict[tuple[str, int], dict[str, str]] = {}
    for row in rows:
        if row["optimizer"] != optimizer:
            continue
        key = (row["lr_schedule"], int(row["seed"]))
        if key not in expected:
            raise ValueError(f"unexpected epoch-300 condition for {optimizer}: {key}")
        if key in matched:
            raise ValueError(f"duplicate epoch-300 condition for {optimizer}: {key}")
        matched[key] = row
    missing = sorted(expected - set(matched))
    if missing:
        raise ValueError(f"missing epoch-300 conditions for {optimizer}: {missing}")
    return matched


def select_sbpg(rows: list[dict[str, str]], schedules: tuple[str, ...]) -> dict:
    matched = condition_rows(
        rows, optimizer="SBPG", schedules=schedules, seeds=(0, 1, 2)
    )
    scores = {}
    for schedule in schedules:
        selected_rows = [matched[(schedule, seed)] for seed in (0, 1, 2)]
        scores[schedule] = {
            "test_accuracy_mean": sum(float(row["test_accuracy"]) for row in selected_rows) / 3.0,
            "gnorm_mean": sum(float(row["gnorm"]) for row in selected_rows) / 3.0,
        }
    best_accuracy = max(score["test_accuracy_mean"] for score in scores.values())
    accuracy_winners = [name for name, score in scores.items() if score["test_accuracy_mean"] == best_accuracy]
    best_gnorm = min(scores[name]["gnorm_mean"] for name in accuracy_winners)
    winners = sorted(name for name in accuracy_winners if scores[name]["gnorm_mean"] == best_gnorm)
    return {"selected": winners[0] if len(winners) == 1 else None, "ties": winners, "scores": scores}


def select_baseline(
    rows: list[dict[str, str]], optimizer: str, schedules: tuple[str, ...]
) -> dict:
    matched = condition_rows(
        rows, optimizer=optimizer, schedules=schedules, seeds=(0,)
    )
    candidates = [
        (schedule, float(matched[(schedule, 0)]["test_accuracy"]), float(matched[(schedule, 0)]["train_loss"]))
        for schedule in schedules
    ]
    best_accuracy = max(item[1] for item in candidates)
    accuracy_winners = [item for item in candidates if item[1] == best_accuracy]
    best_loss = min(item[2] for item in accuracy_winners)
    winners = sorted(item[0] for item in accuracy_winners if item[2] == best_loss)
    selected = winners[0]
    result = {
        "selected": selected,
        "ties": winners,
        "test_accuracy": best_accuracy,
        "train_loss": best_loss,
    }
    if len(winners) > 1:
        result.update({
            "tie_break_applied": True,
            "tie_break_method": "schedule_name_lexicographical_order",
        })
        candidates = ", ".join(winners)
        print(
            f"WARNING: Tie detected for {optimizer}.\n"
            "Multiple schedules achieved identical test_accuracy and train_loss.\n"
            f"Selected by schedule-name lexicographical order: {selected}\n"
            f"Candidates: [{candidates}]",
            file=sys.stderr,
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Select final conditions from experiment CSV files")
    parser.add_argument("--kind", choices=["sbpg", "baseline"], required=True)
    parser.add_argument("--csv", type=Path, nargs="+", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--case", choices=["case1", "case2", "case3", "case4"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = final_rows(args.csv)
    schedules = case_schedule_names(args.case, 300)
    if args.kind == "sbpg":
        result = {"SBPG": select_sbpg(rows, schedules)}
        selected = {"SBPG": result["SBPG"]["selected"]}
    else:
        result = {
            name: select_baseline(rows, name, schedules)
            for name in ("SGD", "Adam")
        }
        selected = {name: value["selected"] for name, value in result.items()}
    document = {"dataset": args.dataset, "case": args.case, "epoch": 300, "selected": selected, "details": result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(document, handle, sort_keys=False)
    temporary.replace(args.output)
    print(yaml.safe_dump(document, sort_keys=False), end="")
    return 2 if any(value is None for value in selected.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import csv
import os
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Mapping


CSV_COLUMNS = [
    "epoch",
    "optimizer",
    "lr_schedule",
    "seed",
    "batch_size",
    "learning_rate",
    "train_loss",
    "test_accuracy",
    "gnorm",
]


@dataclass
class EpochRow:
    epoch: int
    optimizer: str
    lr_schedule: str
    seed: int
    batch_size: int
    learning_rate: float
    train_loss: float
    test_accuracy: float
    gnorm: float

    def as_dict(self) -> Dict[str, object]:
        return {
            "epoch": self.epoch,
            "optimizer": self.optimizer,
            "lr_schedule": self.lr_schedule,
            "seed": self.seed,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "train_loss": self.train_loss,
            "test_accuracy": self.test_accuracy,
            "gnorm": self.gnorm,
        }


def append_rows(csv_path: str, rows: List[EpochRow]) -> None:
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    file_exists = os.path.exists(csv_path)

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        for r in rows:
            writer.writerow(r.as_dict())


def append_rows_atomic(
    csv_path: str,
    rows: List[EpochRow | Mapping[str, object]],
) -> None:
    destination = Path(csv_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing_rows: List[Dict[str, str]] = []

    if destination.exists():
        with destination.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != CSV_COLUMNS:
                raise ValueError(
                    f"CSV schema mismatch in {csv_path}: "
                    f"{reader.fieldnames!r} != {CSV_COLUMNS!r}"
                )
            existing_rows = list(reader)

    temporary = destination.with_name(f"{destination.name}.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(existing_rows)
            for row in rows:
                writer.writerow(
                    row.as_dict() if isinstance(row, EpochRow) else dict(row)
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def condition_rows(
    csv_path: str,
    *,
    optimizer: str,
    lr_schedule: str,
    seed: int,
) -> List[Dict[str, str]]:
    if not os.path.exists(csv_path):
        return []

    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != CSV_COLUMNS:
            raise ValueError(
                f"CSV schema mismatch in {csv_path}: "
                f"{reader.fieldnames!r} != {CSV_COLUMNS!r}"
            )
        matched = []
        for row_number, row in enumerate(reader, start=2):
            try:
                row_seed = int(row["seed"])
                int(row["epoch"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"invalid seed/epoch at {csv_path}:{row_number}"
                ) from error
            if (
                row["optimizer"] == optimizer
                and row["lr_schedule"] == lr_schedule
                and row_seed == seed
            ):
                matched.append(row)
        return matched


def condition_epochs(
    csv_path: str,
    *,
    optimizer: str,
    lr_schedule: str,
    seed: int,
) -> List[int]:
    return [
        int(row["epoch"])
        for row in condition_rows(
            csv_path,
            optimizer=optimizer,
            lr_schedule=lr_schedule,
            seed=seed,
        )
    ]


def validate_new_condition_csv(
    csv_path: str,
    *,
    optimizer: str,
    lr_schedule: str,
    seed: int,
) -> None:
    epochs = condition_epochs(
        csv_path,
        optimizer=optimizer,
        lr_schedule=lr_schedule,
        seed=seed,
    )
    if epochs:
        raise FileExistsError(
            "CSV already contains results for this condition; "
            "use --resume only with a matching checkpoint: "
            f"optimizer={optimizer}, schedule={lr_schedule}, seed={seed}, "
            f"epochs={epochs}"
        )


def validate_resume_csv(
    csv_path: str,
    *,
    optimizer: str,
    lr_schedule: str,
    seed: int,
    completed_epoch: int,
) -> None:
    epochs = condition_epochs(
        csv_path,
        optimizer=optimizer,
        lr_schedule=lr_schedule,
        seed=seed,
    )
    expected = list(range(1, completed_epoch + 1))
    if epochs != expected:
        raise ValueError(
            "checkpoint and CSV are inconsistent for resume: "
            f"optimizer={optimizer}, schedule={lr_schedule}, seed={seed}, "
            f"checkpoint_completed_epoch={completed_epoch}, csv_epochs={epochs}, "
            f"expected_csv_epochs={expected}"
        )

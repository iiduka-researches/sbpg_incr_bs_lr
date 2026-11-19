from __future__ import annotations

import json
import os
import re
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

from utils import LAMBDA2, SBPG_R


SEPARATOR = "=" * 50


def _timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _safe_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def status_root_for(output_csv: str) -> Path:
    csv_path = Path(output_csv)
    return csv_path.parent / f"{csv_path.stem}_status"


def marker_path_for(
    output_csv: str,
    optimizer: str,
    schedule: str,
    seed: int,
) -> Path:
    condition = _safe_component(
        f"{optimizer.lower()}_{schedule}_seed{seed}"
    )
    return status_root_for(output_csv) / condition / "COMPLETED"


def checkpoint_path_for(
    output_csv: str,
    optimizer: str,
    schedule: str,
    seed: int,
) -> Path:
    return marker_path_for(output_csv, optimizer, schedule, seed).with_name(
        "checkpoint.pt"
    )


def read_completion_marker(marker_path: str | Path) -> dict[str, Any]:
    path = Path(marker_path)
    with path.open(encoding="utf-8") as handle:
        marker = json.load(handle)
    if not isinstance(marker, dict):
        raise ValueError(f"completion marker must contain a JSON object: {path}")
    return marker


def validate_completion_marker(
    marker: Mapping[str, Any],
    *,
    experiment_config: Mapping[str, Any],
    completed_epochs: int,
    output_csv: str,
    checkpoint_path: str,
) -> None:
    differences = []
    if marker.get("completed_epochs") != completed_epochs:
        differences.append(
            "completed_epochs: "
            f"marker={marker.get('completed_epochs')!r}, "
            f"checkpoint={completed_epochs!r}"
        )
    if marker.get("output_csv") != output_csv:
        differences.append(
            f"output_csv: marker={marker.get('output_csv')!r}, current={output_csv!r}"
        )
    if marker.get("checkpoint_path") != checkpoint_path:
        differences.append(
            "checkpoint_path: "
            f"marker={marker.get('checkpoint_path')!r}, current={checkpoint_path!r}"
        )
    marker_config = marker.get("experiment_config")
    if marker_config != dict(experiment_config):
        differences.append("experiment_config does not match the current experiment")
    if differences:
        raise ValueError(
            "completion marker mismatch:\n  " + "\n  ".join(differences)
        )


@dataclass
class ExperimentStatus:
    optimizer: str
    schedule: str
    seed: int
    batch_size: int
    planned_epochs: int
    initial_lr: float
    delta: float
    output_csv: str
    checkpoint_path: Optional[str] = None
    completed_epochs: int = 0
    experiment_config: Optional[Mapping[str, Any]] = None
    resumed: bool = False

    def __post_init__(self) -> None:
        self.started_at = _timestamp()
        self._started_monotonic = time.perf_counter()
        self.marker_path = marker_path_for(
            self.output_csv,
            self.optimizer,
            self.schedule,
            self.seed,
        )

    @property
    def checkpoint_display(self) -> str:
        return self.checkpoint_path or "<not configured>"

    def start(self) -> None:
        self.marker_path.unlink(missing_ok=True)
        print(SEPARATOR, flush=True)
        print("Experiment resumed" if self.resumed else "Experiment started", flush=True)
        print(f"Started at  : {self.started_at}", flush=True)
        print(f"Optimizer   : {self.optimizer}", flush=True)
        print(f"Schedule    : {self.schedule}", flush=True)
        print(f"Seed        : {self.seed}", flush=True)
        print(f"Epochs      : {self.planned_epochs}", flush=True)
        print(f"Batch size  : {self.batch_size}", flush=True)
        print(f"Initial LR  : {self.initial_lr}", flush=True)
        print(f"lambda2     : {LAMBDA2}", flush=True)
        print(f"r           : {SBPG_R}", flush=True)
        print(f"delta       : {self.delta}", flush=True)
        print(f"Output CSV  : {self.output_csv}", flush=True)
        print(f"Checkpoint  : {self.checkpoint_display}", flush=True)
        print(SEPARATOR, flush=True)

    def mark_epoch_completed(self, epoch: int) -> None:
        self.completed_epochs = epoch

    def complete(self) -> None:
        if self.completed_epochs != self.planned_epochs:
            raise RuntimeError(
                "Experiment ended without completing all planned epochs: "
                f"{self.completed_epochs} / {self.planned_epochs}"
            )

        finished_at = _timestamp()
        elapsed_seconds = time.perf_counter() - self._started_monotonic
        marker = {
            "finished_at": finished_at,
            "optimizer": self.optimizer,
            "schedule": self.schedule,
            "seed": self.seed,
            "completed_epochs": self.completed_epochs,
            "output_csv": self.output_csv,
            "checkpoint_path": self.checkpoint_path,
            "experiment_config": dict(self.experiment_config or {}),
        }
        self.marker_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.marker_path.with_name("COMPLETED.tmp")
        with temporary_path.open("w", encoding="utf-8") as handle:
            json.dump(marker, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, self.marker_path)

        print(SEPARATOR, flush=True)
        print("Experiment completed successfully", flush=True)
        print(f"Finished at : {finished_at}", flush=True)
        print(f"Optimizer   : {self.optimizer}", flush=True)
        print(f"Schedule    : {self.schedule}", flush=True)
        print(f"Seed        : {self.seed}", flush=True)
        print(
            f"Epochs      : {self.completed_epochs} / {self.planned_epochs}",
            flush=True,
        )
        print(f"Output CSV  : {self.output_csv}", flush=True)
        print(f"Checkpoint  : {self.checkpoint_display}", flush=True)
        print(f"Marker      : {self.marker_path}", flush=True)
        print(f"Elapsed     : {elapsed_seconds:.2f} seconds", flush=True)
        print(SEPARATOR, flush=True)

    def fail(self, error: BaseException) -> None:
        self.marker_path.unlink(missing_ok=True)
        self.marker_path.with_name("COMPLETED.tmp").unlink(missing_ok=True)
        failed_at = _timestamp()
        latest_checkpoint = (
            self.checkpoint_path
            if self.checkpoint_path and Path(self.checkpoint_path).is_file()
            else "<none available>"
        )
        print(SEPARATOR, flush=True)
        print("Experiment failed", flush=True)
        print(f"Failed at   : {failed_at}", flush=True)
        print(f"Optimizer   : {self.optimizer}", flush=True)
        print(f"Schedule    : {self.schedule}", flush=True)
        print(f"Seed        : {self.seed}", flush=True)
        print(f"Last epoch  : {self.completed_epochs}", flush=True)
        print(
            f"Exception   : {type(error).__name__}: {error}",
            flush=True,
        )
        print(f"Checkpoint  : {latest_checkpoint}", flush=True)
        print("Traceback:", flush=True)
        traceback.print_exc()
        print(SEPARATOR, flush=True)


@contextmanager
def track_experiment(status: ExperimentStatus) -> Iterator[ExperimentStatus]:
    status.start()
    try:
        yield status
        status.complete()
    except BaseException as error:
        status.fail(error)
        raise

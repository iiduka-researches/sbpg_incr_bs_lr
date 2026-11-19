from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
import yaml

from scripts.build_comparison import OUTPUT_COLUMNS, main as build_comparison_main
from utils.experiment_status import marker_path_for


EPOCHS = 3
SCHEDULES = {"SBPG": "case1_cosine", "SGD": "case1_cosine", "Adam": "case1_diminishing"}
OTHER_SCHEDULE = "case1_constant"


def _write_csv(
    path: Path,
    rows: list[tuple[str, str, int, int]],
    *,
    full_grad_norm: bool = False,
) -> None:
    header = "epoch,optimizer,lr_schedule,seed,batch_size,learning_rate,train_loss,test_accuracy,gnorm"
    if full_grad_norm:
        header += ",full_grad_norm"
    lines = [header]
    for optimizer, schedule, seed, epoch in rows:
        line = f"{epoch},{optimizer},{schedule},{seed},128,0.1,1.0,{50 + epoch},0.5"
        if full_grad_norm:
            line += ",9.9"
        lines.append(line)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _mark_completed(csv_path: Path, optimizer: str, schedule: str, seed: int) -> None:
    marker = marker_path_for(str(csv_path), optimizer, schedule, seed)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{}\n", encoding="utf-8")


def _epochs(optimizer: str, schedule: str, seed: int) -> list[tuple[str, str, int, int]]:
    return [(optimizer, schedule, seed, epoch) for epoch in range(1, EPOCHS + 1)]


class BuildComparisonTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = TemporaryDirectory()
        self.root = Path(self._temporary.name)
        self.sbpg_dir = self.root / "sbpg" / "run_001"
        self.selection_dir = self.root / "baseline-selection" / "run_001"
        self.final_dir = self.root / "baseline-final" / "run_001"
        self.sbpg_selection = self.root / "selection" / "cifar10_case1_sbpg.yaml"
        self.output = self.root / "comparison" / "cifar10_case1.csv"
        self._write_yaml(self.sbpg_selection, {"SBPG": SCHEDULES["SBPG"]})
        self._write_yaml(
            self.selection_dir / "best.yaml",
            {"SGD": SCHEDULES["SGD"], "Adam": SCHEDULES["Adam"]},
        )

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def _write_yaml(self, path: Path, selected: dict, *, dataset: str = "cifar10", case: str = "case1") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        document = {"dataset": dataset, "case": case, "epoch": 300, "selected": selected}
        path.write_text(yaml.safe_dump(document), encoding="utf-8")

    def _write_runs(self, *, full_grad_norm: bool = False, skip_marker=None, rows_override=None) -> None:
        layout = {
            self.sbpg_dir / "seed0.csv": [("SBPG", 0)],
            self.sbpg_dir / "seed1.csv": [("SBPG", 1)],
            self.sbpg_dir / "seed2.csv": [("SBPG", 2)],
            self.selection_dir / "seed0.csv": [("SGD", 0), ("Adam", 0)],
            self.final_dir / "seed1.csv": [("SGD", 1), ("Adam", 1)],
            self.final_dir / "seed2.csv": [("SGD", 2), ("Adam", 2)],
        }
        for csv_path, conditions in layout.items():
            rows = []
            for optimizer, seed in conditions:
                if rows_override is not None and (optimizer, seed) in rows_override:
                    rows.extend(rows_override[(optimizer, seed)])
                else:
                    rows.extend(_epochs(optimizer, SCHEDULES[optimizer], seed))
                # A non-selected schedule in the same CSV must be ignored.
                rows.extend(_epochs(optimizer, OTHER_SCHEDULE, seed))
                if (optimizer, seed) != skip_marker:
                    _mark_completed(csv_path, optimizer, SCHEDULES[optimizer], seed)
            _write_csv(csv_path, rows, full_grad_norm=full_grad_norm and csv_path.parent == self.sbpg_dir)

    def _run(self) -> int:
        argv = [
            "build_comparison.py",
            "--dataset", "cifar10", "--case", "case1",
            "--sbpg_run_dir", str(self.sbpg_dir),
            "--baseline_selection_run_dir", str(self.selection_dir),
            "--baseline_final_run_dir", str(self.final_dir),
            "--sbpg_selection", str(self.sbpg_selection),
            "--output", str(self.output),
            "--epochs", str(EPOCHS),
        ]
        with patch("sys.argv", argv):
            return build_comparison_main()

    def test_builds_sorted_long_csv(self) -> None:
        self._write_runs()
        self.assertEqual(self._run(), 0)
        df = pd.read_csv(self.output)
        self.assertEqual(list(df.columns), OUTPUT_COLUMNS)
        self.assertEqual(len(df), 3 * 3 * EPOCHS)
        expected_keys = [
            (optimizer, seed, epoch)
            for optimizer in ("SBPG", "SGD", "Adam")
            for seed in (0, 1, 2)
            for epoch in range(1, EPOCHS + 1)
        ]
        self.assertEqual(list(zip(df["optimizer"], df["seed"], df["epoch"])), expected_keys)
        for optimizer, schedule in SCHEDULES.items():
            self.assertEqual(set(df.loc[df["optimizer"] == optimizer, "lr_schedule"]), {schedule})
        sgd_seed1 = df[(df["optimizer"] == "SGD") & (df["seed"] == 1)]
        self.assertEqual(set(sgd_seed1["source_path"]), {str(self.final_dir / "seed1.csv")})
        adam_seed0 = df[(df["optimizer"] == "Adam") & (df["seed"] == 0)]
        self.assertEqual(set(adam_seed0["source_path"]), {str(self.selection_dir / "seed0.csv")})

    def test_full_grad_norm_column_is_read_but_not_written(self) -> None:
        self._write_runs(full_grad_norm=True)
        self.assertEqual(self._run(), 0)
        df = pd.read_csv(self.output)
        self.assertNotIn("full_grad_norm", df.columns)
        self.assertEqual(len(df), 3 * 3 * EPOCHS)

    def test_missing_epoch_fails(self) -> None:
        rows = [("SGD", SCHEDULES["SGD"], 1, epoch) for epoch in (1, 3)]
        self._write_runs(rows_override={("SGD", 1): rows})
        with self.assertRaisesRegex(ValueError, "missing=\\[2\\]"):
            self._run()
        self.assertFalse(self.output.exists())

    def test_duplicate_epoch_fails(self) -> None:
        rows = _epochs("SBPG", SCHEDULES["SBPG"], 2) + [("SBPG", SCHEDULES["SBPG"], 2, 2)]
        self._write_runs(rows_override={("SBPG", 2): rows})
        with self.assertRaisesRegex(ValueError, "duplicate epochs \\[2\\]"):
            self._run()
        self.assertFalse(self.output.exists())

    def test_missing_seed_fails(self) -> None:
        self._write_runs(rows_override={("Adam", 2): []})
        with self.assertRaisesRegex(ValueError, "no rows for Adam/case1_diminishing/seed2"):
            self._run()
        self.assertFalse(self.output.exists())

    def test_missing_completed_marker_fails(self) -> None:
        self._write_runs(skip_marker=("Adam", 0))
        with self.assertRaisesRegex(ValueError, "missing completion marker"):
            self._run()
        self.assertFalse(self.output.exists())

    def test_baseline_dataset_case_mismatch_fails(self) -> None:
        self._write_runs()
        self._write_yaml(
            self.selection_dir / "best.yaml",
            {"SGD": SCHEDULES["SGD"], "Adam": SCHEDULES["Adam"]},
            dataset="cifar100",
        )
        with self.assertRaisesRegex(ValueError, "dataset/case mismatch"):
            self._run()
        self.assertFalse(self.output.exists())

    def test_sbpg_selection_dataset_case_mismatch_fails(self) -> None:
        self._write_runs()
        self._write_yaml(self.sbpg_selection, {"SBPG": SCHEDULES["SBPG"]}, case="case2")
        with self.assertRaisesRegex(ValueError, "dataset/case mismatch"):
            self._run()
        self.assertFalse(self.output.exists())

    def test_existing_output_fails(self) -> None:
        self._write_runs()
        self.output.parent.mkdir(parents=True)
        self.output.write_text("keep\n", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self._run()
        self.assertEqual(self.output.read_text(encoding="utf-8"), "keep\n")


if __name__ == "__main__":
    unittest.main()

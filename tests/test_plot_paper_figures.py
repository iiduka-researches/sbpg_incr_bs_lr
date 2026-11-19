from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.plot_paper_figures import main as plot_main, min_gnorm_stats
from utils.case_spec import case_schedule_names
from utils.experiment_status import marker_path_for


EPOCHS = 4
CASE = "case1"
HEADER = "epoch,optimizer,lr_schedule,seed,batch_size,learning_rate,train_loss,test_accuracy,gnorm"


def _row(epoch: int, optimizer: str, schedule: str, seed: int, *, lr: float = 0.1, batch_size: int = 128) -> str:
    return (
        f"{epoch},{optimizer},{schedule},{seed},{batch_size},{lr / epoch},"
        f"{1.0 / epoch + seed * 0.1},{50 + epoch + seed},{2.0 / epoch + seed * 0.2}"
    )


class MinGnormStatsTest(unittest.TestCase):
    def test_mean_is_taken_before_running_minimum(self) -> None:
        values = np.array([
            [3.0, 1.0, 4.0, 2.0, 1.0],
            [1.0, 5.0, 2.0, 6.0, 1.0],
            [2.0, 3.0, 6.0, 1.0, 1.0],
        ])
        line, lower, upper = min_gnorm_stats(values)
        # Seed means are [2, 3, 4, 3, 1]; their running minimum:
        np.testing.assert_allclose(line, [2.0, 2.0, 2.0, 2.0, 1.0])
        # Seed minima [1, 1, 2, 1, 1] and maxima [3, 5, 6, 6, 1], each running-minimized:
        np.testing.assert_allclose(lower, [1.0, 1.0, 1.0, 1.0, 1.0])
        np.testing.assert_allclose(upper, [3.0, 3.0, 3.0, 3.0, 1.0])
        self.assertTrue((lower <= line).all() and (line <= upper).all())
        per_seed_then_mean = np.minimum.accumulate(values, axis=1).mean(axis=0)
        self.assertFalse(np.allclose(line, per_seed_then_mean))
        for series in (line, lower, upper):
            self.assertTrue((np.diff(series) <= 0).all())

    def test_nan_fails(self) -> None:
        values = np.array([[1.0, np.nan], [1.0, 2.0], [1.0, 2.0]])
        with self.assertRaisesRegex(ValueError, "NaN"):
            min_gnorm_stats(values)


class PlotPaperFiguresTest(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = TemporaryDirectory()
        self.root = Path(self._temporary.name)
        self.run_dir = self.root / "sbpg" / "run_001"
        self.comparison_csv = self.root / "comparison" / "cifar10_case1.csv"
        self.out_dir = self.root / "figures" / "cifar10_case1"
        self.schedules = case_schedule_names(CASE, 300)

    def tearDown(self) -> None:
        self._temporary.cleanup()

    def _write_sbpg_runs(self, *, override=None, skip_marker=None) -> None:
        self.run_dir.mkdir(parents=True)
        for seed in (0, 1, 2):
            csv_path = self.run_dir / f"seed{seed}.csv"
            lines = [HEADER]
            for schedule in self.schedules:
                for epoch in range(1, EPOCHS + 1):
                    key = (schedule, seed, epoch)
                    if override is not None and key in override:
                        if override[key] is not None:
                            lines.append(override[key])
                        continue
                    lines.append(_row(epoch, "SBPG", schedule, seed))
                if (schedule, seed) != skip_marker:
                    marker = marker_path_for(str(csv_path), "SBPG", schedule, seed)
                    marker.parent.mkdir(parents=True, exist_ok=True)
                    marker.write_text("{}\n", encoding="utf-8")
            csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _write_comparison(self) -> None:
        self.comparison_csv.parent.mkdir(parents=True)
        lines = [HEADER + ",source_path"]
        chosen = {"SBPG": "case1_cosine", "SGD": "case1_cosine", "Adam": "case1_diminishing"}
        for optimizer, schedule in chosen.items():
            for seed in (0, 1, 2):
                for epoch in range(1, EPOCHS + 1):
                    lines.append(_row(epoch, optimizer, schedule, seed) + ",x.csv")
        self.comparison_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _run(self, *extra: str) -> int:
        argv = [
            "plot_paper_figures.py",
            "--dataset", "cifar10", "--case", CASE,
            "--sbpg_run_dir", str(self.run_dir),
            "--comparison_csv", str(self.comparison_csv),
            "--out_dir", str(self.out_dir),
            "--epochs", str(EPOCHS),
            *extra,
        ]
        with patch("sys.argv", argv):
            return plot_main()

    def _expected_outputs(self) -> list[Path]:
        return [
            self.out_dir / "sbpg_schedules" / f"{name}.pdf"
            for name in ("scheduler", "gnorm", "train_loss", "test_accuracy")
        ] + [
            self.out_dir / "comparison" / f"{name}.pdf"
            for name in ("train_loss", "test_accuracy")
        ]

    def _assert_six_pdf_files(self) -> None:
        for path in self._expected_outputs():
            self.assertTrue(path.is_file(), path)
            content = path.read_bytes()
            self.assertTrue(content.startswith(b"%PDF-"), path)
            # No Type 3 fonts (TeX text is embedded as Type 1).
            self.assertNotIn(b"/Type3", content, path)
        written = sorted(self.out_dir.rglob("*"))
        self.assertEqual(sorted(p for p in written if p.is_file()), sorted(self._expected_outputs()))

    def test_writes_six_pdf_files(self) -> None:
        self._write_sbpg_runs()
        self._write_comparison()
        self.assertEqual(self._run(), 0)
        self._assert_six_pdf_files()

    def test_check_writes_six_pdf_files(self) -> None:
        self._write_sbpg_runs()
        self._write_comparison()
        self.assertEqual(self._run("--check"), 0)
        self._assert_six_pdf_files()

    def test_learning_rate_differing_between_seeds_fails(self) -> None:
        schedule = self.schedules[0]
        override = {(schedule, 1, 2): _row(2, "SBPG", schedule, 1, lr=0.2)}
        self._write_sbpg_runs(override=override)
        self._write_comparison()
        with self.assertRaisesRegex(ValueError, "learning_rate .* differs between seeds"):
            self._run()

    def test_batch_size_differing_between_seeds_fails(self) -> None:
        schedule = self.schedules[1]
        override = {(schedule, 2, 3): _row(3, "SBPG", schedule, 2, batch_size=256)}
        self._write_sbpg_runs(override=override)
        self._write_comparison()
        with self.assertRaisesRegex(ValueError, "batch_size .* differs between seeds"):
            self._run()

    def test_missing_epoch_fails(self) -> None:
        self._write_sbpg_runs(override={(self.schedules[2], 0, 3): None})
        self._write_comparison()
        with self.assertRaisesRegex(ValueError, "missing=\\[3\\]"):
            self._run()

    def test_missing_completed_marker_fails(self) -> None:
        self._write_sbpg_runs(skip_marker=(self.schedules[3], 2))
        self._write_comparison()
        with self.assertRaisesRegex(ValueError, "missing completion marker"):
            self._run()

    def test_existing_output_without_overwrite_fails(self) -> None:
        self._write_sbpg_runs()
        self._write_comparison()
        existing = self.out_dir / "comparison" / "train_loss.pdf"
        existing.parent.mkdir(parents=True)
        existing.write_text("keep\n", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self._run()
        self.assertEqual(existing.read_text(encoding="utf-8"), "keep\n")
        self.assertFalse((self.out_dir / "sbpg_schedules").exists())
        self.assertEqual(self._run("--overwrite"), 0)
        self.assertTrue(existing.read_bytes().startswith(b"%PDF-"))


if __name__ == "__main__":
    unittest.main()

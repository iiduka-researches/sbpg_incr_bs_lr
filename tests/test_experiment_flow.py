from __future__ import annotations

import json
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from scripts.run_experiment import (
    build_baseline_selection_command,
    build_command,
    load_config,
    main as run_experiment_main,
    validate_config,
)
from scripts.select_best import main as select_best_main
from scripts.select_best import select_baseline, select_sbpg
from utils.case_spec import case_schedule_names


def _rows(optimizer: str, case: str, seeds: tuple[int, ...]) -> list[dict[str, str]]:
    rows = []
    for index, schedule in enumerate(case_schedule_names(case, 300)):
        for seed in seeds:
            rows.append({
                "epoch": "300", "optimizer": optimizer,
                "lr_schedule": schedule, "seed": str(seed),
                "test_accuracy": str(80.0 + index),
                "train_loss": str(10.0 - index),
                "gnorm": str(5.0 - index),
            })
    return rows


class ExperimentFlowTests(unittest.TestCase):
    def test_all_case_configs_validate(self) -> None:
        root = Path(__file__).resolve().parents[1]
        paths = sorted((root / "configs" / "experiments").glob("*case[1-4]*.yaml"))
        for path in paths:
            config = load_config(path)
            validate_config(config)
            if config.get("experiment_step") == "baseline-selection":
                self.assertEqual(config["seeds"], [0])

    def test_baseline_final_commands_only_use_seeds_one_and_two(self) -> None:
        config = {
            "dataset": "cifar10", "model": "resnet18_cifar",
            "mode": "case1", "experiment_step": "baseline-final",
            "epochs": 300, "seeds": [1, 2],
            "selection_file": "best.yaml", "results_dir": "results/final",
        }
        validate_config(config)
        commands = [build_command(config, seed, Path(f"results/final/seed{seed}.csv")) for seed in config["seeds"]]
        self.assertEqual({command[command.index("--seed") + 1] for command in commands}, {"1", "2"})

    def test_selection_rejects_missing_and_duplicate_conditions(self) -> None:
        schedules = case_schedule_names("case1", 300)
        rows = _rows("SGD", "case1", (0,))
        with self.assertRaisesRegex(ValueError, "missing"):
            select_baseline(rows[:-1], "SGD", schedules)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            select_baseline(rows + [dict(rows[0])], "SGD", schedules)

    def test_sbpg_selection_accuracy_then_gnorm_then_tie(self) -> None:
        schedules = case_schedule_names("case3", 300)
        rows = _rows("SBPG", "case3", (0, 1, 2))
        self.assertEqual(select_sbpg(rows, schedules)["selected"], schedules[-1])

        for row in rows:
            row["test_accuracy"] = "90"
            row["gnorm"] = "2" if row["lr_schedule"] == schedules[1] else "3"
        self.assertEqual(select_sbpg(rows, schedules)["selected"], schedules[1])

        for row in rows:
            row["gnorm"] = "2"
        result = select_sbpg(rows, schedules)
        self.assertIsNone(result["selected"])
        self.assertEqual(result["ties"], sorted(schedules))

    def test_baseline_selection_accuracy_then_loss_then_name(self) -> None:
        schedules = case_schedule_names("case1", 300)
        rows = _rows("Adam", "case1", (0,))
        for row in rows:
            row.pop("gnorm")
        for row in rows:
            row["test_accuracy"] = "90"
            row["train_loss"] = "1" if row["lr_schedule"] == schedules[1] else "2"
        result = select_baseline(rows, "Adam", schedules)
        self.assertEqual(result["selected"], schedules[1])
        self.assertNotIn("tie_break_applied", result)
        self.assertNotIn("tie_break_method", result)
        for row in rows:
            row["train_loss"] = "1"
        result = select_baseline(rows, "Adam", schedules)
        self.assertEqual(result["selected"], sorted(schedules)[0])
        self.assertEqual(result["ties"], sorted(schedules))
        self.assertTrue(result["tie_break_applied"])
        self.assertEqual(
            result["tie_break_method"],
            "schedule_name_lexicographical_order",
        )

    def test_baseline_tie_break_is_written_to_yaml(self) -> None:
        schedules = case_schedule_names("case1", 300)
        fieldnames = [
            "epoch", "optimizer", "lr_schedule", "seed",
            "test_accuracy", "train_loss", "gnorm",
        ]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            csv_path = root / "seed0.csv"
            lines = [",".join(fieldnames)]
            for optimizer in ("SGD", "Adam"):
                for schedule in schedules:
                    lines.append(",".join([
                        "300", optimizer, schedule, "0", "90", "1", "2",
                    ]))
            csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            output_path = root / "best.yaml"
            argv = [
                "select_best.py", "--kind", "baseline", "--csv", str(csv_path),
                "--dataset", "cifar10", "--case", "case1",
                "--output", str(output_path),
            ]
            with patch("sys.argv", argv):
                self.assertEqual(select_best_main(), 0)

            document = yaml.safe_load(output_path.read_text(encoding="utf-8"))
            for optimizer in ("SGD", "Adam"):
                details = document["details"][optimizer]
                self.assertEqual(details["selected"], sorted(schedules)[0])
                self.assertTrue(details["tie_break_applied"])
                self.assertEqual(
                    details["tie_break_method"],
                    "schedule_name_lexicographical_order",
                )

    def test_runner_invokes_selection_after_baseline_selection(self) -> None:
        config = {
            "dataset": "cifar100",
            "model": "resnet18_cifar",
            "mode": "case2",
            "experiment_step": "baseline-selection",
            "epochs": 300,
            "seeds": [0],
            "results_dir": "results/test-selection",
        }
        args = Namespace(
            config=Path("unused.yaml"), dry_run=False, overwrite=False, resume=False,
            allow_debug_limits=False,
        )
        with (
            patch("scripts.run_experiment.parse_args", return_value=args),
            patch("scripts.run_experiment.load_config", return_value=config),
            patch("scripts.run_experiment.write_run_metadata"),
            patch("scripts.run_experiment.subprocess.run") as run,
        ):
            run.return_value.returncode = 0
            self.assertEqual(run_experiment_main(), 0)

        self.assertEqual(run.call_count, 2)
        expected = build_baseline_selection_command(
            config, Path(config["results_dir"])
        )
        self.assertEqual(run.call_args_list[1].args[0], expected)

    def test_existing_csv_is_rejected_without_resume(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {
                "seeds": [0],
                "results_dir": str(root / "run"),
                "mode": "single",
            }
            config_path = root / "config.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            results_dir = Path(config["results_dir"])
            results_dir.mkdir()
            (results_dir / "seed0.csv").touch()
            args = Namespace(
                config=config_path, dry_run=False, overwrite=False, resume=False,
                allow_debug_limits=False,
            )
            with patch("scripts.run_experiment.parse_args", return_value=args):
                with self.assertRaisesRegex(FileExistsError, "result CSV"):
                    run_experiment_main()

    def test_resume_preserves_parent_files_and_reaches_every_seed(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            results_dir = root / "run"
            config = {
                "dataset": "cifar10",
                "model": "resnet18_cifar",
                "mode": "single",
                "experiment_step": "sbpg",
                "epochs": 300,
                "seeds": [0, 1, 2],
                "results_dir": str(results_dir),
            }
            config_path = root / "source.yaml"
            config_text = yaml.safe_dump(config, sort_keys=False)
            config_path.write_text(config_text, encoding="utf-8")
            results_dir.mkdir()
            saved_config = results_dir / "config.yaml"
            saved_config.write_text(config_text, encoding="utf-8")
            metadata = {
                "seeds": [0, 1, 2],
                "results_dir": str(results_dir),
                "dataset": "cifar10",
                "model": "resnet18_cifar",
                "mode": "single",
                "experiment_step": "sbpg",
                "created_at_utc": "preserve-me",
                "expected_conditions": [],
            }
            metadata_path = results_dir / "metadata.json"
            metadata_text = json.dumps(metadata)
            metadata_path.write_text(metadata_text, encoding="utf-8")
            (results_dir / "seed0.csv").touch()
            args = Namespace(
                config=config_path, dry_run=False, overwrite=False, resume=True,
                allow_debug_limits=False,
            )
            with (
                patch("scripts.run_experiment.parse_args", return_value=args),
                patch("scripts.run_experiment.write_run_metadata") as write_metadata,
                patch(
                    "scripts.run_experiment.run_resume_preflight",
                    return_value=(0, []),
                ) as preflight,
                patch("scripts.run_experiment.subprocess.run") as run,
            ):
                run.return_value.returncode = 0
                self.assertEqual(run_experiment_main(), 0)

            write_metadata.assert_not_called()
            preflight.assert_called_once()
            self.assertEqual(run.call_count, 3)
            for seed, call in enumerate(run.call_args_list):
                command = call.args[0]
                self.assertIn("--resume", command)
                self.assertEqual(command[command.index("--seed") + 1], str(seed))
            self.assertEqual(saved_config.read_text(encoding="utf-8"), config_text)
            self.assertEqual(metadata_path.read_text(encoding="utf-8"), metadata_text)

    def test_resume_and_overwrite_are_mutually_exclusive(self) -> None:
        args = Namespace(
            config=Path("unused.yaml"), dry_run=False, overwrite=True, resume=True,
            allow_debug_limits=False,
        )
        with patch("scripts.run_experiment.parse_args", return_value=args):
            with self.assertRaisesRegex(ValueError, "cannot be used together"):
                run_experiment_main()

    def test_resume_is_not_a_config_key(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown config key"):
            validate_config({
                "seeds": [0],
                "results_dir": "results/run",
                "resume": True,
            })


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import main as training_main


class PreflightTests(unittest.TestCase):
    def test_run_one_condition_records_resume_without_training(self) -> None:
        status = SimpleNamespace(
            optimizer="SBPG",
            schedule="case1_constant",
            seed=0,
            completed_epochs=137,
            checkpoint_path="checkpoint.pt",
        )
        original_preflight = training_main.args.preflight
        original_conditions = training_main.preflight_conditions
        original_csv_path = training_main.csv_path
        training_main.args.preflight = True
        training_main.preflight_conditions = []
        training_main.csv_path = "results/preflight.csv"
        try:
            with (
                mock.patch.object(
                    training_main,
                    "resolve_learning_rate_schedule_config",
                    return_value={},
                ),
                mock.patch.object(
                    training_main, "make_experiment_config", return_value={}
                ),
                mock.patch.object(
                    training_main, "ExperimentStatus", return_value=status
                ),
                mock.patch.object(
                    training_main,
                    "prepare_experiment_status",
                    return_value=("resume", {"completed_epoch": 137}),
                ) as prepare,
                mock.patch.object(training_main, "_run_one_condition") as train,
            ):
                training_main.run_one_condition(
                    "SBPG",
                    "case1_constant",
                    0,
                    sbpg_lr_config={"init_lr": 0.1},
                    batch_size_fn=lambda _epoch: 8,
                    batch_schedule_config={},
                    initial_lr_override=0.1,
                )
        finally:
            training_main.args.preflight = original_preflight
            captured = training_main.preflight_conditions
            training_main.preflight_conditions = original_conditions
            training_main.csv_path = original_csv_path

        prepare.assert_called_once_with(status)
        train.assert_not_called()
        self.assertEqual(captured, [{
            "optimizer": "SBPG",
            "schedule": "case1_constant",
            "seed": 0,
            "action": "resume",
            "resume_epoch": 137,
            "checkpoint": "checkpoint.pt",
        }])

    def test_preflight_json_contains_actions_and_resume_epoch(self) -> None:
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "preflight.json"
            original_output = training_main.args.preflight_output
            original_seed = training_main.seed_used
            original_conditions = training_main.preflight_conditions
            training_main.args.preflight_output = str(output)
            training_main.seed_used = 2
            training_main.preflight_conditions = [
                {
                    "optimizer": "Adam",
                    "schedule": "constant",
                    "seed": 2,
                    "action": "new",
                    "resume_epoch": None,
                    "checkpoint": "checkpoint.pt",
                }
            ]
            try:
                training_main.write_preflight_results()
            finally:
                training_main.args.preflight_output = original_output
                training_main.seed_used = original_seed
                training_main.preflight_conditions = original_conditions

            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["format_version"], 1)
            self.assertEqual(payload["seed"], 2)
            self.assertEqual(payload["conditions"][0]["action"], "new")
            self.assertIsNone(payload["conditions"][0]["resume_epoch"])


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import io
import math
import subprocess
import sys
import warnings
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from contextlib import redirect_stdout

import torch
from torch.utils.data import DataLoader, TensorDataset

import main as training_main
from scripts.run_experiment import build_metadata, validate_config
from utils.checkpoint import (
    build_checkpoint,
    load_checkpoint,
    validate_experiment_config,
)
from utils.csv_logger import CSV_COLUMNS, EpochRow, condition_epochs
from utils.environment import runtime_environment
from utils.experiment_status import ExperimentStatus
from utils.metrics import compute_full_train_objective
from utils.seeding import make_torch_generator
from sbpg import SBPGL2


def _experiment_config() -> dict:
    config = {
        "dataset": "cifar10",
        "dataset_config": {
            "name": "cifar10",
            "family": "cifar",
            "num_classes": 10,
            "input_size": 32,
            "data_root": "/tmp/data",
        },
        "model": "resnet18_cifar",
        "mode": "single",
        "condition": "constant",
        "optimizer": "SGD",
        "learning_rate_schedule": "constant",
        "seed": 0,
        "batch_size": 128,
        "planned_epochs": 2,
        "initial_learning_rate": 0.0001,
        "lambda2": 0.001,
        "r": 4,
        "delta": 0.01,
        "batch_size_schedule": {
            "bs_schedule": "constant",
            "initial_batch_size": 128,
            "batch_sizes_by_epoch": [128, 128],
        },
        "learning_rate_schedule_config": {
            "schedule_name": "constant",
            "total_steps": 2,
        },
        "max_batches": 1,
        "max_test_batches": 1,
        "gnorm_every": 1,
        "deterministic": True,
        "num_workers": 0,
        "environment": runtime_environment(0, deterministic=True),
    }
    return json.loads(json.dumps(config))


class EpochTransactionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.csv_path = self.root / "seed0.csv"
        self.checkpoint_path = self.root / "status" / "checkpoint.pt"
        self.model = torch.nn.Linear(2, 2)
        training_main.net = self.model
        training_main.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        training_main.scheduler = None
        training_main.best_acc = 1.0
        training_main.csv_path = str(self.csv_path)
        self.status = ExperimentStatus(
            optimizer="SGD",
            schedule="constant",
            seed=0,
            batch_size=128,
            planned_epochs=2,
            initial_lr=0.0001,
            delta=0.01,
            output_csv=str(self.csv_path),
            checkpoint_path=str(self.checkpoint_path),
            experiment_config=_experiment_config(),
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    @staticmethod
    def _row(epoch: int) -> EpochRow:
        return EpochRow(
            epoch=epoch,
            optimizer="SGD",
            lr_schedule="constant",
            seed=0,
            batch_size=128,
            learning_rate=0.0001,
            train_loss=1.0,
            test_accuracy=50.0,
            gnorm=1.0,
        )

    def test_checkpoint_and_csv_commit(self) -> None:
        training_main.commit_epoch_results(
            status=self.status,
            row=self._row(1),
            global_update_count=1,
        )
        checkpoint = load_checkpoint(self.checkpoint_path, map_location="cpu")
        self.assertEqual(checkpoint["completed_epoch"], 1)
        self.assertEqual(
            checkpoint["experiment_config"]["environment"],
            _experiment_config()["environment"],
        )
        self.assertEqual(condition_epochs(
            str(self.csv_path),
            optimizer="SGD",
            lr_schedule="constant",
            seed=0,
        ), [1])

    def test_recovers_csv_after_checkpoint_commit(self) -> None:
        training_main.commit_epoch_results(
            status=self.status,
            row=self._row(1),
            global_update_count=1,
        )
        original_append = training_main.append_rows_atomic
        with mock.patch.object(
            training_main,
            "append_rows_atomic",
            side_effect=OSError("injected CSV failure"),
        ):
            with self.assertRaises(OSError):
                training_main.commit_epoch_results(
                    status=self.status,
                    row=self._row(2),
                    global_update_count=2,
                )

        with mock.patch.object(
            training_main,
            "append_rows_atomic",
            side_effect=original_append,
        ):
            training_main.recover_epoch_transaction(
                self.status,
                _experiment_config(),
            )
        self.assertEqual(condition_epochs(
            str(self.csv_path),
            optimizer="SGD",
            lr_schedule="constant",
            seed=0,
        ), [1, 2])

    def test_checkpoint_failure_does_not_advance_csv(self) -> None:
        with mock.patch.object(
            training_main,
            "atomic_torch_save",
            side_effect=OSError("injected checkpoint failure"),
        ):
            with self.assertRaises(OSError):
                training_main.commit_epoch_results(
                    status=self.status,
                    row=self._row(1),
                    global_update_count=1,
                )
        self.assertEqual(condition_epochs(
            str(self.csv_path),
            optimizer="SGD",
            lr_schedule="constant",
            seed=0,
        ), [])
        training_main.recover_epoch_transaction(
            self.status,
            _experiment_config(),
        )

    def test_matching_checkpoint_is_resumable(self) -> None:
        training_main.commit_epoch_results(
            status=self.status,
            row=self._row(1),
            global_update_count=1,
        )
        original_resume = training_main.args.resume
        training_main.args.resume = True
        try:
            action, checkpoint = training_main.prepare_experiment_status(self.status)
        finally:
            training_main.args.resume = original_resume
        self.assertEqual(action, "resume")
        self.assertEqual(checkpoint["completed_epoch"], 1)


class FullGradientRngTests(unittest.TestCase):
    def test_full_train_objective_uses_fixed_epoch_end_model(self) -> None:
        dataset = TensorDataset(
            torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            torch.tensor([0, 1, 0]),
        )
        loader = DataLoader(dataset, batch_size=2, shuffle=False)
        model = torch.nn.Linear(2, 2)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.zero_()
        model.train()

        value = compute_full_train_objective(
            model,
            loader,
            lambda_reg=0.001,
            device=torch.device("cpu"),
        )

        self.assertAlmostEqual(value, float(torch.log(torch.tensor(2.0))), places=6)
        self.assertTrue(model.training)

    def test_dedicated_loader_generator_preserves_cpu_rng(self) -> None:
        dataset = TensorDataset(
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            torch.tensor([0, 1]),
        )
        loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            generator=make_torch_generator(7),
        )
        model = torch.nn.Linear(2, 2)
        model.train()
        saved_gradients = []
        saved_parameters = []
        for parameter in model.parameters():
            parameter.grad = torch.full_like(parameter, 3.0)
            saved_gradients.append(parameter.grad.clone())
            saved_parameters.append(parameter.detach().clone())
        before_iterator = torch.get_rng_state().clone()
        iterator = iter(loader)
        self.assertTrue(torch.equal(before_iterator, torch.get_rng_state()))
        list(iterator)
        before_metric = torch.get_rng_state().clone()
        compute_full_train_objective(model, loader, 0.001, torch.device("cpu"))
        self.assertTrue(torch.equal(before_metric, torch.get_rng_state()))
        self.assertTrue(model.training)
        for parameter, saved_gradient, saved_parameter in zip(
            model.parameters(),
            saved_gradients,
            saved_parameters,
        ):
            self.assertTrue(torch.equal(parameter.grad, saved_gradient))
            self.assertTrue(torch.equal(parameter.detach(), saved_parameter))


class TrainTimingProfilerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.saved_globals = {
            "net": training_main.net,
            "optimizer": training_main.optimizer,
            "scheduler": training_main.scheduler,
            "optimizer_name": training_main.optimizer_name,
            "measure_gnorm": training_main.measure_gnorm,
            "lr_step_type": training_main.lr_step_type,
        }

    def tearDown(self) -> None:
        for name, value in self.saved_globals.items():
            setattr(training_main, name, value)

    @staticmethod
    def _loader(seed: int) -> DataLoader:
        inputs = torch.arange(48, dtype=torch.float32).reshape(12, 4) / 48.0
        targets = torch.arange(12, dtype=torch.long) % 2
        return DataLoader(
            TensorDataset(inputs, targets),
            batch_size=2,
            shuffle=True,
            num_workers=0,
            generator=make_torch_generator(seed),
        )

    def test_explicit_next_preserves_dataloader_sample_order(self) -> None:
        for_loop_targets = torch.cat([
            targets for _, targets in self._loader(19)
        ])
        explicit_targets = []
        iterator = iter(self._loader(19))
        while True:
            try:
                _, targets = next(iterator)
            except StopIteration:
                break
            explicit_targets.append(targets)
        self.assertTrue(torch.equal(for_loop_targets, torch.cat(explicit_targets)))

    def test_optimizer_configuration_resolves_gnorm_flag_once(self) -> None:
        training_main.net = torch.nn.Linear(4, 2)
        loader = self._loader(17)
        for optimizer_name, expected in (
            ("SGD", False),
            ("Adam", False),
            ("SBPG", True),
        ):
            with self.subTest(optimizer=optimizer_name):
                training_main.configure_optimizer_and_scheduler(
                    optimizer_name,
                    "constant",
                    loader,
                    sbpg_lr_config=(
                        {"lr_method": "constant", "init_lr": 0.1}
                        if optimizer_name == "SBPG"
                        else None
                    ),
                )
                self.assertIs(training_main.measure_gnorm, expected)

    def test_learning_rate_is_first_rate_used_for_every_scheduler(self) -> None:
        configs = {
            "constant": {"lr_method": "constant"},
            "cosine": {"lr_method": "cosine", "epochs": 4},
            "diminishing": {"lr_method": "diminishing"},
            "polynomial": {"lr_method": "poly", "power": 2.0},
        }

        for schedule_name, config in configs.items():
            with self.subTest(schedule=schedule_name):
                torch.manual_seed(41)
                model = torch.nn.Linear(4, 2)
                optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
                scheduler, step_type = training_main.get_lr_scheduler(
                    optimizer,
                    config,
                    total_steps=6,
                )
                used_learning_rates = []

                def record_step(optimizer, args, kwargs):
                    used_learning_rates.append(
                        float(optimizer.param_groups[0]["lr"])
                    )

                optimizer.register_step_pre_hook(record_step)
                training_main.net = model
                training_main.optimizer = optimizer
                training_main.scheduler = scheduler
                training_main.optimizer_name = "SGD"
                training_main.measure_gnorm = False
                training_main.lr_step_type = step_type

                with (
                    mock.patch.object(training_main, "device", torch.device("cpu")),
                    mock.patch.object(training_main.args, "profile_timings", False),
                    mock.patch.object(training_main.args, "gnorm_every", 1),
                    mock.patch.object(training_main.args, "max_batches", 3),
                ):
                    learning_rate, _ = training_main.train(1, self._loader(43))

                self.assertEqual(len(used_learning_rates), 3)
                self.assertAlmostEqual(
                    learning_rate,
                    used_learning_rates[0],
                )

    def _run_train(self, profile_timings: bool):
        torch.manual_seed(23)
        model = torch.nn.Linear(4, 2)
        optimizer = SBPGL2(
            model.parameters(),
            lr=0.1,
            delta=0.01,
            parameter_names={id(p): name for name, p in model.named_parameters()},
        )
        training_main.net = model
        training_main.optimizer = optimizer
        training_main.scheduler = None
        training_main.optimizer_name = "SBPG"
        training_main.measure_gnorm = True
        training_main.lr_step_type = "none"

        with (
            mock.patch.object(training_main, "device", torch.device("cpu")),
            mock.patch.object(training_main.args, "profile_timings", profile_timings),
            mock.patch.object(training_main.args, "profile_progress_every", 2),
            mock.patch.object(training_main.args, "gnorm_every", 1),
            mock.patch.object(training_main.args, "max_batches", 3),
            redirect_stdout(io.StringIO()) as output,
        ):
            metrics = training_main.train(1, self._loader(29))

        return (
            metrics,
            {name: value.detach().clone() for name, value in model.state_dict().items()},
            optimizer.state_dict(),
            output.getvalue(),
        )

    def test_sgd_and_adam_skip_gnorm_measurement(self) -> None:
        for optimizer_name, optimizer_factory in (
            ("SGD", lambda parameters: torch.optim.SGD(parameters, lr=0.1)),
            ("Adam", lambda parameters: torch.optim.Adam(parameters, lr=0.1)),
        ):
            with self.subTest(optimizer=optimizer_name):
                model = torch.nn.Linear(4, 2)
                training_main.net = model
                training_main.optimizer = optimizer_factory(model.parameters())
                training_main.scheduler = None
                training_main.optimizer_name = optimizer_name
                training_main.measure_gnorm = False
                training_main.lr_step_type = "none"
                with (
                    mock.patch.object(training_main, "device", torch.device("cpu")),
                    mock.patch.object(training_main.args, "profile_timings", False),
                    mock.patch.object(training_main.args, "gnorm_every", 1),
                    mock.patch.object(training_main.args, "max_batches", 1),
                    mock.patch.object(training_main, "flatten_params") as flatten,
                    mock.patch.object(
                        training_main, "compute_gnorm_from_update"
                    ) as compute,
                ):
                    _, gnorm = training_main.train(1, self._loader(47))

                flatten.assert_not_called()
                compute.assert_not_called()
                self.assertTrue(math.isnan(gnorm))

    def test_sbpg_runs_gnorm_measurement(self) -> None:
        model = torch.nn.Linear(4, 2)
        training_main.net = model
        training_main.optimizer = SBPGL2(
            model.parameters(),
            lr=0.1,
            delta=0.01,
            parameter_names={id(p): name for name, p in model.named_parameters()},
        )
        training_main.scheduler = None
        training_main.optimizer_name = "SBPG"
        training_main.measure_gnorm = True
        training_main.lr_step_type = "none"
        original_flatten = training_main.flatten_params
        original_compute = training_main.compute_gnorm_from_update
        with (
            mock.patch.object(training_main, "device", torch.device("cpu")),
            mock.patch.object(training_main.args, "profile_timings", False),
            mock.patch.object(training_main.args, "gnorm_every", 1),
            mock.patch.object(training_main.args, "max_batches", 1),
            mock.patch.object(
                training_main, "flatten_params", wraps=original_flatten
            ) as flatten,
            mock.patch.object(
                training_main,
                "compute_gnorm_from_update",
                wraps=original_compute,
            ) as compute,
        ):
            _, gnorm = training_main.train(1, self._loader(53))

        self.assertEqual(flatten.call_count, 2)
        compute.assert_called_once()
        self.assertTrue(math.isfinite(gnorm))

    def test_profiling_does_not_change_training_results_or_optimizer_state(self) -> None:
        plain_metrics, plain_model, plain_optimizer, _ = self._run_train(False)
        timed_metrics, timed_model, timed_optimizer, output = self._run_train(True)

        self.assertEqual(plain_metrics, timed_metrics)
        self.assertEqual(plain_model.keys(), timed_model.keys())
        for name in plain_model:
            self.assertTrue(torch.equal(plain_model[name], timed_model[name]), name)
        self.assertEqual(plain_optimizer, timed_optimizer)
        self.assertIn("gnorm_diff_norm", output)
        self.assertIn("Newton statistics:", output)
        self.assertIn("status.item() calls:", output)

    def test_sbpg_profiler_reference_is_cleared_when_step_raises(self) -> None:
        torch.manual_seed(31)
        model = torch.nn.Linear(4, 2)
        optimizer = SBPGL2(model.parameters(), lr=0.1, delta=0.01)
        training_main.net = model
        training_main.optimizer = optimizer
        training_main.scheduler = None
        training_main.optimizer_name = "SBPG"
        training_main.measure_gnorm = True
        training_main.lr_step_type = "none"

        with (
            mock.patch.object(training_main, "device", torch.device("cpu")),
            mock.patch.object(training_main.args, "profile_timings", True),
            mock.patch.object(training_main.args, "gnorm_every", 1),
            mock.patch.object(training_main.args, "max_batches", 1),
            mock.patch.object(optimizer, "step", side_effect=RuntimeError("injected")),
            self.assertRaisesRegex(RuntimeError, "injected"),
        ):
            training_main.train(1, self._loader(37))

        self.assertIsNone(optimizer._timing_profiler)


class ConfigurationTests(unittest.TestCase):
    def test_batchsize_is_not_a_supported_cli_or_runner_option(self) -> None:
        self.assertNotIn("--batchsize", training_main.parser.format_help())
        with self.assertRaisesRegex(ValueError, "unknown config key"):
            validate_config({
                "seeds": [0],
                "results_dir": "results/test",
                "batchsize": 64,
            })

        completed = subprocess.run(
            [sys.executable, "main.py", "--batchsize", "64"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("unrecognized arguments: --batchsize", completed.stderr)

    def test_standard_sbpg_configs_keep_initial_lr_point_one(self) -> None:
        for schedule in ["constant", "diminishing", "cosine", "poly_p2"]:
            with self.subTest(schedule=schedule):
                config = training_main.build_sbpg_scheduler_config(schedule)
                self.assertEqual(config["init_lr"], 0.1)
                self.assertEqual(
                    training_main.resolve_optimizer_initial_lr("SBPG", config),
                    0.1,
                )

    def test_custom_sbpg_initial_lr_reaches_optimizer_and_experiment_config(
        self,
    ) -> None:
        custom_config = {
            "lr_method": "constant",
            "init_lr": 0.05,
            "epochs": training_main.end_epoch,
        }
        resolved_lr = training_main.resolve_optimizer_initial_lr(
            "SBPG",
            custom_config,
        )
        self.assertEqual(resolved_lr, 0.05)

        original_net = training_main.net
        original_optimizer = training_main.optimizer
        original_scheduler = training_main.scheduler
        original_bundle = training_main.dataset_bundle
        original_trainset = training_main.trainset
        original_csv_path = training_main.csv_path
        try:
            training_main.net = torch.nn.Linear(2, 2)
            training_main.configure_optimizer_and_scheduler(
                "SBPG",
                "constant",
                [None],
                sbpg_lr_config=custom_config,
                initial_lr=resolved_lr,
                total_steps_override=1,
            )
            self.assertEqual(
                training_main.optimizer.param_groups[0]["lr"],
                0.05,
            )

            training_main.dataset_bundle = SimpleNamespace(
                name="cifar10",
                family="cifar",
                num_classes=10,
                input_size=32,
            )
            training_main.trainset = TensorDataset(
                torch.zeros(2, 2),
                torch.zeros(2, dtype=torch.long),
            )
            training_main.csv_path = "results/test_custom_lr.csv"
            batch_size_fn = training_main.fixed_batch_size_fn(128)
            batch_schedule_config = {
                "bs_schedule": "constant",
                "initial_batch_size": 128,
                "bs_poly_power": None,
                "growth_interval": None,
                "growth_factor": None,
                "maximum_batch_size": 128,
                "batch_sizes_by_epoch": [128] * training_main.end_epoch,
            }
            captured_status = None

            def capture_status(status):
                nonlocal captured_status
                captured_status = status
                return "skip", None

            with mock.patch.object(
                training_main,
                "prepare_experiment_status",
                side_effect=capture_status,
            ):
                training_main.run_one_condition(
                    "SBPG",
                    "constant",
                    0,
                    sbpg_lr_config=custom_config,
                    batch_size_fn=batch_size_fn,
                    batch_schedule_config=batch_schedule_config,
                )

            self.assertIsNotNone(captured_status)
            self.assertEqual(captured_status.batch_size, 128)
            self.assertEqual(captured_status.initial_lr, 0.05)
            self.assertEqual(
                captured_status.experiment_config["batch_size"],
                128,
            )
            self.assertEqual(
                captured_status.experiment_config["initial_learning_rate"],
                0.05,
            )
            self.assertEqual(
                captured_status.experiment_config[
                    "learning_rate_schedule_config"
                ]["initial_learning_rate"],
                0.05,
            )
            checkpoint = build_checkpoint(
                model=training_main.net,
                optimizer=training_main.optimizer,
                scheduler=training_main.scheduler,
                completed_epoch=0,
                global_update_count=0,
                best_accuracy=0.0,
                experiment_config=captured_status.experiment_config,
                csv_path=captured_status.output_csv,
            )
            self.assertEqual(
                checkpoint["experiment_config"]["batch_size"],
                128,
            )
            self.assertEqual(
                checkpoint["experiment_config"]["initial_learning_rate"],
                0.05,
            )
            self.assertEqual(
                checkpoint["optimizer_state"]["param_groups"][0]["lr"],
                0.05,
            )
        finally:
            training_main.net = original_net
            training_main.optimizer = original_optimizer
            training_main.scheduler = original_scheduler
            training_main.dataset_bundle = original_bundle
            training_main.trainset = original_trainset
            training_main.csv_path = original_csv_path

    def test_runner_metadata_records_custom_initial_lr_and_fixed_batch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lr_config = root / "custom_lr.json"
            lr_config.write_text(
                json.dumps({
                    "lr_method": "constant",
                    "init_lr": 0.05,
                    "epochs": 2,
                }),
                encoding="utf-8",
            )
            metadata = build_metadata(
                config={
                    "seeds": [0],
                    "results_dir": str(root / "results"),
                    "mode": "single",
                    "optimizer": "sbpg",
                    "lr_config": str(lr_config),
                },
                config_path=root / "experiment.yaml",
                results_dir=root / "results",
                commands=[],
                repo_root=Path(__file__).resolve().parents[1],
                allow_debug_limits=False,
                dry_run=True,
                overwrite=False,
            )
        self.assertEqual(metadata["fixed_batch_size"], 128)
        self.assertEqual(metadata["sbpg_lr"], 0.05)
        self.assertEqual(metadata["sbpg_alpha0"], 0.05)

    def test_csv_schema_matches_experiment_plan(self) -> None:
        self.assertEqual(
            CSV_COLUMNS,
            [
                "epoch",
                "optimizer",
                "lr_schedule",
                "seed",
                "batch_size",
                "learning_rate",
                "train_loss",
                "test_accuracy",
                "gnorm",
            ],
        )

    def test_environment_metadata_is_cpu_safe(self) -> None:
        environment = runtime_environment(0, deterministic=True)
        self.assertEqual(
            set(environment),
            {
                "python_version",
                "pytorch_version",
                "cuda_version",
                "cudnn_version",
                "gpu_name",
                "visible_gpu_count",
                "used_gpu_count",
                "deterministic",
            },
        )

    def test_unknown_optimizer_is_rejected_by_runner(self) -> None:
        with self.assertRaisesRegex(ValueError, "optimizer must be"):
            validate_config({
                "seeds": [0],
                "results_dir": "results/test",
                "optimizer": "adam" + "w",
            })

    def test_case_runner_enforces_step_seed_sets(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires seeds"):
            validate_config({
                "seeds": [0],
                "results_dir": "results/test",
                "mode": "case2",
                "experiment_step": "sbpg",
            })
        validate_config({
            "seeds": [0],
            "results_dir": "results/test",
            "mode": "case2",
            "experiment_step": "baseline-selection",
        })

    def test_environment_difference_warns_but_does_not_reject(self) -> None:
        saved = _experiment_config()
        current = _experiment_config()
        current["environment"]["visible_gpu_count"] = 8
        current["environment"]["used_gpu_count"] = 1
        current["environment"]["gpu_name"] = "different GPU"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            validate_experiment_config(saved, current)
        self.assertEqual(len(caught), 1)
        self.assertIn("runtime environment differs", str(caught[0].message))

    def test_experiment_condition_difference_is_rejected(self) -> None:
        saved = _experiment_config()
        current = _experiment_config()
        current["seed"] = 99
        with self.assertRaisesRegex(ValueError, "seed"):
            validate_experiment_config(saved, current)

    def test_old_sbpg_checkpoint_defaults_to_reference_solver(self) -> None:
        saved = _experiment_config()
        current = _experiment_config()
        saved["optimizer"] = "SBPG"
        current["optimizer"] = "SBPG"
        current["sbpg_solver"] = "reference"
        current["sbpg_newton_chunk_size"] = None
        validate_experiment_config(saved, current)

    def test_sbpg_solver_or_chunk_change_is_rejected_on_resume(self) -> None:
        saved = _experiment_config()
        current = _experiment_config()
        saved.update({
            "optimizer": "SBPG",
            "sbpg_solver": "chunked",
            "sbpg_newton_chunk_size": 4,
        })
        current.update(saved)
        current["sbpg_newton_chunk_size"] = 8
        with self.assertRaisesRegex(ValueError, "sbpg_newton_chunk_size"):
            validate_experiment_config(saved, current)

        current.update(saved)
        current["sbpg_solver"] = "reference"
        current["sbpg_newton_chunk_size"] = None
        with self.assertRaisesRegex(ValueError, "sbpg_solver"):
            validate_experiment_config(saved, current)


if __name__ == "__main__":
    unittest.main()

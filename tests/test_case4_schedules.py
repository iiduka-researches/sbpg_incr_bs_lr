from __future__ import annotations

import json
import math
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

import main as training_main
from utils.conditions import resolve_expected_conditions
from utils.case_spec import case_schedule_specs
from utils.get_lr_scheduler import get_lr_scheduler
from utils.lr_config import canonical_schedule_name


def _expected_case4_lr_columns(
    alpha_max: float,
    *,
    epochs: int = 300,
) -> tuple[list[float], list[float]]:
    init_lr = 0.01
    warmup_epochs = 30
    warmup_interval = 3
    gamma = (alpha_max / init_lr) ** (
        warmup_interval / (warmup_epochs - warmup_interval)
    )

    cosine = []
    constant = []
    for epoch in range(epochs):
        if epoch < warmup_epochs:
            lr = init_lr * min(
                gamma ** (epoch // warmup_interval),
                alpha_max / init_lr,
            )
            cosine.append(lr)
            constant.append(lr)
            continue

        decay = 0.5 * (
            1
            + math.cos(
                math.pi
                * (epoch - warmup_epochs)
                / (epochs - warmup_epochs)
            )
        )
        cosine.append(
            init_lr * ((alpha_max * decay) / init_lr)
        )
        constant.append(init_lr * (alpha_max / init_lr))
    return cosine, constant


def _lr_column(config: dict, *, epochs: int = 300) -> list[float]:
    parameter = torch.nn.Parameter(torch.tensor([0.0]))
    optimizer = torch.optim.SGD(
        [parameter],
        lr=float(config["init_lr"]),
    )
    scheduler, step_type = get_lr_scheduler(
        optimizer,
        config,
        total_steps=max(1, epochs),
    )
    if step_type != "epoch":
        raise AssertionError(f"expected epoch scheduler, got {step_type}")

    values = []
    for _ in range(epochs):
        values.append(float(optimizer.param_groups[0]["lr"]))
        optimizer.step()
        scheduler.step()
    return values


def _resumed_lr_column(
    config: dict,
    *,
    completed_epoch: int,
    epochs: int = 300,
) -> list[float]:
    parameter = torch.nn.Parameter(torch.tensor([0.0]))
    optimizer = torch.optim.SGD(
        [parameter],
        lr=float(config["init_lr"]),
    )
    scheduler, _ = get_lr_scheduler(
        optimizer,
        config,
        total_steps=max(1, epochs),
    )

    prefix = []
    for _ in range(completed_epoch):
        prefix.append(float(optimizer.param_groups[0]["lr"]))
        optimizer.step()
        scheduler.step()

    optimizer_state = optimizer.state_dict()
    scheduler_state = scheduler.state_dict()

    resumed_parameter = torch.nn.Parameter(torch.tensor([0.0]))
    resumed_optimizer = torch.optim.SGD(
        [resumed_parameter],
        lr=float(config["init_lr"]),
    )
    resumed_scheduler, _ = get_lr_scheduler(
        resumed_optimizer,
        config,
        total_steps=max(1, epochs),
    )
    resumed_optimizer.load_state_dict(optimizer_state)
    resumed_scheduler.load_state_dict(scheduler_state)

    suffix = []
    for _ in range(completed_epoch, epochs):
        suffix.append(float(resumed_optimizer.param_groups[0]["lr"]))
        resumed_optimizer.step()
        resumed_scheduler.step()
    return prefix + suffix


def _case4_config(method: str, alpha_max: float) -> dict:
    return next(
        config
        for _, config in case_schedule_specs("case4", 300)
        if config["lr_method"] == method and config["lr_max"] == alpha_max
    )


def _case3_config(alpha_max: float) -> dict:
    return next(
        config
        for _, config in case_schedule_specs("case3", 300)
        if config["lr_max"] == alpha_max
    )


class Case4ScheduleTests(unittest.TestCase):
    def test_case4_builders_use_exponential_warmup(self) -> None:
        for alpha_max in [0.05, 0.062, 0.073]:
            with self.subTest(alpha_max=alpha_max, suffix="cosine"):
                config = _case4_config("warmup_cosine", alpha_max)
                self.assertEqual(config["lr_method"], "warmup_cosine")
                self.assertEqual(config["init_lr"], 0.01)
                self.assertEqual(config["lr_max"], alpha_max)
                self.assertEqual(config["lr_min"], 0.0)
                self.assertEqual(config["warmup_epochs"], 30)
                self.assertEqual(config["warmup_interval"], 3)

            with self.subTest(alpha_max=alpha_max, suffix="constant"):
                config = _case4_config("warmup_const", alpha_max)
                self.assertEqual(config["lr_method"], "warmup_const")
                self.assertEqual(config["init_lr"], 0.01)
                self.assertEqual(config["lr_max"], alpha_max)
                self.assertEqual(config["warmup_epochs"], 30)
                self.assertEqual(config["warmup_interval"], 3)

    def test_case4_expected_conditions_are_split_by_step(self) -> None:
        sbpg = resolve_expected_conditions(
            mode="case4", optimizer=None, lr_schedule=None,
            lr_config=None, experiment_step="sbpg",
        )
        baseline = resolve_expected_conditions(
            mode="case4", optimizer=None, lr_schedule=None,
            lr_config=None, experiment_step="baseline-selection",
        )
        self.assertEqual(len(sbpg), 6)
        self.assertEqual(len(baseline), 12)
        self.assertEqual({row["optimizer"] for row in sbpg}, {"SBPG"})
        self.assertEqual({row["optimizer"] for row in baseline}, {"SGD", "Adam"})

    def test_run_case4_dispatches_each_step(self) -> None:
        original_step = training_main.args.experiment_step
        original_selection = training_main.args.selection_file
        original_bundle = training_main.dataset_bundle
        captured = []

        def capture(*args, **kwargs):
            captured.append((args, kwargs))

        try:
            with mock.patch.object(training_main, "run_one_condition", side_effect=capture):
                training_main.args.experiment_step = "sbpg"
                training_main.run_case("case4", seed=7)
                self.assertEqual(len(captured), 6)
                self.assertEqual({entry[0][0] for entry in captured}, {"SBPG"})

                captured.clear()
                training_main.args.experiment_step = "baseline-selection"
                training_main.run_case("case4", seed=0)
                self.assertEqual(len(captured), 12)
                self.assertEqual({entry[0][0] for entry in captured}, {"SGD", "Adam"})
                self.assertTrue(all(entry[1]["sbpg_lr_config"] is not None for entry in captured))

                with tempfile.TemporaryDirectory() as temporary:
                    selection_path = Path(temporary) / "best.yaml"
                    selection_path.write_text(json.dumps({
                        "dataset": "cifar10",
                        "case": "case4",
                        "selected": {
                            "SGD": "case4_warmup_constant_amax0.073",
                            "Adam": "case4_warmup_cosine_amax0.062",
                        },
                    }), encoding="utf-8")
                    captured.clear()
                    training_main.args.experiment_step = "baseline-final"
                    training_main.args.selection_file = str(selection_path)
                    training_main.dataset_bundle = types.SimpleNamespace(name="cifar10")
                    training_main.run_case("case4", seed=1)
                    self.assertEqual(
                        {(entry[0][0], entry[0][1]) for entry in captured},
                        {
                            ("SGD", "case4_warmup_constant_amax0.073"),
                            ("Adam", "case4_warmup_cosine_amax0.062"),
                        },
                    )

                    selection_path.write_text(json.dumps({
                        "dataset": "cifar10", "case": "case4",
                        "selected": {"SGD": "unknown", "Adam": "case4_warmup_cosine_amax0.062"},
                    }), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "invalid conditions"):
                        training_main.run_case("case4", seed=1)
        finally:
            training_main.args.experiment_step = original_step
            training_main.args.selection_file = original_selection
            training_main.dataset_bundle = original_bundle

    def test_boundary_values_and_scheduler_connection(self) -> None:
        for alpha_max in [0.05, 0.062, 0.073]:
            cosine = _lr_column(_case4_config("warmup_cosine", alpha_max))
            constant = _lr_column(_case4_config("warmup_const", alpha_max))
            self.assertAlmostEqual(cosine[0], 0.01)
            self.assertAlmostEqual(constant[0], 0.01)
            self.assertTrue(all(value < alpha_max for value in cosine[:27]))
            self.assertAlmostEqual(cosine[27], alpha_max)
            self.assertAlmostEqual(constant[27], alpha_max)
            self.assertAlmostEqual(cosine[30], alpha_max)
            self.assertLess(cosine[31], alpha_max)
            self.assertTrue(all(abs(value - alpha_max) < 1e-12 for value in constant[27:]))

    def test_lr_columns_match_expected_values(self) -> None:
        for alpha_max in [0.05, 0.062, 0.073]:
            current_cosine = _lr_column(
                _case4_config("warmup_cosine", alpha_max)
            )
            current_constant = _lr_column(
                _case4_config("warmup_const", alpha_max)
            )
            expected_cosine, expected_constant = _expected_case4_lr_columns(
                alpha_max
            )
            self.assertEqual(current_cosine, expected_cosine)
            self.assertEqual(current_constant, expected_constant)

    def test_resume_lr_columns_match_at_requested_boundaries(self) -> None:
        for alpha_max in [0.05, 0.062, 0.073]:
            for builder in [
                lambda value: _case4_config("warmup_cosine", value),
                lambda value: _case4_config("warmup_const", value),
            ]:
                config = builder(alpha_max)
                uninterrupted = _lr_column(config)
                for completed_epoch in [10, 27, 30, 100]:
                    with self.subTest(
                        alpha_max=alpha_max,
                        method=config["lr_method"],
                        completed_epoch=completed_epoch,
                    ):
                        self.assertEqual(
                            _resumed_lr_column(
                                config,
                                completed_epoch=completed_epoch,
                            ),
                            uninterrupted,
                        )

    def test_baseline_optimizers_accept_common_schedule_config(self) -> None:
        original_net = training_main.net
        original_trainset = training_main.trainset
        try:
            config = _case4_config("warmup_cosine", 0.073)
            batch_size_fn = training_main.exponential_batch_size_fn()
            training_main.trainset = list(range(100))
            for optimizer_name in ("SGD", "Adam"):
                training_main.net = torch.nn.Linear(2, 2)
                resolved = training_main.resolve_learning_rate_schedule_config(
                    optimizer_name_value=optimizer_name,
                    schedule_name="case4_warmup_cosine_amax0.073",
                    initial_learning_rate=0.01,
                    sbpg_lr_config=config,
                    batch_size_fn=batch_size_fn,
                )
                self.assertEqual(resolved["lr_method"], "warmup_cosine")
                training_main.configure_optimizer_and_scheduler(
                    optimizer_name,
                    "case4_warmup_cosine_amax0.073",
                    [None],
                    sbpg_lr_config=config,
                    initial_lr=0.01,
                    total_steps_override=300,
                )
                self.assertIsNotNone(training_main.scheduler)
        finally:
            training_main.net = original_net
            training_main.trainset = original_trainset

    def test_custom_json_warmup_names_match_main_and_runner(self) -> None:
        configs = [
            {
                "lr_method": "warmup_cosine",
                "init_lr": 0.1,
                "lr_max": 0.2,
                "epochs": 300,
                "warmup_epochs": 30,
                "warmup_interval": 3,
            },
            {
                "lr_method": "warmup_const",
                "init_lr": 0.1,
                "lr_max": 0.2,
                "epochs": 300,
                "warmup_epochs": 30,
                "warmup_interval": 3,
            },
            {
                "lr_method": "linear_warmup_cosine",
                "init_lr": 0.1,
                "lr_max": 0.2,
                "epochs": 300,
                "warmup_epochs": 30,
            },
            {
                "lr_method": "linear_warmup_constant",
                "init_lr": 0.1,
                "lr_max": 0.2,
                "epochs": 300,
                "warmup_epochs": 30,
            },
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for index, config in enumerate(configs):
                path = root / f"warmup_{index}.json"
                path.write_text(json.dumps(config), encoding="utf-8")
                main_name = training_main.normalize_schedule_name_from_config(
                    config
                )
                runner_condition = resolve_expected_conditions(
                    mode="single",
                    optimizer="sbpg",
                    lr_schedule=None,
                    lr_config=str(path),
                )[0]
                self.assertEqual(main_name, canonical_schedule_name(config))
                self.assertEqual(
                    runner_condition["lr_schedule"],
                    main_name,
                )

    def test_epochs_equal_warmup_epochs_is_safe(self) -> None:
        config = _case4_config("warmup_cosine", 0.073)
        config["epochs"] = 30
        values = _lr_column(config, epochs=30)
        self.assertEqual(len(values), 30)
        self.assertAlmostEqual(values[0], 0.01)
        self.assertAlmostEqual(values[-1], 0.073)

    def test_one_epoch_smoke_and_case1_to_case3_configs_are_unchanged(
        self,
    ) -> None:
        config = _case4_config("warmup_cosine", 0.073)
        config["epochs"] = 1
        self.assertEqual(_lr_column(config, epochs=1), [0.01])

        for schedule in ["constant", "diminishing", "cosine", "poly_p2"]:
            standard = training_main.build_sbpg_scheduler_config(schedule)
            self.assertEqual(standard["init_lr"], 0.1)
        self.assertEqual(
            _case3_config(0.062),
            {
                "lr_method": "staged_exp_growth",
                "init_lr": 0.01,
                "lr_max": 0.062,
                "epochs": training_main.end_epoch,
                "growth_interval": 30,
            },
        )

    def test_single_case3_precheck_uses_exponential_batch_only(self) -> None:
        original_schedule = training_main.args.bs_schedule
        try:
            training_main.args.bs_schedule = "exponential"
            batch_size_fn, config = training_main.resolve_batch_size_schedule(
                "constant"
            )
        finally:
            training_main.args.bs_schedule = original_schedule

        self.assertEqual(
            [batch_size_fn(index) for index in range(0, 300, 30)],
            [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096],
        )
        self.assertEqual(config["bs_schedule"], "exponential")

    def test_case3_expected_conditions_include_all_alpha_max_values(self) -> None:
        conditions = resolve_expected_conditions(
            mode="case3",
            optimizer=None,
            lr_schedule=None,
            lr_config=None,
            experiment_step="sbpg",
        )
        self.assertEqual(
            {
                (condition["optimizer"], condition["lr_schedule"])
                for condition in conditions
            },
            {
                ("SBPG", "case3_incr_lr_amax0.05"),
                ("SBPG", "case3_incr_lr_amax0.062"),
                ("SBPG", "case3_incr_lr_amax0.073"),
            },
        )

        for alpha_max in [0.05, 0.062, 0.073]:
            with self.subTest(alpha_max=alpha_max):
                config = _case3_config(alpha_max)
                self.assertEqual(config["lr_method"], "staged_exp_growth")
                self.assertEqual(config["init_lr"], 0.01)
                self.assertEqual(config["growth_interval"], 30)
                values = _lr_column(config)
                self.assertAlmostEqual(values[0], 0.01)
                self.assertAlmostEqual(values[270], alpha_max)

    def test_case1_and_case2_expected_conditions_include_baselines(self) -> None:
        for case_name in ["case1", "case2"]:
            with self.subTest(case_name=case_name):
                conditions = resolve_expected_conditions(
                    mode=case_name,
                    optimizer=None,
                    lr_schedule=None,
                    lr_config=None,
                    experiment_step="baseline-selection",
                )
                self.assertEqual(len(conditions), 8)
                identities = {
                    (condition["optimizer"], condition["lr_schedule"])
                    for condition in conditions
                }
                self.assertIn(("SGD", f"{case_name}_constant"), identities)
                self.assertIn(("Adam", f"{case_name}_poly_p2"), identities)


if __name__ == "__main__":
    unittest.main()

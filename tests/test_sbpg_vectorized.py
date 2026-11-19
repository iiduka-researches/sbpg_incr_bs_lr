from __future__ import annotations

import copy
import unittest
import warnings
from unittest import mock

import torch

from models.resnet import ResNet18
from sbpg import SBPGL2, _solve_t, _solve_t_vectorized
from utils.checkpoint import build_checkpoint, restore_training_state
from utils.metrics import compute_gnorm_from_update, flatten_params


def _stats() -> dict:
    return {
        "newton_iterations": 0,
        "solve_calls": 0,
        "maximum_iterations": 0,
        "status_item_calls": 0,
        "max_iteration_hits": 0,
        "abnormal_statuses": 0,
        "maximum_by_parameter": {},
    }


class VectorizedSolverTests(unittest.TestCase):
    CASES = (
        (1.3239093558093475e-07, 1.0342629872736688, 9.394310509668281e-05, 6.0),
        (314.8169608580739, 1.0676342941668624, 6.659569762515263e-05, 6.0),
        (2859.6620463868203, 1.0239326334672536, 0.0001482630688614469, 4.0),
        (97009.28110639783, 1.0000055382299837, 1.9715309071673718e-05, 3.0),
        (12.657455849700328, 1.2345491182147015, 0.8838971962484339, 6.0),
        (90.15049997237979, 1.000333756309815, 0.20215329316916428, 4.0),
        (6.087891813794485, 1.0015681290652394, 8.14356200112375, 6.0),
        (126498.98633034411, 1.3231513620063506, 0.0025205416368024444, 4.0),
    )

    def test_mixed_iteration_counts_and_values_are_bitwise_equal(self) -> None:
        # Group cases by common equation constants because vectorized equations
        # share b, delta, and r within one optimizer parameter group.
        for dtype in (torch.float32, torch.float64):
            for _, b, delta, r in self.CASES:
                matching = [case[0] for case in self.CASES if case[1:] == (b, delta, r)]
                a = torch.tensor(matching, dtype=dtype)
                names = [f"p{i}" for i in range(len(matching))]
                expected_values = []
                expected_iterations = []
                for name, scalar_a in zip(names, a):
                    scalar_stats = _stats()
                    expected_values.append(_solve_t(
                        scalar_a,
                        b,
                        delta,
                        r,
                        parameter_name=name,
                        profile_stats=scalar_stats,
                    ))
                    expected_iterations.append(scalar_stats["newton_iterations"])
                actual, iterations = _solve_t_vectorized(
                    a,
                    b,
                    delta,
                    r,
                    parameter_names=names,
                )
                self.assertTrue(torch.equal(torch.stack(expected_values), actual))
                self.assertEqual(expected_iterations, iterations.tolist())

    def test_common_equation_with_varied_a_matches_reference(self) -> None:
        for dtype in (torch.float32, torch.float64):
            a = torch.tensor(
                [0.0, 1e-30, 1e-12, 1.0, 100.0, 1e4, 1e8, 1e12],
                dtype=dtype,
            )
            expected = []
            expected_iterations = []
            for scalar_a in a:
                scalar_stats = _stats()
                expected.append(_solve_t(
                    scalar_a, 1.0002, 0.01, 4.0, profile_stats=scalar_stats
                ))
                expected_iterations.append(scalar_stats["newton_iterations"])
            actual, iterations = _solve_t_vectorized(a, 1.0002, 0.01, 4.0)
            self.assertTrue(torch.equal(torch.stack(expected), actual))
            self.assertEqual(expected_iterations, iterations.tolist())

    def test_backtrack_and_max_iteration_match_reference(self) -> None:
        a = torch.tensor([-99010.77522364014, 1e8], dtype=torch.float32)
        expected = []
        expected_warnings = []
        for index, scalar_a in enumerate(a):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                expected.append(_solve_t(
                    scalar_a,
                    9.058750565043145 if index == 0 else 1.0002,
                    0.019484851277013975 if index == 0 else 0.01,
                    5.0 if index == 0 else 4.0,
                    max_iter=2,
                    parameter_name=f"p{index}",
                ))
                expected_warnings.extend(str(item.message) for item in caught)

        # Backtrack and max-iteration are tested in separate vector calls since
        # b, delta, and r are common to a vectorized parameter group.
        with warnings.catch_warnings(record=True) as backtrack_warnings:
            warnings.simplefilter("always")
            backtrack, _ = _solve_t_vectorized(
                a[:1],
                9.058750565043145,
                0.019484851277013975,
                5.0,
                max_iter=2,
                parameter_names=["p0"],
            )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            hit_max, _ = _solve_t_vectorized(
                a[1:],
                1.0002,
                0.01,
                4.0,
                max_iter=2,
                parameter_names=["p1"],
            )
        self.assertTrue(torch.equal(expected[0], backtrack[0]))
        self.assertTrue(torch.equal(expected[1], hit_max[0]))
        actual_warnings = [str(item.message) for item in backtrack_warnings]
        actual_warnings.extend(str(item.message) for item in caught)
        self.assertEqual(expected_warnings, actual_warnings)

    def test_nonfinite_diagnostics_match_first_parameter(self) -> None:
        for value in (float("nan"), float("inf"), -float("inf")):
            scalar_stats = _stats()
            vector_stats = _stats()
            with self.assertRaises(FloatingPointError) as scalar_error:
                _solve_t(
                    torch.tensor(value),
                    1.0002,
                    0.01,
                    4.0,
                    parameter_name="bad",
                    profile_stats=scalar_stats,
                )
            with self.assertRaises(FloatingPointError) as vector_error:
                _solve_t_vectorized(
                    torch.tensor([value, 1.0]),
                    1.0002,
                    0.01,
                    4.0,
                    parameter_names=["bad", "good"],
                    profile_stats=vector_stats,
                )
            self.assertEqual(str(scalar_error.exception), str(vector_error.exception))


class VectorizedOptimizerTests(unittest.TestCase):
    @staticmethod
    def _optimizer(model, solver: str) -> SBPGL2:
        return SBPGL2(
            model.parameters(),
            lr=0.1,
            delta=0.01,
            parameter_names={id(p): name for name, p in model.named_parameters()},
            solver=solver,
        )

    @staticmethod
    def _run_steps(model, optimizer, steps: int) -> None:
        device = next(model.parameters()).device
        inputs = torch.tensor([
            [0.1, 0.2, 0.3, 0.4],
            [0.4, 0.3, 0.2, 0.1],
        ], device=device)
        targets = torch.tensor([0, 1], device=device)
        for _ in range(steps):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(model(inputs), targets).backward()
            optimizer.step()

    def test_resnet18_one_step_and_gnorm_are_bitwise_equal(self) -> None:
        torch.manual_seed(503)
        reference_model = ResNet18()
        vectorized_model = copy.deepcopy(reference_model)
        for reference_parameter, vectorized_parameter in zip(
            reference_model.parameters(), vectorized_model.parameters()
        ):
            gradient = torch.randn_like(reference_parameter)
            reference_parameter.grad = gradient.clone()
            vectorized_parameter.grad = gradient.clone()
        reference_before = flatten_params(reference_model)
        vectorized_before = flatten_params(vectorized_model)

        self._optimizer(reference_model, "reference").step()
        self._optimizer(vectorized_model, "vectorized").step()
        for expected, actual in zip(
            reference_model.parameters(), vectorized_model.parameters()
        ):
            self.assertTrue(torch.equal(expected, actual))
        expected_gnorm = compute_gnorm_from_update(
            reference_before, flatten_params(reference_model), 0.1
        )
        actual_gnorm = compute_gnorm_from_update(
            vectorized_before, flatten_params(vectorized_model), 0.1
        )
        self.assertEqual(expected_gnorm, actual_gnorm)

    def test_two_hundred_step_trajectory_is_bitwise_equal(self) -> None:
        torch.manual_seed(509)
        reference_model = torch.nn.Linear(4, 2)
        vectorized_model = copy.deepcopy(reference_model)
        reference_optimizer = self._optimizer(reference_model, "reference")
        vectorized_optimizer = self._optimizer(vectorized_model, "vectorized")
        self._run_steps(reference_model, reference_optimizer, 200)
        self._run_steps(vectorized_model, vectorized_optimizer, 200)
        for expected, actual in zip(
            reference_model.parameters(), vectorized_model.parameters()
        ):
            self.assertTrue(torch.equal(expected, actual))

    def test_checkpoint_resume_matches_continuous_execution(self) -> None:
        torch.manual_seed(521)
        continuous_model = torch.nn.Linear(4, 2)
        split_model = copy.deepcopy(continuous_model)
        continuous_optimizer = self._optimizer(continuous_model, "vectorized")
        split_optimizer = self._optimizer(split_model, "vectorized")
        self._run_steps(continuous_model, continuous_optimizer, 200)
        self._run_steps(split_model, split_optimizer, 80)
        checkpoint = copy.deepcopy(build_checkpoint(
            model=split_model,
            optimizer=split_optimizer,
            scheduler=None,
            completed_epoch=1,
            global_update_count=80,
            best_accuracy=0.0,
            experiment_config={"optimizer": "SBPG", "sbpg_solver": "vectorized"},
            csv_path="results/test.csv",
        ))
        restored_model = torch.nn.Linear(4, 2)
        restored_optimizer = self._optimizer(restored_model, "vectorized")
        restore_training_state(
            checkpoint,
            model=restored_model,
            optimizer=restored_optimizer,
            scheduler=None,
        )
        self._run_steps(restored_model, restored_optimizer, 120)
        for expected, actual in zip(
            continuous_model.parameters(), restored_model.parameters()
        ):
            self.assertTrue(torch.equal(expected, actual))

    def test_nonfinite_exit_does_not_update_any_parameter(self) -> None:
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
        optimizer = self._optimizer(model, "vectorized")
        before = [parameter.detach().clone() for parameter in model.parameters()]
        for index, parameter in enumerate(model.parameters()):
            parameter.grad = torch.ones_like(parameter)
            if index == 1:
                parameter.grad.fill_(float("inf"))
        with self.assertRaises(FloatingPointError):
            optimizer.step()
        for expected, actual in zip(before, model.parameters()):
            self.assertTrue(torch.equal(expected, actual))

    def test_storage_alias_falls_back_to_reference(self) -> None:
        storage = torch.randn(6)
        first = torch.nn.Parameter(storage[:4])
        second = torch.nn.Parameter(storage[2:])
        first.grad = torch.ones_like(first)
        second.grad = torch.ones_like(second)
        optimizer = SBPGL2([first, second], lr=0.1, delta=0.01, solver="vectorized")
        with mock.patch("sbpg._solve_t_vectorized") as vectorized_solver:
            optimizer.step()
        vectorized_solver.assert_not_called()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
class VectorizedCudaTests(unittest.TestCase):
    def test_cuda_solver_resnet_step_and_trajectory_are_bitwise_equal(self) -> None:
        device = torch.device("cuda:0")
        a = torch.tensor(
            [0.0, 1e-20, 1.0, 100.0, 1e4, 1e8],
            device=device,
        )
        expected_values = []
        expected_iterations = []
        for value in a:
            scalar_stats = _stats()
            expected_values.append(_solve_t(
                value, 1.0002, 0.01, 4.0, profile_stats=scalar_stats
            ))
            expected_iterations.append(scalar_stats["newton_iterations"])
        expected = torch.stack(expected_values)
        actual, iterations = _solve_t_vectorized(a, 1.0002, 0.01, 4.0)
        self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(expected_iterations, iterations.tolist())

        torch.manual_seed(541)
        torch.cuda.manual_seed_all(541)
        reference_resnet = ResNet18().to(device)
        vectorized_resnet = copy.deepcopy(reference_resnet).to(device)
        for reference_parameter, vectorized_parameter in zip(
            reference_resnet.parameters(), vectorized_resnet.parameters()
        ):
            gradient = torch.randn_like(reference_parameter)
            reference_parameter.grad = gradient.clone()
            vectorized_parameter.grad = gradient.clone()
        reference_before = flatten_params(reference_resnet)
        vectorized_before = flatten_params(vectorized_resnet)
        VectorizedOptimizerTests._optimizer(reference_resnet, "reference").step()
        VectorizedOptimizerTests._optimizer(vectorized_resnet, "vectorized").step()
        for expected_parameter, actual_parameter in zip(
            reference_resnet.parameters(), vectorized_resnet.parameters()
        ):
            self.assertTrue(torch.equal(expected_parameter, actual_parameter))
        reference_gnorm = compute_gnorm_from_update(
            reference_before, flatten_params(reference_resnet), 0.1
        )
        vectorized_gnorm = compute_gnorm_from_update(
            vectorized_before, flatten_params(vectorized_resnet), 0.1
        )
        self.assertEqual(reference_gnorm, vectorized_gnorm)

        reference_model = torch.nn.Linear(4, 2).to(device)
        vectorized_model = copy.deepcopy(reference_model).to(device)
        reference_optimizer = VectorizedOptimizerTests._optimizer(
            reference_model, "reference"
        )
        vectorized_optimizer = VectorizedOptimizerTests._optimizer(
            vectorized_model, "vectorized"
        )
        VectorizedOptimizerTests._run_steps(
            reference_model, reference_optimizer, 200
        )
        VectorizedOptimizerTests._run_steps(
            vectorized_model, vectorized_optimizer, 200
        )
        for expected_parameter, actual_parameter in zip(
            reference_model.parameters(), vectorized_model.parameters()
        ):
            self.assertTrue(torch.equal(expected_parameter, actual_parameter))

from __future__ import annotations

import copy
import math
import unittest
import warnings

import torch

from models.resnet import ResNet18
from sbpg import SBPGL2, _solve_t, _solve_t_chunked
from utils.checkpoint import build_checkpoint, restore_training_state
from utils.metrics import compute_gnorm_from_update, flatten_params


CHUNK_SIZES = (1, 2, 4, 8)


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


def _semantic_stats(stats: dict) -> dict:
    result = dict(stats)
    result.pop("status_item_calls")
    return result


class ChunkedSolverTests(unittest.TestCase):
    CASES_BY_ITERATION = {
        1: (1.3239093558093475e-07, 1.0342629872736688, 9.394310509668281e-05, 6.0),
        2: (314.8169608580739, 1.0676342941668624, 6.659569762515263e-05, 6.0),
        3: (2859.6620463868203, 1.0239326334672536, 0.0001482630688614469, 4.0),
        4: (97009.28110639783, 1.0000055382299837, 1.9715309071673718e-05, 3.0),
        5: (12.657455849700328, 1.2345491182147015, 0.8838971962484339, 6.0),
        6: (90.15049997237979, 1.000333756309815, 0.20215329316916428, 4.0),
        7: (6.087891813794485, 1.0015681290652394, 8.14356200112375, 6.0),
        8: (126498.98633034411, 1.3231513620063506, 0.0025205416368024444, 4.0),
    }

    def _assert_solver_equal(
        self,
        a_value: float,
        b: float,
        delta: float,
        r: float,
        dtype: torch.dtype,
        *,
        max_iter: int = 50,
    ) -> None:
        a = torch.tensor(a_value, dtype=dtype)
        reference_stats = _stats()
        with warnings.catch_warnings(record=True) as reference_warnings:
            warnings.simplefilter("always")
            expected = _solve_t(
                a,
                b,
                delta,
                r,
                max_iter=max_iter,
                parameter_name="parameter",
                profile_stats=reference_stats,
            )

        for chunk_size in CHUNK_SIZES:
            chunked_stats = _stats()
            with warnings.catch_warnings(record=True) as chunked_warnings:
                warnings.simplefilter("always")
                actual = _solve_t_chunked(
                    a,
                    b,
                    delta,
                    r,
                    max_iter=max_iter,
                    parameter_name="parameter",
                    profile_stats=chunked_stats,
                    chunk_size=chunk_size,
                )
            self.assertTrue(torch.equal(expected, actual), (dtype, chunk_size))
            self.assertEqual(
                _semantic_stats(reference_stats),
                _semantic_stats(chunked_stats),
            )
            self.assertEqual(
                [str(item.message) for item in reference_warnings],
                [str(item.message) for item in chunked_warnings],
            )
            expected_syncs = math.ceil(
                reference_stats["newton_iterations"] / chunk_size
            )
            self.assertEqual(chunked_stats["status_item_calls"], expected_syncs)

    def test_cpu_fp32_fp64_edge_values_are_bitwise_equal(self) -> None:
        for dtype in (torch.float32, torch.float64):
            for a_value in (0.0, 1e-30, 1e-12, 1.0, 1e4, 1e12):
                with self.subTest(dtype=dtype, a=a_value):
                    self._assert_solver_equal(a_value, 1.0002, 0.01, 4.0, dtype)

    def test_inputs_converging_in_one_to_eight_iterations(self) -> None:
        for expected_iterations, values in self.CASES_BY_ITERATION.items():
            with self.subTest(iterations=expected_iterations):
                a_value, b, delta, r = values
                stats = _stats()
                _solve_t(
                    torch.tensor(a_value, dtype=torch.float32),
                    b,
                    delta,
                    r,
                    profile_stats=stats,
                )
                self.assertEqual(stats["newton_iterations"], expected_iterations)
                self._assert_solver_equal(
                    a_value, b, delta, r, torch.float32
                )

    def test_max_iteration_warning_and_value_are_identical(self) -> None:
        self._assert_solver_equal(
            1e8,
            1.0002,
            0.01,
            4.0,
            torch.float32,
            max_iter=2,
        )

    def test_positivity_backtrack_path_is_identical(self) -> None:
        # Negative a is outside the optimizer contract, but deliberately drives
        # the first raw Newton candidate below zero and exercises the safeguard.
        self._assert_solver_equal(
            -99010.77522364014,
            9.058750565043145,
            0.019484851277013975,
            5.0,
            torch.float32,
            max_iter=8,
        )

    def test_nonfinite_detection_matches_reference(self) -> None:
        for a_value in (float("nan"), float("inf"), -float("inf")):
            for chunk_size in CHUNK_SIZES:
                reference_stats = _stats()
                chunked_stats = _stats()
                with self.subTest(a=a_value, chunk_size=chunk_size):
                    with self.assertRaises(FloatingPointError) as reference_error:
                        _solve_t(
                            torch.tensor(a_value),
                            1.0002,
                            0.01,
                            4.0,
                            parameter_name="parameter",
                            profile_stats=reference_stats,
                        )
                    with self.assertRaises(FloatingPointError) as chunked_error:
                        _solve_t_chunked(
                            torch.tensor(a_value),
                            1.0002,
                            0.01,
                            4.0,
                            parameter_name="parameter",
                            profile_stats=chunked_stats,
                            chunk_size=chunk_size,
                        )
                    self.assertEqual(
                        str(reference_error.exception),
                        str(chunked_error.exception),
                    )
                    self.assertEqual(
                        _semantic_stats(reference_stats),
                        _semantic_stats(chunked_stats),
                    )

    def test_delta_zero_and_configuration_validation(self) -> None:
        a = torch.tensor(3.0)
        for chunk_size in CHUNK_SIZES:
            self.assertTrue(torch.equal(
                _solve_t(a, 1.25, 0.0, 4.0),
                _solve_t_chunked(a, 1.25, 0.0, 4.0, chunk_size=chunk_size),
            ))
        with self.assertRaises(ValueError):
            _solve_t_chunked(a, 1.25, 0.01, 4.0, chunk_size=3)


class ChunkedOptimizerTests(unittest.TestCase):
    @staticmethod
    def _optimizer(model, solver: str, chunk_size: int = 4) -> SBPGL2:
        return SBPGL2(
            model.parameters(),
            lr=0.1,
            delta=0.01,
            parameter_names={id(p): name for name, p in model.named_parameters()},
            solver=solver,
            newton_chunk_size=chunk_size,
        )

    def test_resnet18_one_step_and_gnorm_are_bitwise_equal(self) -> None:
        torch.manual_seed(101)
        reference_model = ResNet18()
        chunked_model = copy.deepcopy(reference_model)
        for reference_parameter, chunked_parameter in zip(
            reference_model.parameters(), chunked_model.parameters()
        ):
            gradient = torch.randn_like(reference_parameter)
            reference_parameter.grad = gradient.clone()
            chunked_parameter.grad = gradient.clone()

        reference_before = flatten_params(reference_model)
        chunked_before = flatten_params(chunked_model)
        reference_optimizer = self._optimizer(reference_model, "reference")
        reference_optimizer.step()

        for chunk_size in CHUNK_SIZES:
            candidate_model = copy.deepcopy(chunked_model)
            for source, candidate in zip(
                chunked_model.parameters(), candidate_model.parameters()
            ):
                candidate.grad = source.grad.clone()
            candidate_optimizer = self._optimizer(
                candidate_model, "chunked", chunk_size
            )
            candidate_optimizer.step()
            for expected, actual in zip(
                reference_model.parameters(), candidate_model.parameters()
            ):
                self.assertTrue(torch.equal(expected, actual), chunk_size)
            expected_gnorm = compute_gnorm_from_update(
                reference_before,
                flatten_params(reference_model),
                0.1,
            )
            actual_gnorm = compute_gnorm_from_update(
                chunked_before,
                flatten_params(candidate_model),
                0.1,
            )
            self.assertEqual(expected_gnorm, actual_gnorm)

    @staticmethod
    def _run_linear_steps(model, optimizer, steps: int) -> None:
        device = next(model.parameters()).device
        inputs = torch.tensor([
            [0.1, 0.2, 0.3, 0.4],
            [0.4, 0.3, 0.2, 0.1],
        ], device=device)
        targets = torch.tensor([0, 1], device=device)
        if inputs.device != device or targets.device != device:
            raise RuntimeError("linear-step fixtures must match the model device")
        for _ in range(steps):
            optimizer.zero_grad()
            torch.nn.functional.cross_entropy(model(inputs), targets).backward()
            optimizer.step()

    def test_one_hundred_step_trajectory_is_bitwise_equal(self) -> None:
        torch.manual_seed(211)
        reference_model = torch.nn.Linear(4, 2)
        initial_model = copy.deepcopy(reference_model)
        reference_optimizer = self._optimizer(reference_model, "reference")
        self._run_linear_steps(reference_model, reference_optimizer, 100)

        for chunk_size in CHUNK_SIZES:
            candidate_model = copy.deepcopy(initial_model)
            candidate_optimizer = self._optimizer(
                candidate_model, "chunked", chunk_size
            )
            self._run_linear_steps(candidate_model, candidate_optimizer, 100)
            for expected, actual in zip(
                reference_model.parameters(), candidate_model.parameters()
            ):
                self.assertTrue(torch.equal(expected, actual), chunk_size)

    def test_checkpoint_resume_matches_continuous_chunked_execution(self) -> None:
        torch.manual_seed(307)
        continuous_model = torch.nn.Linear(4, 2)
        resumed_model = copy.deepcopy(continuous_model)
        continuous_optimizer = self._optimizer(
            continuous_model, "chunked", 4
        )
        resumed_optimizer = self._optimizer(resumed_model, "chunked", 4)

        self._run_linear_steps(continuous_model, continuous_optimizer, 100)
        self._run_linear_steps(resumed_model, resumed_optimizer, 40)
        checkpoint = copy.deepcopy(build_checkpoint(
            model=resumed_model,
            optimizer=resumed_optimizer,
            scheduler=None,
            completed_epoch=1,
            global_update_count=40,
            best_accuracy=0.0,
            experiment_config={
                "optimizer": "SBPG",
                "sbpg_solver": "chunked",
                "sbpg_newton_chunk_size": 4,
            },
            csv_path="results/test.csv",
        ))

        restored_model = torch.nn.Linear(4, 2)
        restored_optimizer = self._optimizer(restored_model, "chunked", 4)
        completed_epoch, updates, _ = restore_training_state(
            checkpoint,
            model=restored_model,
            optimizer=restored_optimizer,
            scheduler=None,
        )
        self.assertEqual(completed_epoch, 1)
        self.assertEqual(updates, 40)
        self._run_linear_steps(restored_model, restored_optimizer, 60)

        for expected, actual in zip(
            continuous_model.parameters(), restored_model.parameters()
        ):
            self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(
            continuous_optimizer.state_dict(), restored_optimizer.state_dict()
        )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
class ChunkedCudaTests(unittest.TestCase):
    def test_cuda_solver_and_optimizer_are_bitwise_equal(self) -> None:
        device = torch.device("cuda:0")
        for dtype in (torch.float32, torch.float64):
            for a_value in (0.0, 1e-20, 1.0, 100.0, 1e8):
                a = torch.tensor(a_value, dtype=dtype, device=device)
                expected = _solve_t(a, 1.0002, 0.01, 4.0)
                for chunk_size in CHUNK_SIZES:
                    actual = _solve_t_chunked(
                        a, 1.0002, 0.01, 4.0, chunk_size=chunk_size
                    )
                    self.assertTrue(torch.equal(expected, actual))

        torch.manual_seed(401)
        torch.cuda.manual_seed_all(401)
        reference_model = torch.nn.Linear(4, 2)
        reference_model = reference_model.to(device)
        initial_model = copy.deepcopy(reference_model)
        self.assertEqual(next(reference_model.parameters()).device, device)
        self.assertEqual(next(initial_model.parameters()).device, device)
        for expected, actual in zip(
            reference_model.parameters(), initial_model.parameters()
        ):
            self.assertTrue(torch.equal(expected, actual))
        reference_optimizer = ChunkedOptimizerTests._optimizer(
            reference_model, "reference"
        )
        ChunkedOptimizerTests._run_linear_steps(
            reference_model, reference_optimizer, 200
        )
        for chunk_size in CHUNK_SIZES:
            candidate_model = copy.deepcopy(initial_model)
            candidate_model = candidate_model.to(device)
            self.assertEqual(next(candidate_model.parameters()).device, device)
            for expected, actual in zip(
                initial_model.parameters(), candidate_model.parameters()
            ):
                self.assertTrue(torch.equal(expected, actual))
            candidate_optimizer = ChunkedOptimizerTests._optimizer(
                candidate_model, "chunked", chunk_size
            )
            ChunkedOptimizerTests._run_linear_steps(
                candidate_model, candidate_optimizer, 200
            )
            for expected, actual in zip(
                reference_model.parameters(), candidate_model.parameters()
            ):
                self.assertTrue(torch.equal(expected, actual), chunk_size)

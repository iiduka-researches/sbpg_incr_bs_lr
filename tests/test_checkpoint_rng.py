from __future__ import annotations

import copy
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from utils.checkpoint import capture_rng_state, restore_rng_state


class CheckpointRngTests(unittest.TestCase):
    def test_cpu_python_and_numpy_rng_state_round_trip(self) -> None:
        random.seed(101)
        np.random.seed(102)
        torch.manual_seed(103)
        state = capture_rng_state()
        expected = (random.random(), np.random.random(), torch.rand(4))

        random.random()
        np.random.random()
        torch.rand(4)
        restore_rng_state(state)

        self.assertEqual(random.random(), expected[0])
        self.assertEqual(np.random.random(), expected[1])
        self.assertTrue(torch.equal(torch.rand(4), expected[2]))

    def test_legacy_single_gpu_byte_list_is_normalized(self) -> None:
        state = capture_rng_state()
        state["torch_cuda"] = [1, 2, 255, 0]

        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.device_count", return_value=1),
            mock.patch("torch.cuda.set_rng_state_all") as setter,
        ):
            restore_rng_state(state)

        restored = setter.call_args.args[0]
        self.assertEqual(len(restored), 1)
        self.assertEqual(restored[0].dtype, torch.uint8)
        self.assertEqual(restored[0].device.type, "cpu")
        self.assertEqual(restored[0].tolist(), [1, 2, 255, 0])

    def test_multi_gpu_tuple_and_non_byte_tensors_are_normalized(self) -> None:
        state = capture_rng_state()
        state["torch_cuda"] = (
            torch.tensor([1, 2], dtype=torch.int64),
            np.array([3, 4], dtype=np.int16),
        )

        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.device_count", return_value=2),
            mock.patch("torch.cuda.set_rng_state_all") as setter,
        ):
            restore_rng_state(state)

        restored = setter.call_args.args[0]
        self.assertEqual([item.tolist() for item in restored], [[1, 2], [3, 4]])
        self.assertTrue(all(item.dtype == torch.uint8 for item in restored))
        self.assertTrue(all(item.device.type == "cpu" for item in restored))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_rng_state_round_trip_single_gpu(self) -> None:
        with torch.cuda.device(0):
            torch.cuda.manual_seed(201)
            state = capture_rng_state()
            expected = torch.rand(8, device="cuda")
            torch.rand(8, device="cuda")
            restore_rng_state(state)
            actual = torch.rand(8, device="cuda")
        self.assertTrue(torch.equal(actual, expected))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_rng_restore_after_save_and_device_load(self) -> None:
        state = capture_rng_state()
        expected_states = [item.clone() for item in state["torch_cuda"]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rng.pt"
            torch.save(copy.deepcopy(state), path)
            try:
                loaded = torch.load(path, map_location="cuda", weights_only=False)
            except TypeError:
                loaded = torch.load(path, map_location="cuda")

        # This is the production resume condition: map_location moved even the
        # originally-CPU RNG tensors to CUDA.  restore_rng_state must move them back.
        self.assertTrue(all(item.device.type == "cuda" for item in loaded["torch_cuda"]))
        restore_rng_state(loaded)
        actual_states = torch.cuda.get_rng_state_all()
        self.assertEqual(len(actual_states), len(expected_states))
        for actual, expected in zip(actual_states, expected_states):
            self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()

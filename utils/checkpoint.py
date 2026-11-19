from __future__ import annotations

import os
import random
import json
import warnings
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import torch


CHECKPOINT_FORMAT_VERSION = 1
EPOCH_TRANSACTION_FORMAT_VERSION = 1


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _cpu_byte_rng_state(value: Any, *, name: str) -> torch.Tensor:
    """Return one RNG state in the form required by PyTorch RNG setters."""
    if isinstance(value, torch.Tensor):
        tensor = value.detach()
    else:
        if isinstance(value, (bytes, bytearray, memoryview)):
            value = list(value)
        try:
            tensor = torch.as_tensor(value)
        except (TypeError, ValueError, RuntimeError) as error:
            raise ValueError(f"{name} is not a compatible RNG state") from error

    if tensor.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional, got shape {tuple(tensor.shape)}"
        )
    if tensor.dtype != torch.uint8:
        if tensor.dtype.is_floating_point or tensor.dtype.is_complex:
            raise ValueError(f"{name} must contain integer byte values")
        if tensor.numel() and (
            int(tensor.min().item()) < 0 or int(tensor.max().item()) > 255
        ):
            raise ValueError(f"{name} contains values outside the byte range")
    return tensor.to(device="cpu", dtype=torch.uint8).contiguous()


def _cuda_rng_states(value: Any) -> list[torch.Tensor]:
    """Normalize canonical and legacy single-/multi-GPU RNG representations."""
    if isinstance(value, (torch.Tensor, np.ndarray, bytes, bytearray, memoryview)):
        values = [value]
    elif isinstance(value, (list, tuple)):
        # A serialized single-device state may itself be a list/tuple of bytes.
        is_byte_sequence = all(
            isinstance(item, (int, np.integer)) for item in value
        )
        values = [value] if is_byte_sequence else list(value)
    else:
        raise ValueError(
            "checkpoint CUDA RNG state must be a state or a list of states"
        )

    return [
        _cpu_byte_rng_state(item, name=f"checkpoint CUDA RNG state {index}")
        for index, item in enumerate(values)
    ]


def restore_rng_state(state: Mapping[str, Any]) -> None:
    required = {"python", "numpy", "torch_cpu", "torch_cuda"}
    missing = sorted(required - set(state))
    if missing:
        raise ValueError(f"checkpoint RNG state is missing: {', '.join(missing)}")

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(
        _cpu_byte_rng_state(state["torch_cpu"], name="checkpoint CPU RNG state")
    )
    if torch.cuda.is_available():
        cuda_states = _cuda_rng_states(state["torch_cuda"])
        if len(cuda_states) != torch.cuda.device_count():
            raise ValueError(
                "checkpoint CUDA RNG state count does not match visible devices: "
                f"{len(cuda_states)} != {torch.cuda.device_count()}"
            )
        torch.cuda.set_rng_state_all(cuda_states)


def atomic_torch_save(state: Mapping[str, Any], checkpoint_path: str | Path) -> None:
    destination = Path(checkpoint_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.tmp")

    try:
        with temporary.open("wb") as handle:
            torch.save(dict(state), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def epoch_transaction_path(checkpoint_path: str | Path) -> Path:
    destination = Path(checkpoint_path)
    return destination.with_name(f"{destination.name}.epoch-transaction.json")


def atomic_json_save(state: Mapping[str, Any], destination_path: str | Path) -> None:
    destination = Path(destination_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f"{destination.name}.tmp")

    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(dict(state), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def load_checkpoint(
    checkpoint_path: str | Path,
    *,
    map_location: torch.device | str,
) -> dict[str, Any]:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")

    try:
        checkpoint = torch.load(
            path,
            map_location=map_location,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(path, map_location=map_location)

    if not isinstance(checkpoint, dict):
        raise ValueError(f"checkpoint must contain a dictionary: {path}")
    if checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            "unsupported checkpoint format version: "
            f"{checkpoint.get('format_version')!r}"
        )
    return checkpoint


def validate_experiment_config(
    saved: Mapping[str, Any],
    current: Mapping[str, Any],
) -> None:
    required_keys = [
        "dataset",
        "dataset_config",
        "model",
        "mode",
        "condition",
        "optimizer",
        "learning_rate_schedule",
        "seed",
        "batch_size",
        "planned_epochs",
        "initial_learning_rate",
        "lambda2",
        "r",
        "delta",
        "batch_size_schedule",
        "learning_rate_schedule_config",
        "max_batches",
        "max_test_batches",
        "gnorm_every",
        "deterministic",
        "num_workers",
    ]
    differences = []
    for key in required_keys:
        if key not in saved:
            differences.append(f"{key}: missing from checkpoint")
        elif key not in current:
            differences.append(f"{key}: missing from current configuration")
        else:
            differences.extend(
                _config_differences(saved[key], current[key], path=key)
            )
    if differences:
        raise ValueError(
            "checkpoint experiment configuration mismatch:\n  "
            + "\n  ".join(differences)
        )

    # Solver selection was added after checkpoint format version 1.  Missing
    # values in older SBPG checkpoints mean the historical reference solver.
    optimizer_name = current.get("optimizer", saved.get("optimizer"))
    if optimizer_name == "SBPG":
        saved_solver = saved.get("sbpg_solver", "reference")
        current_solver = current.get("sbpg_solver", "reference")
        if saved_solver != current_solver:
            raise ValueError(
                "checkpoint experiment configuration mismatch:\n  "
                "sbpg_solver: "
                f"checkpoint={saved_solver!r}, current={current_solver!r}"
            )
        saved_chunk_size = saved.get("sbpg_newton_chunk_size")
        current_chunk_size = current.get("sbpg_newton_chunk_size")
        if (
            current_solver == "chunked"
            and saved_chunk_size != current_chunk_size
        ):
            raise ValueError(
                "checkpoint experiment configuration mismatch:\n  "
                "sbpg_newton_chunk_size: "
                f"checkpoint={saved_chunk_size!r}, current={current_chunk_size!r}"
            )

    environment_differences = _config_differences(
        saved.get("environment"),
        current.get("environment"),
        path="environment",
    )
    if environment_differences:
        warnings.warn(
            "checkpoint runtime environment differs from the current runtime; "
            "resume will continue without a bitwise reproducibility guarantee:\n  "
            + "\n  ".join(environment_differences),
            RuntimeWarning,
            stacklevel=2,
        )


def _config_differences(saved: Any, current: Any, *, path: str) -> list[str]:
    if isinstance(saved, Mapping) and isinstance(current, Mapping):
        differences = []
        keys = sorted(set(saved) | set(current))
        for key in keys:
            child_path = f"{path}.{key}"
            if key not in saved:
                differences.append(f"{child_path}: missing from checkpoint")
            elif key not in current:
                differences.append(
                    f"{child_path}: missing from current configuration"
                )
            else:
                differences.extend(
                    _config_differences(
                        saved[key],
                        current[key],
                        path=child_path,
                    )
                )
        return differences

    if (
        isinstance(saved, (list, tuple))
        and isinstance(current, (list, tuple))
    ):
        differences = []
        if len(saved) != len(current):
            differences.append(
                f"{path}.length: checkpoint={len(saved)!r}, "
                f"current={len(current)!r}"
            )
        for index, (saved_item, current_item) in enumerate(
            zip(saved, current)
        ):
            differences.extend(
                _config_differences(
                    saved_item,
                    current_item,
                    path=f"{path}[{index}]",
                )
            )
        return differences

    if saved != current:
        return [f"{path}: checkpoint={saved!r}, current={current!r}"]
    return []


def model_for_state_dict(model: torch.nn.Module) -> torch.nn.Module:
    return model


def build_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[object],
    completed_epoch: int,
    global_update_count: int,
    best_accuracy: float,
    experiment_config: Mapping[str, Any],
    csv_path: str,
) -> dict[str, Any]:
    return {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_state": model_for_state_dict(model).state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "completed_epoch": int(completed_epoch),
        "global_update_count": int(global_update_count),
        "best_accuracy": float(best_accuracy),
        "rng_state": capture_rng_state(),
        "experiment_config": dict(experiment_config),
        "csv_path": str(csv_path),
    }


def restore_training_state(
    checkpoint: Mapping[str, Any],
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[object],
) -> tuple[int, int, float]:
    required = [
        "model_state",
        "optimizer_state",
        "scheduler_state",
        "completed_epoch",
        "global_update_count",
        "best_accuracy",
        "rng_state",
    ]
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise ValueError(f"checkpoint is missing fields: {', '.join(missing)}")

    model_for_state_dict(model).load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])

    saved_scheduler_state = checkpoint["scheduler_state"]
    if scheduler is None and saved_scheduler_state is not None:
        raise ValueError("checkpoint has scheduler state but current run has no scheduler")
    if scheduler is not None and saved_scheduler_state is None:
        raise ValueError("checkpoint has no scheduler state for current scheduler")
    if scheduler is not None:
        scheduler.load_state_dict(saved_scheduler_state)

    restore_rng_state(checkpoint["rng_state"])
    return (
        int(checkpoint["completed_epoch"]),
        int(checkpoint["global_update_count"]),
        float(checkpoint["best_accuracy"]),
    )

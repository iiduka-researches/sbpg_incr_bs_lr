#!/usr/bin/env python3
"""Run main.py from a small YAML experiment config."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import shlex
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils import BATCH_SIZE_FIXED, LAMBDA2, SBPG_R
from utils.conditions import resolve_expected_conditions
from utils.case_spec import (
    case_batch_schedule,
    case_schedule_names,
    case_schedule_specs,
    optimizers_for_step,
)
from utils.environment import runtime_environment
from utils.lr_config import load_lr_config


MAIN_ARG_NAMES = {
    "lr",
    "epochs",
    "max_batches",
    "max_test_batches",
    "cuda_device",
    "num_workers",
    "deterministic",
    "gnorm_every",
    "sbpg_solver",
    "sbpg_newton_chunk_size",
    "optimizer",
    "delta",
    "mode",
    "lr_schedule",
    "bs_schedule",
    "bs_poly_power",
    "lr_config",
    "dataset",
    "data_root",
    "model",
    "experiment_step",
    "selection_file",
}

RUNNER_ARG_NAMES = {
    "seeds",
    "results_dir",
}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run main.py once per seed using a YAML experiment config."
    )
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="YAML experiment config path",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print commands without running them",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="debug only; paper experiments must use a new results directory",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume an existing parent run without replacing its metadata",
    )
    parser.add_argument(
        "--allow_debug_limits",
        action="store_true",
        help="allow configs that set max_batches or max_test_batches",
    )
    return parser.parse_args()


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError(f"config must be a YAML mapping: {config_path}")
    return config


def validate_config(config: dict[str, Any]) -> None:
    allowed = MAIN_ARG_NAMES | RUNNER_ARG_NAMES
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(f"unknown config key(s): {', '.join(unknown)}")

    seeds = config.get("seeds")
    if seeds is None:
        raise ValueError("config must define seeds")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("seeds must be a non-empty list")
    if any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("seeds must contain only integers")

    results_dir = config.get("results_dir")
    if results_dir is None:
        raise ValueError("config must define results_dir")
    if not isinstance(results_dir, str) or not results_dir:
        raise ValueError("results_dir must be a non-empty string")

    optimizer = config.get("optimizer")
    if optimizer is not None and str(optimizer).strip().lower() not in {
        "sgd",
        "adam",
        "sbpg",
    }:
        raise ValueError("optimizer must be one of: sgd, adam, sbpg")

    mode = str(config.get("mode", "single")).strip().lower()
    step = str(config.get("experiment_step", "sbpg"))
    expected_seeds = {
        "sbpg": [0, 1, 2],
        "baseline-selection": [0],
        "baseline-final": [1, 2],
    }
    if mode in {"case1", "case2", "case3", "case4"}:
        if config["seeds"] != expected_seeds.get(step):
            raise ValueError(f"{step} requires seeds {expected_seeds.get(step)}")
        if step == "baseline-final" and not config.get("selection_file"):
            raise ValueError("baseline-final requires selection_file")


def validate_debug_limits(config: dict[str, Any], *, allow_debug_limits: bool) -> None:
    debug_keys = [
        key for key in ["max_batches", "max_test_batches"]
        if config.get(key) is not None
    ]
    if debug_keys and not allow_debug_limits:
        formatted = ", ".join(debug_keys)
        raise ValueError(
            "debug limit(s) found in config: "
            f"{formatted}. Add --allow_debug_limits only for debug runs."
        )


def add_config_arg(cmd: list[str], name: str, value: Any) -> None:
    if value is None:
        return
    if isinstance(value, bool):
        if name == "deterministic":
            cmd.append(f"--{name}" if value else f"--no-{name}")
            return
        if value:
            cmd.append(f"--{name}")
        return
    cmd.extend([f"--{name}", str(value)])


def build_command(
    config: dict[str, Any],
    seed: int,
    results_csv: Path,
    *,
    resume: bool = False,
) -> list[str]:
    cmd = [
        sys.executable,
        "main.py",
        "--seed",
        str(seed),
        "--results_csv",
        results_csv.as_posix(),
    ]

    for name in sorted(MAIN_ARG_NAMES):
        add_config_arg(cmd, name, config.get(name))
    if resume:
        cmd.append("--resume")

    return cmd


def build_baseline_selection_command(
    config: dict[str, Any], results_dir: Path
) -> list[str]:
    return [
        sys.executable,
        "scripts/select_best.py",
        "--kind",
        "baseline",
        "--csv",
        (results_dir / "seed0.csv").as_posix(),
        "--dataset",
        str(config_value(config, "dataset", "cifar10")).strip().lower(),
        "--case",
        str(config["mode"]).strip().lower(),
        "--output",
        (results_dir / "best.yaml").as_posix(),
    ]


def display_command(cmd: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def git_output(repo_root: Path, args: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def git_commit_hash(repo_root: Path) -> str | None:
    return git_output(repo_root, ["rev-parse", "HEAD"])


def git_dirty(repo_root: Path) -> bool | None:
    status = git_output(repo_root, ["status", "--porcelain"])
    if status is None:
        return None
    return bool(status)


def config_value(config: dict[str, Any], name: str, default: Any) -> Any:
    value = config.get(name)
    return default if value is None else value


def build_metadata(
    *,
    config: dict[str, Any],
    config_path: Path,
    results_dir: Path,
    commands: list[list[str]],
    repo_root: Path,
    allow_debug_limits: bool,
    dry_run: bool,
    overwrite: bool,
) -> dict[str, Any]:
    environment = runtime_environment(
        config_value(config, "cuda_device", 0),
        deterministic=config_value(config, "deterministic", True),
    )
    mode = config_value(config, "mode", "single")
    normalized_mode = str(mode).strip().lower()
    planned_epochs = int(config_value(config, "epochs", 300))
    expected_seeds = list(config["seeds"])
    lr_config = config.get("lr_config")
    if lr_config is not None:
        lr_config_path = Path(lr_config)
        if not lr_config_path.is_absolute():
            lr_config_path = repo_root / lr_config_path
        lr_config = str(lr_config_path)
    case_specs = (
        case_schedule_specs(normalized_mode, planned_epochs)
        if normalized_mode in {"case1", "case2", "case3", "case4"}
        else []
    )
    initial_learning_rates = sorted(
        {float(schedule["init_lr"]) for _, schedule in case_specs}
    )
    sbpg_initial_lr = (
        initial_learning_rates[0]
        if len(initial_learning_rates) == 1
        else (
            float(load_lr_config(lr_config)["init_lr"])
            if lr_config is not None
            else 0.1
        )
    )
    selected = None
    selection_file = config.get("selection_file")
    if selection_file is not None:
        selection_path = Path(selection_file)
        if not selection_path.is_absolute():
            selection_path = repo_root / selection_path
        with selection_path.open("r", encoding="utf-8") as handle:
            selection_document = yaml.safe_load(handle)
        if not isinstance(selection_document, dict):
            raise ValueError("selection_file must contain a YAML mapping")
        dataset = str(config_value(config, "dataset", "cifar10")).strip().lower()
        if selection_document.get("dataset") != dataset or selection_document.get("case") != normalized_mode:
            raise ValueError("selection_file dataset/case does not match config")
        selected = selection_document.get("selected")
        if not isinstance(selected, dict):
            raise ValueError("selection_file must define selected conditions")
        expected_schedules = set(case_schedule_names(normalized_mode, planned_epochs))
        if set(selected) != {"SGD", "Adam"} or any(
            not isinstance(schedule, str) or schedule not in expected_schedules
            for schedule in selected.values()
        ):
            raise ValueError("selection_file must contain valid SGD and Adam conditions")
    expected_conditions = resolve_expected_conditions(
        mode=mode,
        optimizer=config.get("optimizer"),
        lr_schedule=config.get("lr_schedule"),
        lr_config=lr_config,
        experiment_step=config_value(config, "experiment_step", "sbpg"),
        selected=selected,
        epochs=planned_epochs,
    )
    step_optimizers = (
        list(optimizers_for_step(config_value(config, "experiment_step", "sbpg")))
        if case_specs
        else []
    )
    actual_schedule_specs = {
        optimizer_name: [
            {"name": name, **schedule}
            for name, schedule in case_specs
            if selected is None or selected[optimizer_name] == name
        ]
        for optimizer_name in step_optimizers
    }
    actual_schedule_configs = [
        schedule
        for schedules in actual_schedule_specs.values()
        for schedule in schedules
    ]
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "seeds": config["seeds"],
        "expected_seeds": expected_seeds,
        "expected_conditions": expected_conditions,
        "results_dir": results_dir.as_posix(),
        "dataset": str(config_value(config, "dataset", "cifar10")).strip().lower(),
        "model": str(config_value(config, "model", "resnet18_cifar")).strip().lower(),
        "mode": mode,
        "experiment_step": config_value(config, "experiment_step", "sbpg"),
        "optimizer": (
            step_optimizers if case_specs else config_value(config, "optimizer", "adam")
        ),
        "case": normalized_mode if case_specs else None,
        "learning_rate_schedules": actual_schedule_specs,
        "initial_learning_rates": initial_learning_rates,
        "alpha_max_values": sorted({
            float(schedule["lr_max"])
            for schedule in actual_schedule_configs
            if "lr_max" in schedule
        }),
        "lr_schedule": config.get("lr_schedule"),
        "bs_schedule": (
            case_batch_schedule(normalized_mode)
            if case_specs
            else config.get("bs_schedule")
        ),
        "bs_poly_power": config.get("bs_poly_power"),
        "fixed_batch_size": BATCH_SIZE_FIXED,
        "epochs": planned_epochs,
        "planned_epochs": planned_epochs,
        "max_batches": config.get("max_batches"),
        "max_test_batches": config.get("max_test_batches"),
        "num_workers": config_value(config, "num_workers", 2),
        "cuda_device": config_value(config, "cuda_device", 0),
        "deterministic": config_value(config, "deterministic", True),
        "environment": environment,
        "python_version": environment["python_version"],
        "pytorch_version": environment["pytorch_version"],
        "cuda_version": environment["cuda_version"],
        "cudnn_version": environment["cudnn_version"],
        "gpu_name": environment["gpu_name"],
        "visible_gpu_count": environment["visible_gpu_count"],
        "used_gpu_count": environment["used_gpu_count"],
        "lr": (
            sbpg_initial_lr if case_specs else config_value(config, "lr", 0.0001)
        ),
        "optimizer_lr": (
            sbpg_initial_lr if case_specs else config_value(config, "lr", 0.0001)
        ),
        "sbpg_lr": sbpg_initial_lr,
        "sbpg_alpha0": sbpg_initial_lr,
        "sbpg_alpha_min": 0.0,
        "lambda2": LAMBDA2,
        "delta": config_value(config, "delta", 1e-2),
        "r": SBPG_R,
        "train_loss_definition": (
            "epoch_end_full_training_cross_entropy_"
            "plus_lambda2_l2_squared"
        ),
        "train_loss_dataset": "training_split_without_augmentation",
        "train_loss_model_mode": "eval",
        "python_executable": sys.executable,
        "commands": commands,
        "command_list": commands,
        "git_commit_hash": git_commit_hash(repo_root),
        "git_dirty": git_dirty(repo_root),
        "allow_debug_limits": allow_debug_limits,
        "dry_run": dry_run,
        "overwrite": overwrite,
    }


def write_run_metadata(
    *,
    config: dict[str, Any],
    config_path: Path,
    results_dir: Path,
    commands: list[list[str]],
    repo_root: Path,
    args: argparse.Namespace,
) -> None:
    absolute_results_dir = repo_root / results_dir
    absolute_results_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(config_path, absolute_results_dir / "config.yaml")

    metadata = build_metadata(
        config=config,
        config_path=config_path,
        results_dir=results_dir,
        commands=commands,
        repo_root=repo_root,
        allow_debug_limits=args.allow_debug_limits,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
    )
    metadata_path = absolute_results_dir / "metadata.json"
    temporary_path = metadata_path.with_name("metadata.json.tmp")
    with temporary_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary_path, metadata_path)


def validate_resume_run_files(
    *,
    config: dict[str, Any],
    results_dir: Path,
    repo_root: Path,
) -> None:
    absolute_results_dir = repo_root / results_dir
    saved_config_path = absolute_results_dir / "config.yaml"
    metadata_path = absolute_results_dir / "metadata.json"
    missing = [
        str(path)
        for path in (saved_config_path, metadata_path)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "resume requires existing parent-run files: " + ", ".join(missing)
        )

    saved_config = load_config(saved_config_path)
    if saved_config != config:
        raise ValueError(
            "resume config does not match the parent run's saved config: "
            f"{saved_config_path}"
        )

    with metadata_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict):
        raise ValueError(f"resume metadata must contain a JSON object: {metadata_path}")

    expected = {
        "seeds": config["seeds"],
        "results_dir": results_dir.as_posix(),
        "dataset": str(config_value(config, "dataset", "cifar10")).strip().lower(),
        "model": str(config_value(config, "model", "resnet18_cifar")).strip().lower(),
        "mode": config_value(config, "mode", "single"),
        "experiment_step": config_value(config, "experiment_step", "sbpg"),
    }
    differences = [
        f"{name}: metadata={metadata.get(name)!r}, expected={value!r}"
        for name, value in expected.items()
        if metadata.get(name) != value
    ]
    if differences:
        raise ValueError(
            "resume metadata does not match the requested parent run:\n  "
            + "\n  ".join(differences)
        )


def run_resume_preflight(
    *,
    commands: list[list[str]],
    repo_root: Path,
) -> tuple[int, list[dict[str, Any]]]:
    conditions: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="sbpg-resume-preflight-") as temporary:
        temporary_dir = Path(temporary)
        for index, command in enumerate(commands):
            output_path = temporary_dir / f"seed-{index}.json"
            preflight_command = [
                *command,
                "--preflight",
                "--preflight-output",
                str(output_path),
            ]
            print(display_command(preflight_command))
            completed = subprocess.run(preflight_command, cwd=repo_root, check=False)
            if completed.returncode != 0:
                return completed.returncode, []
            with output_path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
            if not isinstance(payload, dict) or payload.get("format_version") != 1:
                raise ValueError(f"invalid preflight result: {output_path}")
            seed_conditions = payload.get("conditions")
            if not isinstance(seed_conditions, list):
                raise ValueError(
                    f"preflight result conditions must be a list: {output_path}"
                )
            for condition in seed_conditions:
                if not isinstance(condition, dict):
                    raise ValueError(
                        f"preflight condition must be an object: {output_path}"
                    )
                action = condition.get("action")
                if action not in {"new", "skip", "resume"}:
                    raise ValueError(
                        f"preflight condition has invalid action: {output_path}"
                    )
                resume_epoch = condition.get("resume_epoch")
                if action == "resume" and not isinstance(resume_epoch, int):
                    raise ValueError(
                        "resumed preflight condition requires an integer "
                        f"resume_epoch: {output_path}"
                    )
                conditions.append(condition)
    return 0, conditions


def main() -> int:
    args = parse_args()
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite cannot be used together")
    repo_root = Path(__file__).resolve().parents[1]
    config_path = args.config
    if not config_path.is_absolute():
        config_path = repo_root / config_path

    config = load_config(config_path)
    validate_config(config)
    validate_debug_limits(config, allow_debug_limits=args.allow_debug_limits)

    results_dir = Path(config["results_dir"])
    seeds = config["seeds"]
    output_paths = [results_dir / f"seed{seed}.csv" for seed in seeds]
    existing_outputs = [path for path in output_paths if (repo_root / path).exists()]
    if existing_outputs and not args.overwrite and not args.resume:
        formatted = "\n".join(str(path) for path in existing_outputs)
        raise FileExistsError(
            "result CSV already exists. Paper experiments must use a new "
            "results/run directory:\n"
            f"{formatted}\n"
            "--overwrite remains available for debug runs only."
        )

    if args.overwrite:
        print(
            "warning: --overwrite is intended for debug runs only; "
            "paper experiments must use a new results directory",
            file=sys.stderr,
        )
        for path in sorted((repo_root / results_dir).glob("seed*.csv")):
            path.unlink()

    commands = [
        build_command(
            config,
            seed,
            results_csv,
            resume=args.resume,
        )
        for seed, results_csv in zip(seeds, output_paths)
    ]
    if args.resume:
        validate_resume_run_files(
            config=config,
            results_dir=results_dir,
            repo_root=repo_root,
        )
        if not args.dry_run:
            preflight_returncode, _ = run_resume_preflight(
                commands=commands,
                repo_root=repo_root,
            )
            if preflight_returncode != 0:
                return preflight_returncode
    else:
        write_run_metadata(
            config=config,
            config_path=config_path,
            results_dir=results_dir,
            commands=commands,
            repo_root=repo_root,
            args=args,
        )

    for cmd in commands:
        print(display_command(cmd))

        if args.dry_run:
            continue

        (repo_root / results_dir).mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(cmd, cwd=repo_root, check=False)
        if completed.returncode != 0:
            return completed.returncode

    if (
        config_value(config, "experiment_step", "sbpg")
        == "baseline-selection"
        and not args.dry_run
    ):
        selection_cmd = build_baseline_selection_command(config, results_dir)
        print(display_command(selection_cmd))
        completed = subprocess.run(selection_cmd, cwd=repo_root, check=False)
        if completed.returncode != 0:
            return completed.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

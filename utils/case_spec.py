from __future__ import annotations

from typing import Any


CASE_ALPHA_MAX_VALUES = (0.05, 0.062, 0.073)
CASE_LR_SCHEDULES = ("constant", "diminishing", "cosine", "poly_p2")
EXPERIMENT_STEPS = ("sbpg", "baseline-selection", "baseline-final")


def case_schedule_specs(case_name: str, epochs: int) -> list[tuple[str, dict[str, Any]]]:
    case = case_name.strip().lower()
    if case in {"case1", "case2"}:
        configs = {
            "constant": {"lr_method": "constant", "init_lr": 0.1, "epochs": epochs},
            "diminishing": {"lr_method": "diminishing", "init_lr": 0.1, "epochs": epochs},
            "cosine": {
                "lr_method": "cosine", "init_lr": 0.1,
                "lr_min": 0.0, "epochs": epochs,
            },
            "poly_p2": {
                "lr_method": "poly", "init_lr": 0.1, "lr_min": 0.0,
                "power": 2.0, "epochs": epochs,
            },
        }
        return [(f"{case}_{name}", configs[name]) for name in CASE_LR_SCHEDULES]

    if case == "case3":
        return [
            (
                f"case3_incr_lr_amax{alpha_max}",
                {
                    "lr_method": "staged_exp_growth", "init_lr": 0.01,
                    "lr_max": alpha_max, "epochs": epochs,
                    "growth_interval": 30,
                },
            )
            for alpha_max in CASE_ALPHA_MAX_VALUES
        ]

    if case == "case4":
        specs = []
        for method, label in (("warmup_const", "constant"), ("warmup_cosine", "cosine")):
            for alpha_max in CASE_ALPHA_MAX_VALUES:
                config = {
                    "lr_method": method, "init_lr": 0.01,
                    "lr_max": alpha_max, "epochs": epochs,
                    "warmup_epochs": 30, "warmup_interval": 3,
                }
                if method == "warmup_cosine":
                    config["lr_min"] = 0.0
                specs.append((f"case4_warmup_{label}_amax{alpha_max}", config))
        return specs

    raise ValueError(f"unsupported case: {case_name!r}")


def case_schedule_names(case_name: str, epochs: int) -> tuple[str, ...]:
    return tuple(name for name, _ in case_schedule_specs(case_name, epochs))


def case_batch_schedule(case_name: str) -> str:
    case = case_name.strip().lower()
    if case == "case1":
        return "constant"
    if case in {"case2", "case3", "case4"}:
        return "exponential"
    raise ValueError(f"unsupported case: {case_name!r}")


def optimizers_for_step(step: str) -> tuple[str, ...]:
    normalized = step.strip().lower()
    if normalized == "sbpg":
        return ("SBPG",)
    if normalized in {"baseline-selection", "baseline-final"}:
        return ("SGD", "Adam")
    raise ValueError(f"unsupported experiment step: {step!r}")

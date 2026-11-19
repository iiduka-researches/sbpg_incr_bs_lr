from __future__ import annotations

from pathlib import Path
from typing import Any

from utils.lr_config import canonical_schedule_name, load_lr_config
from utils.case_spec import case_schedule_specs, optimizers_for_step


def _sbpg_schedule_name(
    lr_schedule: str | None,
    lr_config: str | None,
) -> str:
    if lr_config is None:
        if lr_schedule is None:
            raise ValueError(
                "single mode SBPG requires lr_schedule or lr_config"
            )
        return lr_schedule

    config = load_lr_config(Path(lr_config))
    return canonical_schedule_name(config)


def resolve_expected_conditions(
    *,
    mode: str,
    optimizer: str | None,
    lr_schedule: str | None,
    lr_config: str | None,
    experiment_step: str = "sbpg",
    selected: dict[str, str] | None = None,
    epochs: int = 300,
) -> list[dict[str, Any]]:
    normalized_mode = mode.strip().lower()
    normalized_optimizer = (optimizer or "adam").strip().lower()

    if normalized_mode == "single":
        if normalized_optimizer == "sbpg":
            schedule = _sbpg_schedule_name(lr_schedule, lr_config)
            return [{"optimizer": "SBPG", "lr_schedule": schedule}]
        if normalized_optimizer == "sgd":
            return [{"optimizer": "SGD", "lr_schedule": "constant"}]
        if normalized_optimizer == "adam":
            return [{"optimizer": "Adam", "lr_schedule": "constant"}]
        raise ValueError(f"unsupported optimizer: {optimizer!r}")

    if normalized_mode in {"case1", "case2", "case3", "case4"}:
        schedules = [name for name, _ in case_schedule_specs(normalized_mode, epochs)]
        conditions = []
        for optimizer_name in optimizers_for_step(experiment_step):
            optimizer_schedules = schedules
            if selected is not None:
                chosen = selected.get(optimizer_name)
                optimizer_schedules = [chosen] if isinstance(chosen, str) else []
            conditions.extend(
                {"optimizer": optimizer_name, "lr_schedule": schedule}
                for schedule in optimizer_schedules
            )
        return conditions

    raise ValueError(f"unsupported experiment mode: {mode!r}")

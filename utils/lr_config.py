from __future__ import annotations

import json
from pathlib import Path


SUPPORTED_LR_METHODS = {
    "constant",
    "cosine",
    "diminishing",
    "poly",
    "linear",
    "exp_growth",
    "staged_exp_growth",
    "warmup_const",
    "warmup_cosine",
    "linear_warmup_constant",
    "linear_warmup_cosine",
}


def canonical_schedule_name(config: dict) -> str:
    method = config["lr_method"]
    if method in {
        "constant",
        "cosine",
        "diminishing",
        "warmup_const",
        "warmup_cosine",
        "linear_warmup_constant",
        "linear_warmup_cosine",
    }:
        return method
    if method == "poly" and float(config.get("power", 0.0)) == 2.0:
        return "poly_p2"
    if method == "staged_exp_growth":
        return f"staged_exp_growth_amax{float(config['lr_max']):g}"
    raise ValueError(f"unsupported SBPG learning-rate config: {config}")


def load_lr_config(path: str) -> dict:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"LR config not found: {path}")

    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    if not isinstance(config, dict):
        raise ValueError(f"LR config must be a JSON object: {path}")

    lr_method = config.get("lr_method")
    if lr_method not in SUPPORTED_LR_METHODS:
        raise ValueError(f"Unsupported lr_method in {path}: {lr_method}")

    return config

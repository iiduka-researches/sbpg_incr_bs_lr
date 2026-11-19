from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import torch
import torch.nn.functional as F


@dataclass
class StepMetrics:
    lr: float
    gnorm: float  # NaN if skipped


def flatten_params(model: torch.nn.Module) -> torch.Tensor:
    """Flatten the requires_grad=True parameters in model.parameters() order and concatenate them."""
    vecs: List[torch.Tensor] = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        vecs.append(p.detach().view(-1))
    if not vecs:
        return torch.empty(0, device=next(model.parameters()).device)
    return torch.cat(vecs)


@torch.no_grad()
def compute_gnorm_from_update(
    params_before: torch.Tensor,
    params_after: torch.Tensor,
    lr: float,
) -> float:
    """|| (x_k - x_{k+1}) / lr ||_2, only when lr>0."""
    if lr <= 0.0:
        return float("nan")
    diff = (params_before - params_after) / lr
    return float(torch.linalg.vector_norm(diff).item())


def compute_full_train_objective(
    model: torch.nn.Module,
    data_loader: Iterable,
    lambda_reg: float,
    device: torch.device,
) -> float:
    r"""Compute mean training CE + lambda_reg * ||W||^2 at fixed parameters.

    The loader must provide the complete training split. Cross-entropy is
    summed over samples and divided by the exact sample count, so the final
    partial batch receives its natural weight. Evaluation mode is used and the
    model's original module modes are restored before returning.
    """
    module_modes = [(module, module.training) for module in model.modules()]
    loss_sum = 0.0
    sample_count = 0

    try:
        model.eval()
        with torch.no_grad():
            for inputs, targets in data_loader:
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                outputs = model(inputs)
                loss_sum += float(
                    F.cross_entropy(outputs, targets, reduction="sum").item()
                )
                sample_count += int(targets.size(0))
    finally:
        for module, was_training in module_modes:
            module.training = was_training

    if sample_count == 0:
        return float("nan")

    with torch.no_grad():
        regularization = sum(
            float(parameter.detach().square().sum().item())
            for parameter in model.parameters()
            if parameter.requires_grad
        )
    return (loss_sum / sample_count) + lambda_reg * regularization

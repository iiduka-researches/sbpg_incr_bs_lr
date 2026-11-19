from __future__ import annotations

import torch.nn as nn

from models.resnet import ResNet18


def build_model(model_name: str, num_classes: int, dataset_family: str) -> nn.Module:
    name = model_name.strip().lower()
    family = dataset_family.strip().lower()

    if name == "resnet18_cifar":
        if family != "cifar":
            raise ValueError(f"resnet18_cifar requires dataset_family='cifar' (got {dataset_family})")
        return ResNet18(num_classes=num_classes)

    raise ValueError(f"Unknown model: {model_name}")

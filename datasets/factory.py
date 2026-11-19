from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset


@dataclass(frozen=True)
class DatasetBundle:
    name: str
    trainset: Dataset
    train_evalset: Dataset
    testset: Dataset
    num_classes: int
    input_size: int
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    family: str


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def build_dataset(name: str, root: str = "./data") -> DatasetBundle:
    dataset_name = name.strip().lower()

    if dataset_name == "cifar10":
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])

        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])

        trainset = torchvision.datasets.CIFAR10(
            root=root,
            train=True,
            download=True,
            transform=transform_train,
        )
        train_evalset = torchvision.datasets.CIFAR10(
            root=root,
            train=True,
            download=True,
            transform=transform_test,
        )
        testset = torchvision.datasets.CIFAR10(
            root=root,
            train=False,
            download=True,
            transform=transform_test,
        )

        return DatasetBundle(
            name="cifar10",
            trainset=trainset,
            train_evalset=train_evalset,
            testset=testset,
            num_classes=10,
            input_size=32,
            mean=CIFAR10_MEAN,
            std=CIFAR10_STD,
            family="cifar",
        )

    if dataset_name == "cifar100":
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ])

        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ])

        trainset = torchvision.datasets.CIFAR100(
            root=root,
            train=True,
            download=True,
            transform=transform_train,
        )
        train_evalset = torchvision.datasets.CIFAR100(
            root=root,
            train=True,
            download=True,
            transform=transform_test,
        )
        testset = torchvision.datasets.CIFAR100(
            root=root,
            train=False,
            download=True,
            transform=transform_test,
        )

        return DatasetBundle(
            name="cifar100",
            trainset=trainset,
            train_evalset=train_evalset,
            testset=testset,
            num_classes=100,
            input_size=32,
            mean=CIFAR100_MEAN,
            std=CIFAR100_STD,
            family="cifar",
        )

    raise ValueError(f"Unknown dataset: {name}")

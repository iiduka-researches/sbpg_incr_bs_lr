'''Train CIFAR10 with PyTorch.'''
import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn

import os
import argparse
import json
import math
import time
import yaml
from collections import defaultdict
from typing import Callable, Optional

from datasets.factory import build_dataset
from models.factory import build_model as build_model_from_factory

from utils.seeding import seed_everything, make_torch_generator, make_worker_init_fn
from utils.environment import runtime_environment
from utils.lr_config import canonical_schedule_name, load_lr_config
from utils.metrics import (
    compute_full_train_objective,
    compute_gnorm_from_update,
    flatten_params,
)
from utils.csv_logger import (
    CSV_COLUMNS,
    EpochRow,
    append_rows_atomic,
    condition_rows,
    validate_new_condition_csv,
    validate_resume_csv,
)
from utils.get_lr_scheduler import get_lr_scheduler
from utils.get_bs_scheduler import get_exponential_batch_size, get_polynomial_batch_size
from utils import BATCH_SIZE_FIXED, LAMBDA2, SBPG_R
from utils.checkpoint import (
    atomic_torch_save,
    atomic_json_save,
    build_checkpoint,
    EPOCH_TRANSACTION_FORMAT_VERSION,
    epoch_transaction_path,
    load_checkpoint,
    restore_training_state,
    validate_experiment_config,
)
from utils.experiment_status import (
    ExperimentStatus,
    checkpoint_path_for,
    read_completion_marker,
    track_experiment,
    validate_completion_marker,
)
from utils.case_spec import (
    EXPERIMENT_STEPS,
    case_batch_schedule,
    case_schedule_names,
    case_schedule_specs,
    optimizers_for_step,
)

parser = argparse.ArgumentParser(description='PyTorch CIFAR10 Training')

# NOTE: this --lr is for SGD/Adam only (independent of the SBPG alpha_max)
parser.add_argument('--lr', default=0.0001, type=float, help='learning rate (SGD/Adam only)')

parser.add_argument('--seed', default=0, type=int, help='random seed')
parser.add_argument('--epochs', default=300, type=int, help='number of training epochs')
parser.add_argument('--max_batches', default=None, type=int,
                    help='debug: maximum number of train batches per epoch (default: all)')
parser.add_argument('--max_test_batches', default=None, type=int,
                    help='debug: maximum number of test batches per evaluation (default: all)')
parser.add_argument('--cuda_device', default=0, type=int,
                    help='CUDA device index to use when CUDA is available')
parser.add_argument('--num_workers', default=2, type=int,
                    help='number of DataLoader workers')
parser.add_argument('--deterministic', default=True, action=argparse.BooleanOptionalAction,
                    help='use deterministic cuDNN settings (default: true)')
parser.add_argument('--gnorm_every', default=1, type=int,
                    help='compute gnorm every N train batches')
parser.add_argument('--profile_timings', action='store_true',
                    help='measure and print training/epoch timing breakdowns')
parser.add_argument('--profile_progress_every', default=100, type=int,
                    help='resolve pending timing events every N train batches when profiling')

# Backward compatibility: keep the optimizer argument (used in single mode)
parser.add_argument('--optimizer', default="adam", type=str.lower,
                    choices=["sgd", "adam", "sbpg"],
                    help='[sgd,adam,sbpg] (single mode)')

parser.add_argument('--delta', default=None, type=float,
                    help='SBPG kernel delta (default: 1e-2)')
parser.add_argument('--sbpg_solver', default="reference",
                    choices=["reference", "chunked", "vectorized"],
                    help='SBPG scalar root solver (default: reference)')
parser.add_argument('--sbpg_newton_chunk_size', default=4, type=int,
                    choices=[1, 2, 4, 8],
                    help='Newton iterations per synchronization for chunked SBPG')

parser.add_argument('--resume', '-r', action='store_true',
                    help='resume incomplete conditions and skip completed conditions')
parser.add_argument('--preflight', action='store_true',
                    help='validate and report resume actions without starting training')
parser.add_argument('--preflight-output', default=None, type=str,
                    help='JSON output path used with --preflight')

# Run mode
parser.add_argument('--mode', default="single",
                    choices=["single", "case1", "case2", "case3", "case4"],
                    help='single: one optimizer/lr_schedule condition / case1-4: paper experiment cases')
parser.add_argument('--experiment_step', default="sbpg", choices=EXPERIMENT_STEPS,
                    help='independent paper-experiment stage')
parser.add_argument('--selection_file', default=None, type=str,
                    help='best-baseline YAML produced after baseline selection')

parser.add_argument('--lr_schedule', default=None, type=str,
                    choices=["constant", "cosine", "diminishing", "poly_p2"],
                    help='used in single mode (effective for SBPG only; if omitted, the JSON config is used)')

parser.add_argument('--bs_schedule', default=None, type=str,
                    choices=["constant", "exponential", "polynomial"],
                    help='batch size schedule for variable-batch cases')
parser.add_argument('--bs_poly_power', default=None, type=float,
                    help='polynomial batch size power q. If omitted, q matches the final exponential batch size.')

parser.add_argument('--lr_config', default=None, type=str,
                    help='path to the JSON config file used in single mode, e.g. configs/lr/cosine.json')

parser.add_argument('--results_csv', default=None, type=str,
                    help='output CSV path (default: results_seed{seed}.csv)')
parser.add_argument('--dataset', default="cifar10", type=str,
                    choices=["cifar10", "cifar100"],
                    help='dataset name')
parser.add_argument('--data_root', default="./data", type=str,
                    help='dataset root directory')
parser.add_argument('--model', default="resnet18_cifar", type=str,
                    help='model name')

args, unknown = parser.parse_known_args()
if args.profile_progress_every <= 0:
    parser.error("--profile_progress_every must be positive")
if any(
    token == "--batchsize" or token.startswith("--batchsize=")
    for token in unknown
):
    parser.error("unrecognized arguments: --batchsize")

device = torch.device(f"cuda:{args.cuda_device}" if torch.cuda.is_available() else "cpu")
best_acc = 0
start_epoch = 0
end_epoch = int(args.epochs)
pin_memory = device.type == "cuda"

# ===== spec fixed constants =====
# SBPG only
ALPHA0 = 0.1
KERNEL_DELTA = 1e-2

# Umeda-Iiduka case settings
CASE_INIT_BS = 8
CASE_BS_GROWTH_FACTOR = 2
CASE_GROWTH_INTERVAL = 30
CASE_MAX_BS = 4096
# ===============================

# --------- globals that change per condition ----------
net = None
optimizer = None
scheduler = None
lr_step_type = "none"  # "epoch" | "step" | "none"
optimizer_name = None  # "SBPG"|"SGD"|"Adam"
measure_gnorm = False  # resolved once when the optimizer is configured
preflight_conditions = []
lr_schedule_name = None  # "constant"|"cosine"|"diminishing"|"poly_p2"
csv_path = None
seed_used = None
dataset_bundle = None
# -----------------------------------------------------

trainset = None
train_evalset = None
testset = None


def prepare_datasets():
    global dataset_bundle, trainset, train_evalset, testset

    print('==> Preparing data..')
    dataset_bundle = build_dataset(args.dataset, root=args.data_root)
    trainset = dataset_bundle.trainset
    train_evalset = dataset_bundle.train_evalset
    testset = dataset_bundle.testset


def make_trainloader(seed: int, batch_size: int, epoch_index: int = 0):
    loader_seed = seed + epoch_index
    g = make_torch_generator(loader_seed)
    worker_init_fn = make_worker_init_fn(loader_seed)
    trainloader = torch.utils.data.DataLoader(
        trainset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        generator=g,
        worker_init_fn=worker_init_fn,
        drop_last=False,
    )
    return trainloader


def make_testloader(seed: int):
    worker_init_fn = make_worker_init_fn(seed)
    testloader = torch.utils.data.DataLoader(
        testset,
        batch_size=100,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        worker_init_fn=worker_init_fn,
        drop_last=False,
    )
    return testloader


def make_train_eval_loader(seed: int):
    worker_init_fn = make_worker_init_fn(seed)
    generator = make_torch_generator(seed)
    return torch.utils.data.DataLoader(
        train_evalset,
        batch_size=BATCH_SIZE_FIXED,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        generator=generator,
        worker_init_fn=worker_init_fn,
        drop_last=False,
    )


def make_loaders(seed: int):
    trainloader = make_trainloader(seed, BATCH_SIZE_FIXED)
    testloader = make_testloader(seed)
    return trainloader, testloader


criterion = nn.CrossEntropyLoss()


def profiling_timestamp() -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def record_profile_time(timings: dict[str, float], name: str, started: float) -> None:
    timings[name] += profiling_timestamp() - started


class TrainTimingProfiler:
    """Collect train-section timings without synchronizing every iteration."""

    SECTION_ORDER = (
        "data_wait",
        "data_transfer",
        "flatten_before",
        "forward",
        "objective_finite_guard",
        "backward",
        "sbpg_step",
        "flatten_after",
        "gnorm_diff_norm",
        "other",
    )

    def __init__(self, train_device: torch.device):
        self.device = train_device
        self.cuda_enabled = train_device.type == "cuda"
        self.seconds = defaultdict(float)
        self.calls = defaultdict(int)
        self.pending_events = []
        self.instrumentation_cpu_seconds = 0.0
        self.train_iterations = 0
        self.train_started = time.perf_counter()
        self.newton_stats = {
            "newton_iterations": 0,
            "solve_calls": 0,
            "maximum_iterations": 0,
            "status_item_calls": 0,
            "max_iteration_hits": 0,
            "abnormal_statuses": 0,
            "maximum_by_parameter": {},
        }

    def begin_cuda(self):
        overhead_started = time.perf_counter()
        if self.cuda_enabled:
            marker = torch.cuda.Event(enable_timing=True)
            marker.record()
        else:
            marker = time.perf_counter()
        self.instrumentation_cpu_seconds += time.perf_counter() - overhead_started
        return marker

    def end_cuda(self, name: str, started) -> None:
        overhead_started = time.perf_counter()
        if self.cuda_enabled:
            finished = torch.cuda.Event(enable_timing=True)
            finished.record()
            self.pending_events.append((name, started, finished))
        else:
            self.seconds[name] += time.perf_counter() - started
            self.calls[name] += 1
        self.instrumentation_cpu_seconds += time.perf_counter() - overhead_started

    def record_cpu(self, name: str, elapsed: float) -> None:
        overhead_started = time.perf_counter()
        self.seconds[name] += elapsed
        self.calls[name] += 1
        self.instrumentation_cpu_seconds += time.perf_counter() - overhead_started

    def begin_wall(self) -> float:
        return time.perf_counter()

    def end_wall(self, name: str, started: float) -> None:
        self.record_cpu(name, time.perf_counter() - started)

    def flush_cuda_events(self) -> None:
        if not self.cuda_enabled or not self.pending_events:
            return
        overhead_started = time.perf_counter()
        torch.cuda.synchronize(self.device)
        for name, started, finished in self.pending_events:
            self.seconds[name] += started.elapsed_time(finished) / 1000.0
            self.calls[name] += 1
        self.pending_events.clear()
        self.instrumentation_cpu_seconds += time.perf_counter() - overhead_started

    def finish(self) -> float:
        self.flush_cuda_events()
        train_seconds = time.perf_counter() - self.train_started
        measured = sum(
            self.seconds[name]
            for name in self.SECTION_ORDER
            if name != "other"
        )
        self.seconds["other"] = max(0.0, train_seconds - measured)
        self.calls["other"] = self.train_iterations
        return train_seconds

    def print_summary(self, epoch: int, train_seconds: float) -> None:
        print(
            f"[timing][train][summary] epoch={epoch} "
            f"iterations={self.train_iterations} total={train_seconds:.3f}s",
            flush=True,
        )
        denominator = max(1, self.train_iterations)
        for name in self.SECTION_ORDER:
            seconds = self.seconds[name]
            milliseconds = 1000.0 * seconds / denominator
            percentage = 100.0 * seconds / max(train_seconds, 1e-12)
            print(
                f"  {name:<24} {seconds:10.3f} s "
                f"{milliseconds:10.3f} ms/iter "
                f"{percentage:7.2f}% calls={self.calls[name]}",
                flush=True,
            )
            if name == "sbpg_step":
                solve_seconds = self.seconds["solve_t"]
                print(
                    f"    {'solve_t':<22} {solve_seconds:10.3f} s "
                    f"{1000.0 * solve_seconds / denominator:10.3f} ms/iter "
                    f"{100.0 * solve_seconds / max(train_seconds, 1e-12):7.2f}% "
                    f"calls={self.calls['solve_t']}",
                    flush=True,
                )

        stats = self.newton_stats
        solve_calls = max(1, stats["solve_calls"])
        print("Newton statistics:", flush=True)
        print(f"  total iterations: {stats['newton_iterations']}", flush=True)
        print(
            "  mean per train iteration: "
            f"{stats['newton_iterations'] / denominator:.3f}",
            flush=True,
        )
        print(
            "  mean per parameter tensor: "
            f"{stats['newton_iterations'] / solve_calls:.3f}",
            flush=True,
        )
        print(f"  maximum: {stats['maximum_iterations']}", flush=True)
        print("  maximum by parameter tensor:", flush=True)
        for parameter_name, maximum in stats["maximum_by_parameter"].items():
            print(f"    {parameter_name}: {maximum}", flush=True)
        print(f"  status.item() calls: {stats['status_item_calls']}", flush=True)
        print(f"  max-iteration hits: {stats['max_iteration_hits']}", flush=True)
        print(f"  abnormal statuses: {stats['abnormal_statuses']}", flush=True)
        print(
            "Profiling overhead (CPU bookkeeping plus interval-end CUDA "
            f"synchronization): {self.instrumentation_cpu_seconds:.6f} s "
            f"({100.0 * self.instrumentation_cpu_seconds / max(train_seconds, 1e-12):.3f}%)",
            flush=True,
        )


def print_epoch_timing_summary(epoch: int, timings: dict[str, float]) -> None:
    details = ", ".join(
        f"{name}={value:.3f}s" for name, value in timings.items()
    )
    print(f"[timing][epoch] epoch={epoch} {details}", flush=True)


def log_epoch_started(epoch: int) -> float:
    started = time.perf_counter()
    print(
        f"\n{'=' * 50}\n"
        f"Epoch {epoch} started\n"
        f"{'=' * 50}",
        flush=True,
    )
    return started


def log_phase_started(epoch: int, phase: str) -> float:
    started = time.perf_counter()
    print(f"[Epoch {epoch}] {phase} started", flush=True)
    return started


def log_phase_finished(epoch: int, phase: str, started: float) -> float:
    elapsed = time.perf_counter() - started
    print(
        f"[Epoch {epoch}] {phase} finished (elapsed: {elapsed:.2f} s)",
        flush=True,
    )
    return elapsed


def log_epoch_finished(epoch: int, started: float) -> None:
    elapsed = time.perf_counter() - started
    print(
        f"{'=' * 50}\n"
        f"Epoch {epoch} finished (elapsed: {elapsed:.2f} s)\n"
        f"{'=' * 50}",
        flush=True,
    )


def configure_cudnn():
    if args.deterministic:
        cudnn.deterministic = True
        cudnn.benchmark = False
    else:
        cudnn.deterministic = False
        cudnn.benchmark = device.type == "cuda"


def build_model():
    global net
    print('==> Building model..')
    if dataset_bundle is None:
        raise RuntimeError("prepare_datasets() must be called before build_model()")
    net = build_model_from_factory(args.model, dataset_bundle.num_classes, dataset_bundle.family)
    net = net.to(device)


def l2_sum_params():
    s = 0.0
    for p in net.parameters():
        if not p.requires_grad:
            continue
        s = s + p.pow(2).sum()
    return s


def build_sbpg_scheduler_config(schedule_name: str):
    if schedule_name == "constant":
        config = load_lr_config("configs/lr/constant.json")
    elif schedule_name == "cosine":
        config = load_lr_config("configs/lr/cosine.json")
    elif schedule_name == "diminishing":
        config = load_lr_config("configs/lr/diminishing.json")
    elif schedule_name == "poly_p2":
        config = load_lr_config("configs/lr/poly_p2.json")
    else:
        raise ValueError(f"Unknown SBPG lr_schedule: {schedule_name}")
    config["init_lr"] = ALPHA0
    config["epochs"] = end_epoch
    return config


def normalize_schedule_name_from_config(config: dict) -> str:
    return canonical_schedule_name(config)


def configure_optimizer_and_scheduler(
    opt_name: str,
    schedule_name: str,
    trainloader,
    sbpg_lr_config: Optional[dict] = None,
    initial_lr: Optional[float] = None,
    total_steps_override: Optional[int] = None,
):
    global optimizer, scheduler, lr_step_type, optimizer_name, measure_gnorm
    global lr_schedule_name

    optimizer_name = opt_name
    lr_schedule_name = schedule_name

    named_params = list(net.named_parameters())
    params = [p for _, p in named_params]

    if opt_name == "SGD":
        optimizer = optim.SGD(
            params,
            lr=float(args.lr) if initial_lr is None else float(initial_lr),
            momentum=0.0,
            weight_decay=0.0,
        )

    elif opt_name == "Adam":
        optimizer = optim.Adam(
            params,
            lr=float(args.lr) if initial_lr is None else float(initial_lr),
            betas=(0.9, 0.999),
            weight_decay=0.0,
        )

    elif opt_name == "SBPG":
        from sbpg import SBPGL2
        optimizer = SBPGL2(
            params,
            lr=ALPHA0 if initial_lr is None else float(initial_lr),
            delta=KERNEL_DELTA if args.delta is None else float(args.delta),
            parameter_names={id(p): name for name, p in named_params},
            solver=args.sbpg_solver,
            newton_chunk_size=args.sbpg_newton_chunk_size,
        )

        if sbpg_lr_config is None:
            raise ValueError("SBPG requires sbpg_lr_config")

    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")

    if sbpg_lr_config is None:
        if opt_name == "SBPG":
            raise ValueError("SBPG requires a learning-rate config")
        scheduler = None
        lr_step_type = "none"
    else:
        total_steps = total_steps_override or (len(trainloader) * end_epoch)
        scheduler, lr_step_type = get_lr_scheduler(
            optimizer, sbpg_lr_config, total_steps=total_steps
        )

    assert len(optimizer.param_groups) == 1, "optimizer.param_groups must be 1 (spec)"
    measure_gnorm = opt_name == "SBPG"


def resolve_optimizer_initial_lr(
    opt_name: str,
    sbpg_lr_config: Optional[dict],
) -> float:
    if sbpg_lr_config is None:
        if opt_name == "SBPG":
            raise ValueError("SBPG LR config must define init_lr")
        return float(args.lr)
    if "init_lr" not in sbpg_lr_config:
        raise ValueError(f"{opt_name} LR config must define init_lr")
    return float(sbpg_lr_config["init_lr"])


def train(epoch, trainloader):
    """
    return:
      learning_rate_epoch, gnorm_epoch
    epoch is 1..end_epoch
    """
    net.train()
    n_batches = 0

    learning_rate_epoch = float(optimizer.param_groups[0]["lr"])
    gnorms = []
    timing_profiler = TrainTimingProfiler(device) if args.profile_timings else None

    train_iterator = iter(trainloader)
    batch_idx = 0
    while True:
        data_wait_started = time.perf_counter() if timing_profiler is not None else 0.0
        try:
            inputs, targets = next(train_iterator)
        except StopIteration:
            break
        if timing_profiler is not None:
            timing_profiler.record_cpu(
                "data_wait",
                time.perf_counter() - data_wait_started,
            )

        # Keep the original for-loop semantics: max_batches is checked only
        # after the next batch has been obtained from the DataLoader.
        if args.max_batches is not None and batch_idx >= args.max_batches:
            break

        started = timing_profiler.begin_cuda() if timing_profiler is not None else None
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if timing_profiler is not None:
            timing_profiler.end_cuda("data_transfer", started)

        lr_step = float(optimizer.param_groups[0]["lr"])

        should_measure_gnorm = (
            measure_gnorm and (batch_idx % int(args.gnorm_every)) == 0
        )
        started = (
            timing_profiler.begin_cuda()
            if timing_profiler is not None and should_measure_gnorm
            else None
        )
        x_before = flatten_params(net) if should_measure_gnorm else None
        if timing_profiler is not None and should_measure_gnorm:
            timing_profiler.end_cuda("flatten_before", started)

        optimizer.zero_grad()
        started = timing_profiler.begin_cuda() if timing_profiler is not None else None
        outputs = net(inputs)
        if timing_profiler is not None:
            timing_profiler.end_cuda("forward", started)

        started = timing_profiler.begin_cuda() if timing_profiler is not None else None
        data_loss = criterion(outputs, targets)
        objective_value = data_loss + LAMBDA2 * l2_sum_params()

        if optimizer_name in ["SGD", "Adam"]:
            loss = objective_value
        elif optimizer_name == "SBPG":
            loss = data_loss
        else:
            raise ValueError(optimizer_name)

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite loss detected at epoch={epoch}, batch={batch_idx}"
            )
        if optimizer_name == "SBPG" and not torch.isfinite(objective_value):
            raise RuntimeError(
                f"Non-finite objective value detected at epoch={epoch}, batch={batch_idx}"
            )
        if timing_profiler is not None:
            timing_profiler.end_cuda("objective_finite_guard", started)

        started = timing_profiler.begin_cuda() if timing_profiler is not None else None
        loss.backward()
        if timing_profiler is not None:
            timing_profiler.end_cuda("backward", started)

        started = timing_profiler.begin_cuda() if timing_profiler is not None else None
        if timing_profiler is not None and optimizer_name == "SBPG":
            optimizer._timing_profiler = timing_profiler
        try:
            optimizer.step()
        finally:
            if timing_profiler is not None and optimizer_name == "SBPG":
                optimizer._timing_profiler = None
        if timing_profiler is not None:
            timing_profiler.end_cuda("sbpg_step", started)
        if lr_step_type == "step":
            scheduler.step()

        if should_measure_gnorm:
            started = timing_profiler.begin_cuda() if timing_profiler is not None else None
            x_after = flatten_params(net)
            if timing_profiler is not None:
                timing_profiler.end_cuda("flatten_after", started)
            started = timing_profiler.begin_cuda() if timing_profiler is not None else None
            g = compute_gnorm_from_update(x_before, x_after, lr_step)
            if timing_profiler is not None:
                timing_profiler.end_cuda("gnorm_diff_norm", started)
            if not (g != g):
                gnorms.append(g)

        n_batches += 1
        batch_idx += 1
        if timing_profiler is not None:
            timing_profiler.train_iterations = n_batches
        if (
            timing_profiler is not None
            and n_batches % int(args.profile_progress_every) == 0
        ):
            # Bound the number of retained CUDA events. This adds one explicit
            # synchronization per profiling interval, never per iteration.
            timing_profiler.flush_cuda_events()

    if lr_step_type == "epoch":
        scheduler.step()

    # The scheduler plot is epoch-based, so record the learning rate used by
    # the first optimizer update of the epoch.  This preserves the explicit
    # initial-LR point used by the reference implementation's lr_bs data.

    gnorm_epoch = sum(gnorms) / max(1, len(gnorms)) if len(gnorms) > 0 else float("nan")
    if timing_profiler is not None:
        train_seconds = timing_profiler.finish()
        timing_profiler.print_summary(epoch, train_seconds)

    return float(learning_rate_epoch), float(gnorm_epoch)


def test(testloader):
    net.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            if args.max_test_batches is not None and batch_idx >= args.max_test_batches:
                break

            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            outputs = net(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    acc = 100. * correct / total
    return float(acc)


def fixed_batch_size_fn(batch_size: int) -> Callable[[int], int]:
    return lambda epoch_index: batch_size


def exponential_batch_size_fn(
    init_bs: int = CASE_INIT_BS,
    growth_interval: int = CASE_GROWTH_INTERVAL,
    bs_growth_factor: float = CASE_BS_GROWTH_FACTOR,
    max_batch_size: int = CASE_MAX_BS,
) -> Callable[[int], int]:
    return lambda epoch_index: get_exponential_batch_size(
        epoch_index=epoch_index,
        init_bs=init_bs,
        growth_interval=growth_interval,
        bs_growth_factor=bs_growth_factor,
        max_batch_size=max_batch_size,
    )


def final_stage_index(growth_interval: int = CASE_GROWTH_INTERVAL) -> int:
    if end_epoch <= 0:
        raise ValueError(f"epochs must be positive: {end_epoch}")
    if growth_interval <= 0:
        raise ValueError(f"growth_interval must be positive: {growth_interval}")
    return (end_epoch - 1) // growth_interval


def automatic_polynomial_power(
    growth_interval: int = CASE_GROWTH_INTERVAL,
    bs_growth_factor: float = CASE_BS_GROWTH_FACTOR,
) -> float:
    final_stage = final_stage_index(growth_interval)
    if bs_growth_factor <= 0:
        raise ValueError(f"bs_growth_factor must be positive: {bs_growth_factor}")
    if final_stage <= 0:
        return 0.0
    return final_stage * math.log(bs_growth_factor) / math.log(final_stage + 1)


def polynomial_batch_size_fn(
    init_bs: int = CASE_INIT_BS,
    growth_interval: int = CASE_GROWTH_INTERVAL,
    max_batch_size: int = CASE_MAX_BS,
    poly_power: Optional[float] = None,
) -> Callable[[int], int]:
    effective_power = automatic_polynomial_power(growth_interval) if poly_power is None else float(poly_power)
    print(
        "[batch_size_schedule] polynomial "
        f"q={effective_power}, final_stage={final_stage_index(growth_interval)}, "
        f"delta={CASE_BS_GROWTH_FACTOR}"
    )
    return lambda epoch_index: get_polynomial_batch_size(
        epoch_index=epoch_index,
        init_bs=init_bs,
        growth_interval=growth_interval,
        poly_power=effective_power,
        max_batch_size=max_batch_size,
    )


def batch_size_fn_from_schedule(default_schedule: str) -> Callable[[int], int]:
    batch_size_fn, _ = resolve_batch_size_schedule(default_schedule)
    return batch_size_fn


def resolve_batch_size_schedule(
    default_schedule: str,
    *,
    allow_cli_override: bool = True,
) -> tuple[Callable[[int], int], dict]:
    schedule = (
        args.bs_schedule
        if allow_cli_override and args.bs_schedule is not None
        else default_schedule
    )
    if schedule == "constant":
        batch_size_fn = fixed_batch_size_fn(BATCH_SIZE_FIXED)
        resolved_poly_power = None
        initial_batch_size = BATCH_SIZE_FIXED
    elif schedule == "exponential":
        batch_size_fn = exponential_batch_size_fn()
        resolved_poly_power = None
        initial_batch_size = CASE_INIT_BS
    elif schedule == "polynomial":
        resolved_poly_power = (
            automatic_polynomial_power()
            if args.bs_poly_power is None
            else float(args.bs_poly_power)
        )
        batch_size_fn = polynomial_batch_size_fn(
            poly_power=resolved_poly_power,
        )
        initial_batch_size = CASE_INIT_BS
    else:
        raise ValueError(f"Unknown batch size schedule: {schedule}")

    config = {
        "bs_schedule": schedule,
        "initial_batch_size": int(initial_batch_size),
        "bs_poly_power": resolved_poly_power,
        "growth_interval": (
            CASE_GROWTH_INTERVAL if schedule in {"exponential", "polynomial"} else None
        ),
        "growth_factor": (
            CASE_BS_GROWTH_FACTOR if schedule in {"exponential", "polynomial"} else None
        ),
        "maximum_batch_size": (
            CASE_MAX_BS if schedule in {"exponential", "polynomial"} else BATCH_SIZE_FIXED
        ),
        "batch_sizes_by_epoch": [
            int(batch_size_fn(epoch_index))
            for epoch_index in range(end_epoch)
        ],
    }
    return batch_size_fn, config


def case_batch_size_fn() -> Callable[[int], int]:
    return batch_size_fn_from_schedule(default_schedule="exponential")


def one_condition_batch_size_fn() -> Callable[[int], int]:
    return batch_size_fn_from_schedule(default_schedule="constant")


def calculate_total_steps_for_batches(batch_size_fn: Callable[[int], int]) -> int:
    total_steps = 0
    for epoch_index in range(end_epoch):
        batch_size = batch_size_fn(epoch_index)
        steps = math.ceil(len(trainset) / batch_size)
        if args.max_batches is not None:
            steps = min(steps, int(args.max_batches))
        total_steps += steps
    return total_steps


def make_experiment_config(
    *,
    condition: str,
    optimizer_name_value: str,
    learning_rate_schedule: str,
    seed: int,
    batch_size: int,
    initial_learning_rate: float,
    delta: float,
    batch_schedule_config: dict,
    learning_rate_schedule_config: dict,
) -> dict:
    config = {
        "dataset": dataset_bundle.name,
        "dataset_config": {
            "name": dataset_bundle.name,
            "family": dataset_bundle.family,
            "num_classes": dataset_bundle.num_classes,
            "input_size": dataset_bundle.input_size,
            "data_root": os.path.abspath(args.data_root),
        },
        "model": args.model.strip().lower(),
        "mode": args.mode,
        "condition": condition,
        "optimizer": optimizer_name_value,
        "learning_rate_schedule": learning_rate_schedule,
        "seed": seed,
        "batch_size": batch_size,
        "planned_epochs": end_epoch,
        "initial_learning_rate": initial_learning_rate,
        "lambda2": LAMBDA2,
        "r": SBPG_R,
        "delta": delta,
        "batch_size_schedule": batch_schedule_config,
        "learning_rate_schedule_config": learning_rate_schedule_config,
        "max_batches": args.max_batches,
        "max_test_batches": args.max_test_batches,
        "gnorm_every": args.gnorm_every,
        "sbpg_solver": (
            args.sbpg_solver if optimizer_name_value == "SBPG" else None
        ),
        "sbpg_newton_chunk_size": (
            args.sbpg_newton_chunk_size
            if optimizer_name_value == "SBPG" and args.sbpg_solver == "chunked"
            else None
        ),
        "deterministic": args.deterministic,
        "num_workers": args.num_workers,
        "environment": runtime_environment(
            args.cuda_device,
            deterministic=args.deterministic,
        ),
    }
    return json.loads(json.dumps(config, allow_nan=False))


def resolve_learning_rate_schedule_config(
    *,
    optimizer_name_value: str,
    schedule_name: str,
    initial_learning_rate: float,
    sbpg_lr_config: Optional[dict],
    batch_size_fn: Callable[[int], int],
) -> dict:
    total_steps = calculate_total_steps_for_batches(batch_size_fn)

    if sbpg_lr_config is not None:
        scheduler_config = dict(sbpg_lr_config)
        lr_method = scheduler_config["lr_method"]
        scheduler_config.setdefault("init_lr", initial_learning_rate)
        if lr_method in {
            "cosine",
            "poly",
            "warmup_cosine",
            "linear_warmup_cosine",
        }:
            scheduler_config.setdefault("lr_min", 0.0)
        scheduler_step_type = (
            "step"
            if lr_method in {"diminishing", "poly", "linear"}
            else "epoch"
        )
    else:
        if optimizer_name_value == "SBPG":
            raise ValueError("SBPG requires a learning-rate schedule config")
        lr_method = "constant"
        scheduler_config = None
        scheduler_step_type = "none"

    resolved = {
        "schedule_name": schedule_name,
        "lr_method": lr_method,
        "initial_learning_rate": float(initial_learning_rate),
        "lr_min": (
            scheduler_config.get("lr_min")
            if scheduler_config is not None
            else None
        ),
        "polynomial_power": (
            scheduler_config.get("power")
            if scheduler_config is not None and lr_method == "poly"
            else None
        ),
        "warmup_epochs": (
            scheduler_config.get("warmup_epochs")
            if scheduler_config is not None
            else None
        ),
        "alpha_max": (
            scheduler_config.get("lr_max", initial_learning_rate)
            if scheduler_config is not None
            else float(initial_learning_rate)
        ),
        "total_steps": int(total_steps),
        "scheduler_step_type": scheduler_step_type,
        "scheduler_config": scheduler_config,
    }
    return json.loads(json.dumps(resolved, allow_nan=False))


def prepare_experiment_status(status: ExperimentStatus):
    checkpoint_path = status.checkpoint_path
    if checkpoint_path is None:
        raise RuntimeError("checkpoint path must be configured")

    marker_exists = status.marker_path.is_file()
    checkpoint_exists = os.path.isfile(checkpoint_path)
    experiment_config = dict(status.experiment_config or {})
    recover_epoch_transaction(status, experiment_config)
    checkpoint_exists = os.path.isfile(checkpoint_path)

    if marker_exists:
        if not checkpoint_exists:
            raise ValueError(
                f"completion marker exists without checkpoint: {status.marker_path}"
            )
        checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
        validate_experiment_config(
            checkpoint.get("experiment_config", {}),
            experiment_config,
        )
        if checkpoint.get("csv_path") != status.output_csv:
            raise ValueError(
                "checkpoint CSV path mismatch: "
                f"{checkpoint.get('csv_path')!r} != {status.output_csv!r}"
            )
        completed_epoch = int(checkpoint["completed_epoch"])
        if completed_epoch != status.planned_epochs:
            raise ValueError(
                "completion marker points to an incomplete checkpoint: "
                f"{completed_epoch} / {status.planned_epochs}"
            )
        marker = read_completion_marker(status.marker_path)
        validate_completion_marker(
            marker,
            experiment_config=experiment_config,
            completed_epochs=completed_epoch,
            output_csv=status.output_csv,
            checkpoint_path=checkpoint_path,
        )
        validate_resume_csv(
            status.output_csv,
            optimizer=status.optimizer,
            lr_schedule=status.schedule,
            seed=status.seed,
            completed_epoch=completed_epoch,
        )
        if args.resume:
            print(
                "Skipping completed experiment: "
                f"optimizer={status.optimizer}, schedule={status.schedule}, "
                f"seed={status.seed}, marker={status.marker_path}",
                flush=True,
            )
            return "skip", None
        raise FileExistsError(
            "experiment is already complete; use a new output path or --resume "
            f"to skip it: {status.marker_path}"
        )

    if checkpoint_exists:
        if not args.resume:
            raise FileExistsError(
                "checkpoint already exists for this condition; "
                f"use --resume or a new output path: {checkpoint_path}"
            )
        checkpoint = load_checkpoint(checkpoint_path, map_location=device)
        validate_experiment_config(
            checkpoint.get("experiment_config", {}),
            experiment_config,
        )
        if checkpoint.get("csv_path") != status.output_csv:
            raise ValueError(
                "checkpoint CSV path mismatch: "
                f"{checkpoint.get('csv_path')!r} != {status.output_csv!r}"
            )
        completed_epoch = int(checkpoint["completed_epoch"])
        if completed_epoch < 0 or completed_epoch > status.planned_epochs:
            raise ValueError(
                "invalid completed epoch in checkpoint: "
                f"{completed_epoch} for planned {status.planned_epochs}"
            )
        validate_resume_csv(
            status.output_csv,
            optimizer=status.optimizer,
            lr_schedule=status.schedule,
            seed=status.seed,
            completed_epoch=completed_epoch,
        )
        status.completed_epochs = completed_epoch
        status.resumed = True
        return "resume", checkpoint

    validate_new_condition_csv(
        status.output_csv,
        optimizer=status.optimizer,
        lr_schedule=status.schedule,
        seed=status.seed,
    )
    return "new", None


def save_epoch_checkpoint(
    *,
    status: ExperimentStatus,
    completed_epoch: int,
    global_update_count: int,
) -> None:
    checkpoint = build_checkpoint(
        model=net,
        optimizer=optimizer,
        scheduler=scheduler,
        completed_epoch=completed_epoch,
        global_update_count=global_update_count,
        best_accuracy=best_acc,
        experiment_config=dict(status.experiment_config or {}),
        csv_path=csv_path,
    )
    atomic_torch_save(checkpoint, status.checkpoint_path)


def _normalized_csv_row(row: dict) -> dict[str, str]:
    return {
        column: "" if row.get(column) is None else str(row.get(column))
        for column in CSV_COLUMNS
    }


def recover_epoch_transaction(
    status: ExperimentStatus,
    experiment_config: dict,
) -> None:
    if status.checkpoint_path is None:
        raise RuntimeError("checkpoint path must be configured")

    transaction_path = epoch_transaction_path(status.checkpoint_path)
    if not transaction_path.is_file():
        return

    with transaction_path.open(encoding="utf-8") as handle:
        transaction = json.load(handle)
    if transaction.get("format_version") != EPOCH_TRANSACTION_FORMAT_VERSION:
        raise ValueError(
            "unsupported epoch transaction format version: "
            f"{transaction.get('format_version')!r}"
        )

    expected_identity = {
        "csv_path": status.output_csv,
        "checkpoint_path": status.checkpoint_path,
        "optimizer": status.optimizer,
        "lr_schedule": status.schedule,
        "seed": status.seed,
    }
    differences = [
        f"{key}: transaction={transaction.get(key)!r}, current={value!r}"
        for key, value in expected_identity.items()
        if transaction.get(key) != value
    ]
    if differences:
        raise ValueError(
            "epoch transaction identity mismatch:\n  "
            + "\n  ".join(differences)
        )
    validate_experiment_config(
        transaction.get("experiment_config", {}),
        experiment_config,
    )

    epoch = int(transaction["epoch"])
    previous_epoch = epoch - 1
    rows = condition_rows(
        status.output_csv,
        optimizer=status.optimizer,
        lr_schedule=status.schedule,
        seed=status.seed,
    )
    csv_epochs = [int(row["epoch"]) for row in rows]
    expected_before = list(range(1, previous_epoch + 1))
    expected_after = list(range(1, epoch + 1))

    checkpoint_epoch = None
    if os.path.isfile(status.checkpoint_path):
        checkpoint = load_checkpoint(
            status.checkpoint_path,
            map_location="cpu",
        )
        validate_experiment_config(
            checkpoint.get("experiment_config", {}),
            experiment_config,
        )
        if checkpoint.get("csv_path") != status.output_csv:
            raise ValueError(
                "epoch transaction checkpoint CSV path mismatch: "
                f"{checkpoint.get('csv_path')!r} != {status.output_csv!r}"
            )
        checkpoint_epoch = int(checkpoint["completed_epoch"])

    if checkpoint_epoch == epoch:
        if csv_epochs == expected_before:
            append_rows_atomic(status.output_csv, [transaction["csv_row"]])
            print(
                "Recovered committed epoch transaction by writing its "
                f"checkpoint-backed CSV row: epoch={epoch}, "
                f"checkpoint={status.checkpoint_path}",
                flush=True,
            )
        elif csv_epochs == expected_after:
            if _normalized_csv_row(rows[-1]) != _normalized_csv_row(
                transaction["csv_row"]
            ):
                raise ValueError(
                    "epoch transaction CSV row does not match the committed "
                    f"checkpoint row for epoch {epoch}"
                )
            print(
                "Recovered completed epoch transaction; checkpoint and CSV "
                f"already agree at epoch {epoch}",
                flush=True,
            )
        else:
            raise ValueError(
                "unrecoverable checkpoint/CSV state for pending epoch "
                f"transaction: checkpoint_epoch={checkpoint_epoch}, "
                f"csv_epochs={csv_epochs}, expected_before={expected_before}, "
                f"expected_after={expected_after}"
            )
        transaction_path.unlink()
        return

    if checkpoint_epoch in {None, previous_epoch} and csv_epochs == expected_before:
        print(
            "Discarded an uncommitted epoch transaction because the atomic "
            f"checkpoint was not advanced: epoch={epoch}",
            flush=True,
        )
        transaction_path.unlink()
        return

    raise ValueError(
        "unrecoverable pending epoch transaction: "
        f"transaction_epoch={epoch}, checkpoint_epoch={checkpoint_epoch}, "
        f"csv_epochs={csv_epochs}"
    )


def commit_epoch_results(
    *,
    status: ExperimentStatus,
    row: EpochRow,
    global_update_count: int,
    profile_timings: Optional[dict[str, float]] = None,
) -> None:
    if status.checkpoint_path is None:
        raise RuntimeError("checkpoint path must be configured")

    transaction_path = epoch_transaction_path(status.checkpoint_path)
    transaction = {
        "format_version": EPOCH_TRANSACTION_FORMAT_VERSION,
        "epoch": row.epoch,
        "optimizer": status.optimizer,
        "lr_schedule": status.schedule,
        "seed": status.seed,
        "csv_path": status.output_csv,
        "checkpoint_path": status.checkpoint_path,
        "experiment_config": dict(status.experiment_config or {}),
        "csv_row": row.as_dict(),
    }
    atomic_json_save(transaction, transaction_path)
    checkpoint_log_started = time.perf_counter()
    started = profiling_timestamp() if profile_timings is not None else 0.0
    save_epoch_checkpoint(
        status=status,
        completed_epoch=row.epoch,
        global_update_count=global_update_count,
    )
    if profile_timings is not None:
        record_profile_time(profile_timings, "checkpoint", started)
    log_phase_finished(row.epoch, "Checkpoint save", checkpoint_log_started)
    csv_log_started = time.perf_counter()
    started = profiling_timestamp() if profile_timings is not None else 0.0
    append_rows_atomic(status.output_csv, [row])
    if profile_timings is not None:
        record_profile_time(profile_timings, "csv_save", started)
    log_phase_finished(row.epoch, "CSV save", csv_log_started)
    transaction_path.unlink()


def run_case(case_name: str, seed: int):
    batch_default = case_batch_schedule(case_name)
    batch_size_fn, batch_schedule_config = resolve_batch_size_schedule(
        batch_default, allow_cli_override=False
    )
    schedules = case_schedule_specs(case_name, end_epoch)
    selected = None
    if args.experiment_step == "baseline-final":
        if args.selection_file is None:
            raise ValueError("baseline-final requires --selection_file")
        with open(args.selection_file, encoding="utf-8") as handle:
            selection = yaml.safe_load(handle)
        if not isinstance(selection, dict):
            raise ValueError("selection_file must contain a YAML mapping")
        if selection.get("dataset") != dataset_bundle.name or selection.get("case") != case_name:
            raise ValueError("selection_file dataset/case does not match this run")
        selected = selection.get("selected", {}) if isinstance(selection, dict) else {}
        expected_schedules = set(case_schedule_names(case_name, end_epoch))
        if set(selected) != {"SGD", "Adam"}:
            raise ValueError("selection_file must select exactly SGD and Adam")
        invalid = {
            name: schedule
            for name, schedule in selected.items()
            if not isinstance(schedule, str) or schedule not in expected_schedules
        }
        if invalid:
            raise ValueError(f"selection_file contains invalid conditions: {invalid}")

    for opt_name in optimizers_for_step(args.experiment_step):
        allowed_schedule = selected.get(opt_name) if selected is not None else None
        if selected is not None and not isinstance(allowed_schedule, str):
            raise ValueError(f"no unique selected condition for {opt_name}")
        for schedule_name, lr_config in schedules:
            if allowed_schedule is not None and schedule_name != allowed_schedule:
                continue
            print(
                f"\n==== RUN: optimizer={opt_name}, "
                f"lr_schedule={schedule_name}, seed={seed} ===="
            )
            run_one_condition(
                opt_name,
                schedule_name,
                seed,
                sbpg_lr_config=lr_config,
                batch_size_fn=batch_size_fn,
                batch_schedule_config=batch_schedule_config,
                initial_lr_override=float(lr_config["init_lr"]),
            )
    return



def _run_one_condition(
    opt_name: str,
    schedule_name: str,
    seed: int,
    sbpg_lr_config: Optional[dict] = None,
    batch_size_fn: Optional[Callable[[int], int]] = None,
    status: Optional[ExperimentStatus] = None,
    resume_checkpoint=None,
    initial_lr_override: Optional[float] = None,
):
    global best_acc, start_epoch

    seed_everything(seed, deterministic=args.deterministic)
    configure_cudnn()

    if batch_size_fn is None:
        batch_size_fn = fixed_batch_size_fn(BATCH_SIZE_FIXED)

    initial_batch_size = batch_size_fn(0)
    trainloader = make_trainloader(seed, initial_batch_size, epoch_index=0)
    testloader = make_testloader(seed)
    train_eval_loader = make_train_eval_loader(seed)

    best_acc = 0
    start_epoch = 0
    build_model()

    total_steps = calculate_total_steps_for_batches(batch_size_fn)
    configure_optimizer_and_scheduler(
        opt_name,
        schedule_name,
        trainloader,
        sbpg_lr_config=sbpg_lr_config,
        initial_lr=(
            resolve_optimizer_initial_lr(opt_name, sbpg_lr_config)
            if initial_lr_override is None
            else float(initial_lr_override)
        ),
        total_steps_override=total_steps,
    )
    print(optimizer)

    total_updates = 0
    first_epoch = 1
    if resume_checkpoint is not None:
        completed_epoch, total_updates, best_acc = restore_training_state(
            resume_checkpoint,
            model=net,
            optimizer=optimizer,
            scheduler=scheduler,
        )
        start_epoch = completed_epoch
        first_epoch = completed_epoch + 1
        if status is not None:
            status.completed_epochs = completed_epoch

    for epoch in range(first_epoch, end_epoch + 1):
        epoch_started = log_epoch_started(epoch)
        epoch_index = epoch - 1
        stage = epoch_index // CASE_GROWTH_INTERVAL
        batch_size = batch_size_fn(epoch_index)
        trainloader = make_trainloader(seed, batch_size, epoch_index=epoch_index)
        epoch_updates = len(trainloader)
        if args.max_batches is not None:
            epoch_updates = min(epoch_updates, int(args.max_batches))

        print(
            f"stage={stage}, batch_size={batch_size}, "
            f"total_updates={total_updates}, lr={float(optimizer.param_groups[0]['lr'])}"
        )

        phase_started = log_phase_started(epoch, "Train")
        learning_rate, gnorm_epoch = train(epoch, trainloader)
        log_phase_finished(epoch, "Train", phase_started)
        total_updates += epoch_updates
        epoch_timings = (
            {
                "test": 0.0,
                "train_loss": 0.0,
                "checkpoint": 0.0,
                "csv_save": 0.0,
            }
            if args.profile_timings
            else None
        )
        phase_started = log_phase_started(epoch, "Evaluation")
        started = profiling_timestamp() if epoch_timings is not None else 0.0
        acc = test(testloader)
        if epoch_timings is not None:
            record_profile_time(epoch_timings, "test", started)
        best_acc = max(best_acc, acc)
        started = profiling_timestamp() if epoch_timings is not None else 0.0
        train_loss = compute_full_train_objective(
            net,
            train_eval_loader,
            LAMBDA2,
            device,
        )
        if not math.isfinite(train_loss):
            raise RuntimeError(
                f"Non-finite full training objective at epoch={epoch}"
            )
        if epoch_timings is not None:
            record_profile_time(epoch_timings, "train_loss", started)
        log_phase_finished(epoch, "Evaluation", phase_started)
        row = EpochRow(
            epoch=epoch,
            optimizer=opt_name,
            lr_schedule=schedule_name,
            seed=seed,
            batch_size=batch_size,
            learning_rate=learning_rate,
            train_loss=train_loss,
            test_accuracy=acc,
            gnorm=gnorm_epoch,
        )
        if status is not None:
            commit_epoch_results(
                status=status,
                row=row,
                global_update_count=total_updates,
                profile_timings=epoch_timings,
            )
            status.mark_epoch_completed(epoch)
            if epoch_timings is not None:
                print_epoch_timing_summary(epoch, epoch_timings)
        log_epoch_finished(epoch, epoch_started)


def run_one_condition(
    opt_name: str,
    schedule_name: str,
    seed: int,
    sbpg_lr_config: Optional[dict] = None,
    batch_size_fn: Optional[Callable[[int], int]] = None,
    batch_schedule_config: Optional[dict] = None,
    initial_lr_override: Optional[float] = None,
):
    if batch_size_fn is None:
        batch_size_fn, default_batch_schedule_config = resolve_batch_size_schedule(
            "constant"
        )
        if batch_schedule_config is None:
            batch_schedule_config = default_batch_schedule_config
    if batch_schedule_config is None:
        raise ValueError("resolved batch schedule config is required")
    initial_batch_size = batch_size_fn(0)
    initial_lr = (
        resolve_optimizer_initial_lr(opt_name, sbpg_lr_config)
        if initial_lr_override is None
        else float(initial_lr_override)
    )
    delta = KERNEL_DELTA if args.delta is None else float(args.delta)
    learning_rate_schedule_config = resolve_learning_rate_schedule_config(
        optimizer_name_value=opt_name,
        schedule_name=schedule_name,
        initial_learning_rate=initial_lr,
        sbpg_lr_config=sbpg_lr_config,
        batch_size_fn=batch_size_fn,
    )
    status = ExperimentStatus(
        optimizer=opt_name,
        schedule=schedule_name,
        seed=seed,
        batch_size=initial_batch_size,
        planned_epochs=end_epoch,
        initial_lr=initial_lr,
        delta=delta,
        output_csv=csv_path,
        checkpoint_path=str(
            checkpoint_path_for(csv_path, opt_name, schedule_name, seed)
        ),
        experiment_config=make_experiment_config(
            condition=schedule_name,
            optimizer_name_value=opt_name,
            learning_rate_schedule=schedule_name,
            seed=seed,
            batch_size=initial_batch_size,
            initial_learning_rate=initial_lr,
            delta=delta,
            batch_schedule_config=batch_schedule_config,
            learning_rate_schedule_config=learning_rate_schedule_config,
        ),
    )
    action, resume_checkpoint = prepare_experiment_status(status)
    if args.preflight:
        preflight_conditions.append({
            "optimizer": status.optimizer,
            "schedule": status.schedule,
            "seed": status.seed,
            "action": action,
            "resume_epoch": (
                status.completed_epochs if action == "resume" else None
            ),
            "checkpoint": status.checkpoint_path,
        })
        return
    if action == "skip":
        return
    with track_experiment(status):
        _run_one_condition(
            opt_name,
            schedule_name,
            seed,
            sbpg_lr_config=sbpg_lr_config,
            batch_size_fn=batch_size_fn,
            status=status,
            resume_checkpoint=resume_checkpoint,
            initial_lr_override=initial_lr_override,
        )


def normalize_opt_name(s: str) -> str:
    t = s.strip().lower()
    if t in ["sgd"]:
        return "SGD"
    if t in ["adam"]:
        return "Adam"
    if t == "sbpg":
        return "SBPG"
    raise ValueError(f"Unknown optimizer: {s}")


def main():
    global csv_path, seed_used, preflight_conditions

    if args.max_batches is not None and args.max_batches < 0:
        raise ValueError(f"max_batches must be non-negative: {args.max_batches}")
    if args.max_test_batches is not None and args.max_test_batches <= 0:
        raise ValueError(f"max_test_batches must be positive: {args.max_test_batches}")
    if args.num_workers < 0:
        raise ValueError(f"num_workers must be non-negative: {args.num_workers}")
    if args.gnorm_every <= 0:
        raise ValueError(f"gnorm_every must be positive: {args.gnorm_every}")
    if args.preflight and not args.resume:
        raise ValueError("--preflight requires --resume")
    if args.preflight and not args.preflight_output:
        raise ValueError("--preflight requires --preflight-output")
    if args.preflight_output and not args.preflight:
        raise ValueError("--preflight-output requires --preflight")

    preflight_conditions = []

    seed_used = int(args.seed)
    if args.mode in ["case1", "case2", "case3", "case4"]:
        csv_path = args.results_csv or f"results_{args.mode}_seed{seed_used}.csv"
    else:
        csv_path = args.results_csv or f"results_seed{seed_used}.csv"

    seed_everything(seed_used, deterministic=args.deterministic)
    configure_cudnn()
    prepare_datasets()

    if args.mode in ["case1", "case2", "case3", "case4"]:
        run_case(args.mode, seed_used)
        if args.preflight:
            write_preflight_results()
            return
        print(f"\nSaved results to: {csv_path}")
        return

    if args.mode == "single":
        opt_name = normalize_opt_name(args.optimizer)

        if opt_name == "SBPG":
            if args.lr_config is not None:
                sbpg_lr_config = load_lr_config(args.lr_config)
                schedule = normalize_schedule_name_from_config(sbpg_lr_config)
            else:
                if args.lr_schedule is None:
                    raise ValueError("single mode SBPG requires --lr_config or --lr_schedule")
                schedule = args.lr_schedule
                sbpg_lr_config = build_sbpg_scheduler_config(schedule)
        else:
            schedule = "constant"
            sbpg_lr_config = None

        batch_size_fn, batch_schedule_config = resolve_batch_size_schedule(
            "constant"
        )
        run_one_condition(
            opt_name,
            schedule,
            seed_used,
            sbpg_lr_config=sbpg_lr_config,
            batch_size_fn=batch_size_fn,
            batch_schedule_config=batch_schedule_config,
        )
        if args.preflight:
            write_preflight_results()
            return
        print(f"\nSaved results to: {csv_path}")
        return


def write_preflight_results() -> None:
    output_path = os.path.abspath(args.preflight_output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    temporary_path = output_path + ".tmp"
    payload = {
        "format_version": 1,
        "seed": seed_used,
        "conditions": preflight_conditions,
    }
    with open(temporary_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary_path, output_path)


if __name__ == "__main__":
    main()

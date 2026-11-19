#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import LogFormatterMathtext, LogLocator, MultipleLocator

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_comparison import collect_rows
from utils.case_spec import case_schedule_names


# Styling follows the Iiduka lab figures (e.g. Umeda and Iiduka, TMLR 2025):
# matplotlib defaults, tab10 colors, translucent bands, no titles.
BATCH_SIZE_COLOR = "tab:pink"
FIGSIZE = (10, 5)
LINE_WIDTH = 2.0
# Bands are drawn below all mean lines.
BAND_ALPHA = 0.25
# --check: darker bands with edge lines, for comparison with W&B plots.
CHECK_BAND_ALPHA = 0.4
CHECK_EDGE_WIDTH = 0.6
AXIS_LABELS = {
    "learning_rate": "Learning Rate",
    "batch_size": "Batch Size",
    "gnorm": "Minimum Norm of Stochastic Bregman Gradient Mapping",
    "train_loss": "Objective Function Value",
    "test_accuracy": "Accuracy Score for Test",
}
SCHEDULE_LABELS = {
    "constant": "Constant",
    "diminishing": "Diminishing",
    "cosine": "Cosine",
    "poly_p2": "Polynomial ($p=2$)",
}
OPTIMIZER_ORDER = ("SBPG", "SGD", "Adam")
SEEDS = (0, 1, 2)
SBPG_FIGURES = ("scheduler", "gnorm", "train_loss", "test_accuracy")
COMPARISON_FIGURES = ("train_loss", "test_accuracy")
# Zoomed inset of the last epochs (280-300 for 300 epochs) in the test accuracy figures.
ZOOM_LAST_EPOCHS = 20
ZOOM_TICK_EPOCHS = 5
ZOOM_MARGIN = 0.05
# The inset shows the line with the highest mean over the zoomed epochs and the
# lines whose largest gap to it over those epochs is below this fraction of the
# main y range. Without at least two such lines no inset is drawn.
ZOOM_GAP_FRACTION = 0.05
# Inset sizes (axes coordinates), tried from the largest. For each size,
# positions are scanned from the lower right (right to left, then bottom to
# top) and the first one that no line or band enters is used.
INSET_SIZES = (0.38, 0.32, 0.26, 0.22)
INSET_STEP = 0.01
INSET_PADDING = 0.02


def configure_matplotlib() -> None:
    # Avoid Type 3 fonts: TeX text is embedded as Type 1, and any other text
    # as TrueType (Type 42).
    plt.rcParams["pdf.fonttype"] = 42
    # Draw all text (legends, axis labels, tick labels) with TeX in Computer Modern Roman.
    plt.rcParams["text.usetex"] = True
    plt.rcParams["font.family"] = "serif"


def line_style_kwargs(index: int) -> dict[str, object]:
    return {
        "marker": None,
        "linestyle": "-",
        "color": f"C{index % 10}",
        "linewidth": LINE_WIDTH,
    }


def schedule_label(case: str, schedule: str) -> str:
    name = schedule.removeprefix(f"{case}_")
    if case in {"case1", "case2"}:
        return SCHEDULE_LABELS[name]
    match = re.fullmatch(r"incr_lr_amax([0-9.]+)", name)
    if case == "case3" and match:
        return rf"$\alpha_{{\max}}={match.group(1)}$"
    match = re.fullmatch(r"warmup_(constant|cosine)_amax([0-9.]+)", name)
    if case == "case4" and match:
        return rf"Warm-up + {match.group(1).capitalize()} ($\alpha_{{\max}}={match.group(2)}$)"
    raise ValueError(f"no legend label for {case}/{schedule}")


def seed_matrix(frames: dict[int, pd.DataFrame], column: str) -> np.ndarray:
    """Return an array of shape (seeds, epochs) for one condition."""
    return np.vstack([
        frames[seed].sort_values("epoch")[column].to_numpy(dtype=float)
        for seed in SEEDS
    ])


def band_stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, min and max over seeds for each epoch."""
    return values.mean(axis=0), values.min(axis=0), values.max(axis=0)


def min_gnorm_stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Running minimum of the seed mean, seed min and seed max of gnorm.

    The mean over seeds is taken first and the running minimum second,
    matching the "minimum of the expectation" form of the theory.
    """
    if np.isnan(values).any():
        raise ValueError("gnorm contains NaN")
    mean, lower, upper = band_stats(values)
    return (
        np.minimum.accumulate(mean),
        np.minimum.accumulate(lower),
        np.minimum.accumulate(upper),
    )


def identical_over_seeds(values: np.ndarray, label: str) -> np.ndarray:
    if not (values == values[0]).all():
        raise ValueError(f"{label} differs between seeds")
    return values[0]


def load_sbpg_runs(run_dir: Path, case: str, epochs: int) -> dict[str, dict[int, pd.DataFrame]]:
    runs = {}
    for schedule in case_schedule_names(case, epochs):
        runs[schedule] = {
            seed: collect_rows(run_dir / f"seed{seed}.csv", "SBPG", schedule, seed, epochs)
            for seed in SEEDS
        }
    return runs


def load_comparison(path: Path, case: str, epochs: int) -> dict[str, dict[int, pd.DataFrame]]:
    df = pd.read_csv(path)
    allowed = set(case_schedule_names(case, epochs))
    runs = {}
    for optimizer in OPTIMIZER_ORDER:
        subset = df[df["optimizer"] == optimizer]
        schedules = set(subset["lr_schedule"])
        if len(schedules) != 1 or not schedules <= allowed:
            raise ValueError(f"{path}: unexpected schedules for {optimizer}: {sorted(schedules)}")
        runs[optimizer] = {}
        for seed in SEEDS:
            rows = subset[subset["seed"] == seed]
            if sorted(rows["epoch"].tolist()) != list(range(1, epochs + 1)):
                raise ValueError(f"{path}: epochs must be exactly 1..{epochs} for {optimizer}/seed{seed}")
            runs[optimizer][seed] = rows
    return runs


def finish_axes(ax) -> None:
    ax.set_xlabel("Epochs")
    ax.grid(True, alpha=1.0)


def plot_band(ax, x, line, lower, upper, label: str, index: int, check: bool = False) -> None:
    style = line_style_kwargs(index)
    alpha = CHECK_BAND_ALPHA if check else BAND_ALPHA
    ax.fill_between(x, lower, upper, color=style["color"], alpha=alpha, linewidth=0, zorder=1)
    if check:
        for edge in (lower, upper):
            ax.plot(x, edge, color=style["color"], linewidth=CHECK_EDGE_WIDTH, zorder=2)
    ax.plot(x, line, label=label, zorder=3, **style)


def save_figure(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def inset_position(
    ax,
    curves: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    obstacles: list[tuple[float, float, float, float]],
    size: float,
    labels: tuple[float, float, float, float],
) -> tuple[float, float, float, float] | None:
    """First inset position (x0, y0, size, size) that no line, band or obstacle enters.

    Each curve is (x, lower, upper); the band [lower, upper] at each epoch is
    checked in axes coordinates. The area checked is the inset plus the space
    taken by its tick labels (labels = left, bottom, right, top) and padding,
    and must lie inside the main axes. Obstacles are (left, bottom, right, top)
    in axes coordinates. Positions are scanned from the lower right.
    """
    (x_min, x_max), (y_min, y_max) = ax.get_xlim(), ax.get_ylim()
    extra_left, extra_bottom, extra_right, extra_top = (margin + INSET_PADDING for margin in labels)
    for x0 in np.arange(1 - size - extra_right, extra_left - 1e-9, -INSET_STEP):
        for y0 in np.arange(extra_bottom, 1 - size - extra_top + 1e-9, INSET_STEP):
            left, right = x0 - extra_left, x0 + size + extra_right
            bottom, top = y0 - extra_bottom, y0 + size + extra_top
            if any(left <= o_right and o_left <= right and bottom <= o_top and o_bottom <= top
                   for o_left, o_bottom, o_right, o_top in obstacles):
                continue
            free = True
            for x, lower, upper in curves:
                ax_x = (x - x_min) / (x_max - x_min)
                inside = (ax_x >= left) & (ax_x <= right)
                low = (lower[inside] - y_min) / (y_max - y_min)
                high = (upper[inside] - y_min) / (y_max - y_min)
                if ((high >= bottom) & (low <= top)).any():
                    free = False
                    break
            if free:
                return float(x0), float(y0), size, size
    return None


def axes_bounds(ax, bbox) -> tuple[float, float, float, float]:
    """(left, bottom, right, top) of a display-space bbox in axes coordinates."""
    (left, bottom), (right, top) = ax.transAxes.inverted().transform(bbox.get_points())
    return left, bottom, right, top


def zoom_window(x: np.ndarray) -> np.ndarray:
    return x >= x[-1] - ZOOM_LAST_EPOCHS


def zoom_series(ax, series_stats: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> list[int]:
    """Indices of the lines shown in the inset (see ZOOM_GAP_FRACTION)."""
    y_min, y_max = ax.get_ylim()
    lines = [line[zoom_window(x)] for x, line, _, _ in series_stats]
    top = lines[int(np.argmax([line.mean() for line in lines]))]
    return [
        index for index, line in enumerate(lines)
        if np.abs(line - top).max() < ZOOM_GAP_FRACTION * (y_max - y_min)
    ]


def draw_zoom_inset(
    ax,
    bounds,
    series_stats: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    indices: list[int],
    check: bool = False,
):
    """Inset at bounds (axes coordinates) showing the zoomed epochs of the selected lines and bands."""
    inset = ax.inset_axes(bounds)
    y_low, y_high = np.inf, -np.inf
    for index in indices:
        x, line, lower, upper = series_stats[index]
        window = zoom_window(x)
        plot_band(inset, x[window], line[window], lower[window], upper[window],
                  label="", index=index, check=check)
        y_low, y_high = min(y_low, lower[window].min()), max(y_high, upper[window].max())
    margin = (y_high - y_low) * ZOOM_MARGIN
    x = series_stats[0][0]
    inset.set_xlim(x[-1] - ZOOM_LAST_EPOCHS, x[-1])
    inset.xaxis.set_major_locator(MultipleLocator(ZOOM_TICK_EPOCHS))
    inset.set_ylim(y_low - margin, y_high + margin)
    inset.grid(True, alpha=1.0)
    return inset


def add_zoom_inset(
    ax,
    series_stats: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    legend,
    check: bool = False,
) -> None:
    """Place the zoomed inset where it covers no line, band or the legend.

    For each size, a trial inset is drawn to measure the space its tick
    labels take, and that space is kept clear as well. The zoomed region is
    marked on the main axes with a rectangle and lines to the inset.
    """
    indices = zoom_series(ax, series_stats)
    if len(indices) < 2:
        return
    fig = ax.figure
    # loc="best" is resolved at draw time and does not avoid inset axes, so the
    # legend is drawn once (after the final layout) and then pinned where it is.
    fig.tight_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_bounds = axes_bounds(ax, legend.get_window_extent(renderer))
    legend.set_loc(legend_bounds[:2])
    obstacles = [legend_bounds]
    curves = [(x, lower, upper) for x, _, lower, upper in series_stats]
    for size in INSET_SIZES:
        trial = draw_zoom_inset(ax, (0, 0, size, size), series_stats, indices, check=check)
        box = axes_bounds(ax, trial.get_window_extent(renderer))
        tight = axes_bounds(ax, trial.get_tightbbox(renderer))
        trial.remove()
        labels = (box[0] - tight[0], box[1] - tight[1], tight[2] - box[2], tight[3] - box[3])
        position = inset_position(ax, curves, obstacles, size, labels)
        if position is not None:
            inset = draw_zoom_inset(ax, position, series_stats, indices, check=check)
            ax.indicate_inset_zoom(inset)
            return
    raise ValueError("no free position for the zoomed inset")


def plot_metric(
    series: list[tuple[str, dict[int, pd.DataFrame]]],
    column: str,
    path: Path,
    check: bool = False,
    log_y: bool = False,
    zoom: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    series_stats = []
    for index, (label, frames) in enumerate(series):
        x = seed_matrix(frames, "epoch")[0]
        values = seed_matrix(frames, column)
        if np.isnan(values).any():
            raise ValueError(f"{column} contains NaN for {label}")
        stats = band_stats(values)
        plot_band(ax, x, *stats, label=label, index=index, check=check)
        series_stats.append((x, *stats))
    if log_y:
        ax.set_yscale("log")
    ax.set_ylabel(AXIS_LABELS[column])
    finish_axes(ax)
    legend = ax.legend(loc="best")
    if zoom:
        add_zoom_inset(ax, series_stats, legend, check=check)
    save_figure(fig, path)


def plot_min_gnorm(
    series: list[tuple[str, dict[int, pd.DataFrame]]], path: Path, check: bool = False
) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for index, (label, frames) in enumerate(series):
        x = seed_matrix(frames, "epoch")[0]
        try:
            stats = min_gnorm_stats(seed_matrix(frames, "gnorm"))
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from exc
        plot_band(ax, x, *stats, label=label, index=index, check=check)
    ax.set_yscale("log")
    ax.set_ylabel(AXIS_LABELS["gnorm"])
    finish_axes(ax)
    ax.legend(loc="best")
    save_figure(fig, path)


def plot_scheduler(
    series: list[tuple[str, dict[int, pd.DataFrame]]], path: Path, legend_loc: str = "best"
) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    batch_size = None
    x = None
    for index, (label, frames) in enumerate(series):
        x = seed_matrix(frames, "epoch")[0]
        lr = identical_over_seeds(seed_matrix(frames, "learning_rate"), f"learning_rate of {label}")
        bs = identical_over_seeds(seed_matrix(frames, "batch_size"), f"batch_size of {label}")
        if batch_size is None:
            batch_size = bs
        elif not np.array_equal(batch_size, bs):
            raise ValueError(f"batch_size of {label} differs from the other schedules")
        ax.plot(x, lr, label=label, **line_style_kwargs(index))
    ax.set_ylabel(AXIS_LABELS["learning_rate"])

    ax_bs = ax.twinx()
    ax_bs.plot(
        x, batch_size, label=AXIS_LABELS["batch_size"],
        linestyle="--", color=BATCH_SIZE_COLOR, linewidth=LINE_WIDTH,
    )
    ax_bs.set_yscale("log", base=2)
    ax_bs.set_ylim(batch_size.min() / 2, batch_size.max() * 2)
    ax_bs.yaxis.set_major_locator(LogLocator(base=2, numticks=20))
    ax_bs.yaxis.set_major_formatter(LogFormatterMathtext(base=2))
    ax_bs.yaxis.set_minor_locator(plt.NullLocator())
    ax_bs.grid(True, axis="y", linestyle="--", color="gray", linewidth=0.5)
    ax_bs.set_ylabel(AXIS_LABELS["batch_size"])

    finish_axes(ax)
    handles, labels = ax.get_legend_handles_labels()
    bs_handles, bs_labels = ax_bs.get_legend_handles_labels()
    # The legend sits on the twin axes (drawn last). loc="best" only avoids the
    # artists of its own axes, so invisible copies of the learning-rate lines
    # are added there for it to avoid as well.
    for line in ax.get_lines():
        ax_bs.plot(*line.get_data(), transform=ax.transData, visible=False, scalex=False, scaley=False)
    # Two columns keep the legend small enough to find free space (Case4 has 7 entries).
    ax_bs.legend(handles + bs_handles, labels + bs_labels, loc=legend_loc, ncol=2)
    save_figure(fig, path)


def output_paths(out_dir: Path) -> dict[str, Path]:
    paths = {f"sbpg/{name}": out_dir / "sbpg_schedules" / f"{name}.pdf" for name in SBPG_FIGURES}
    paths.update({f"comparison/{name}": out_dir / "comparison" / f"{name}.pdf" for name in COMPARISON_FIGURES})
    return paths


def build_figures(
    *,
    case: str,
    sbpg_run_dir: Path,
    comparison_csv: Path,
    out_dir: Path,
    overwrite: bool = False,
    epochs: int = 300,
    check: bool = False,
) -> list[Path]:
    paths = output_paths(out_dir)
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"outputs already exist (use --overwrite): {existing}")

    sbpg_runs = load_sbpg_runs(sbpg_run_dir, case, epochs)
    comparison_runs = load_comparison(comparison_csv, case, epochs)
    sbpg_series = [(schedule_label(case, name), frames) for name, frames in sbpg_runs.items()]
    comparison_series = [(name, comparison_runs[name]) for name in OPTIMIZER_ORDER]

    configure_matplotlib()
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    plot_scheduler(sbpg_series, paths["sbpg/scheduler"], legend_loc="upper right" if case == "case1" else "best")
    plot_min_gnorm(sbpg_series, paths["sbpg/gnorm"], check=check)
    for column, options in (("train_loss", {"log_y": True}), ("test_accuracy", {"zoom": True})):
        plot_metric(sbpg_series, column, paths[f"sbpg/{column}"], check=check, **options)
        plot_metric(comparison_series, column, paths[f"comparison/{column}"], check=check, **options)
    return list(paths.values())


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot paper figures (PDF) for one dataset and case")
    parser.add_argument("--dataset", choices=["cifar10", "cifar100"], required=True)
    parser.add_argument("--case", choices=["case1", "case2", "case3", "case4"], required=True)
    parser.add_argument("--sbpg_run_dir", type=Path, required=True)
    parser.add_argument("--comparison_csv", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument(
        "--check", action="store_true",
        help="check figures for comparison with W&B (darker bands with edge lines); not for the paper",
    )
    args = parser.parse_args()

    written = build_figures(
        case=args.case,
        sbpg_run_dir=args.sbpg_run_dir,
        comparison_csv=args.comparison_csv,
        out_dir=args.out_dir,
        overwrite=args.overwrite,
        epochs=args.epochs,
        check=args.check,
    )
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

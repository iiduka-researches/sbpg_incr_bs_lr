# On the Convergence Behavior of the Stochastic Bregman Proximal Gradient Method under Increasing Batch Sizes and Learning Rates

Source code for reproducing our paper's experiments.

# Abstract

We consider a stochastic optimization problem that includes a nondifferentiable term. Problems in machine learning can be expressed as stochastic optimization problems, and the stochastic Bregman proximal gradient method is known as a method for solving them. This method can be analyzed without assuming Lipschitz continuity of the gradient, which often fails in machine learning problems. Since its performance depends on the batch size and the learning rate, we show the convergence rates of this method under four settings: (i) a constant batch size and a decaying learning rate, (ii) a batch size increased every few epochs and a decaying learning rate, (iii) a batch size and a learning rate that are both increased, and (iv) an increasing batch size and a learning rate that is decayed after warm-up. In (i), a variance term remains in the upper bound, whereas in (ii), the variance term approaches zero, and the expected squared norm of the stochastic Bregman gradient mapping approaches zero. In (iii), when the batch size and the learning rate are increased exponentially, this expected squared norm approaches zero faster than when they are increased polynomially. In (iv), a term determined by the length of the warm-up remains in the upper bound. As numerical results supporting the analysis, we also show that the norm of the stochastic Bregman gradient mapping and the objective function value with the diminishing learning rate are larger than those with the other learning rates.

# Requirements

- Python 3.11
- PyTorch 2.5.1

Install the dependencies with:

```sh
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA environment if necessary.
The paper figures are rendered with `text.usetex`, so a LaTeX installation is
required to run `scripts/plot_paper_figures.py`.

CIFAR-10 and CIFAR-100 are downloaded automatically by torchvision into
`./data` (change the location with `data_root` in the YAML file).

# Usage

All commands are run from the repository root.

## Experiments

The experiments train ResNet-18 on CIFAR-10 and CIFAR-100 with SBPG, SGD and
Adam under four batch-size / learning-rate settings.

| Case | Batch size | Learning-rate candidates |
|---|---|---|
| 1 | constant (128) | constant, diminishing, cosine, polynomial (p = 2); initial learning rate 0.1 |
| 2 | 8, doubled every 30 epochs, capped at 4096 | same as Case 1 |
| 3 | same as Case 2 | initial learning rate 0.01, increased every 30 epochs up to α_max ∈ {0.05, 0.062, 0.073} |
| 4 | same as Case 2 | initial learning rate 0.01, exponential warm-up for 30 epochs (interval 3) to α_max ∈ {0.05, 0.062, 0.073}, then constant or cosine |

SGD and Adam use the same learning-rate candidates as SBPG
(`utils/case_spec.py`).

Each case consists of three steps:

1. **sbpg**: SBPG with all learning-rate candidates, seeds 0, 1 and 2.
2. **baseline-selection**: SGD and Adam with all learning-rate candidates,
   seed 0. After training, `scripts/select_best.py` is run automatically and
   writes the selected condition of each optimizer to `best.yaml` in the
   results directory.
3. **baseline-final**: SGD and Adam with the selected condition, seeds 1 and 2.

Run the three steps with `scripts/run_experiment.py` and the YAML files in
`configs/experiments/`:

```sh
# Case 1, CIFAR-100
python scripts/run_experiment.py --config configs/experiments/cifar100_case1.yaml
python scripts/run_experiment.py --config configs/experiments/cifar100_case1_baseline_selection.yaml
python scripts/run_experiment.py --config configs/experiments/cifar100_case1_baseline_final.yaml
```

Replace `cifar100` with `cifar10` and `case1` with `case2`, `case3` or `case4`
for the other settings. Each run writes `seed<N>.csv`, `config.yaml` and
`metadata.json` (Git commit and runtime environment) to the `results_dir` of
the YAML file. The runner stops if `seed<N>.csv` for any seed of the YAML file
already exists in `results_dir`; use a new `results_dir` for a new run. An
interrupted run can be continued with `--resume`:

```sh
python scripts/run_experiment.py --config configs/experiments/cifar100_case1.yaml --resume
```

Use `--dry-run` to print the `main.py` commands without running them
(`config.yaml` and `metadata.json` are still written to `results_dir`).

## Figures

After the three steps of a case are finished, select the best SBPG
condition, combine Best SBPG, SGD and Adam, and plot the figures:

```sh
# 1. Select the best SBPG learning-rate schedule
python scripts/select_best.py --kind sbpg \
  --csv results/production/cifar100/case1/sbpg/run_001/seed0.csv \
        results/production/cifar100/case1/sbpg/run_001/seed1.csv \
        results/production/cifar100/case1/sbpg/run_001/seed2.csv \
  --dataset cifar100 --case case1 \
  --output results/selection/cifar100_case1_sbpg.yaml

# 2. Combine Best SBPG, SGD and Adam over seeds 0, 1 and 2
python scripts/build_comparison.py --dataset cifar100 --case case1 \
  --sbpg_run_dir results/production/cifar100/case1/sbpg/run_001 \
  --baseline_selection_run_dir results/production/cifar100/case1/baseline-selection/run_001 \
  --baseline_final_run_dir results/production/cifar100/case1/baseline-final/run_001 \
  --sbpg_selection results/selection/cifar100_case1_sbpg.yaml \
  --output results/comparison/cifar100_case1.csv

# 3. Plot the figures (PDF)
python scripts/plot_paper_figures.py --dataset cifar100 --case case1 \
  --sbpg_run_dir results/production/cifar100/case1/sbpg/run_001 \
  --comparison_csv results/comparison/cifar100_case1.csv \
  --out_dir results/figures/cifar100_case1
```

For each case, `scripts/plot_paper_figures.py` writes the figures of all SBPG
learning-rate schedules (scheduler, gnorm, train loss and test accuracy) and
the comparison figures of Best SBPG, SGD and Adam (train loss and test
accuracy). The lines show the mean over seeds 0, 1 and 2, and the bands show
the range from the minimum to the maximum. In the gnorm figure, the mean,
minimum and maximum over the three seeds are computed at each epoch first, and
then the cumulative minimum of each of them is plotted.

# Configuration

The main keys of the YAML files in `configs/experiments/` are listed below.
"Value in the configs" is the value used in `configs/experiments/`, and
"Default" is the value used by `main.py` when the key is omitted.

| Key | Description | Value in the configs | Default |
|---|---|---|---|
| `dataset` | `cifar10` or `cifar100`. | `cifar10`, `cifar100` | `cifar10` |
| `model` | Model (ResNet-18). | `resnet18_cifar` | `resnet18_cifar` |
| `mode` | Experiment case. | `case1`–`case4` | `single` |
| `experiment_step` | `sbpg`, `baseline-selection` or `baseline-final`. | one of the three | `sbpg` |
| `epochs` | Number of training epochs. | 300 | 300 |
| `seeds` | Random seeds (required). | `[0, 1, 2]` for `sbpg`, `[0]` for `baseline-selection`, `[1, 2]` for `baseline-final` | — |
| `bs_schedule` | Batch-size schedule of `single` mode. In `case1`–`case4` this key is not used: the batch-size schedule is fixed by the case (constant for Case 1, exponential for Cases 2–4). | `exponential` (SBPG configs of Cases 2–4) | constant |
| `deterministic` | Use deterministic cuDNN settings. | `true` | `true` |
| `cuda_device` | CUDA device index. | 0 | 0 |
| `gnorm_every` | Measure gnorm every N training batches. | 1 | 1 |
| `delta` | SBPG kernel parameter δ. | 0.01 (SBPG configs) | 0.01 |
| `sbpg_solver` | Solver for the SBPG update (`reference`, `chunked` or `vectorized`). | `vectorized` (SBPG configs) | `reference` |
| `selection_file` | `best.yaml` written by the baseline-selection step (required for baseline-final). | `results/production/<dataset>/<case>/baseline-selection/run_001/best.yaml` | — |
| `results_dir` | Output directory of the run (required). | `results/production/<dataset>/<case>/<step>/run_001` | — |

Other keys accepted by the runner include `num_workers` (default 2) and
`data_root` (default `./data`).

# Definitions

- **train_loss** is the value of the objective function
  Φ(W) = (1/N) Σ_i CE_i(W) + λ‖W‖² with λ = 10⁻³, computed at the end of each
  epoch over the whole training set (N = 50,000) without data augmentation,
  with the model in evaluation mode (`compute_full_train_objective` in
  `utils/metrics.py`).
- **gnorm** is ‖(W_k − W_{k+1}) / α_k‖ averaged over the measured updates of
  one epoch (every update with `gnorm_every: 1`), where α_k is the learning
  rate (`compute_gnorm_from_update` in
  `utils/metrics.py`). For SBPG, this is the norm of the stochastic Bregman
  gradient mapping (Definition 13 of Ding, Li and Toh, JMLR 26(39), 2025).
  gnorm is measured for SBPG only.
- **Selection of conditions**: conditions are selected by the test accuracy at
  epoch 300 (`scripts/select_best.py`). Best SBPG is the learning-rate schedule
  with the highest mean test accuracy over seeds 0, 1 and 2. For SGD and Adam,
  the condition is selected with seed 0.
- **Seeds of SGD and Adam**: SGD and Adam are selected with seed 0
  (baseline-selection), and the selected condition is run with seeds 1 and 2
  (baseline-final). SBPG, SGD and Adam are compared by the mean over seeds 0,
  1 and 2.

# Acknowledgments

`models/resnet.py` is based on `models/resnet.py` of
[pytorch-cifar](https://github.com/kuangliu/pytorch-cifar), released under the
MIT License. Its copyright notice and license are included in [LICENSE](LICENSE).

# Tests

```sh
python -m unittest discover -s tests -v
```

# License

This project is licensed under the MIT License. See [LICENSE](LICENSE).

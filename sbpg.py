import warnings

import torch
from torch.optim import Optimizer

from utils import LAMBDA2, SBPG_R


def _phi_grad(w: torch.Tensor, delta: float, r: float) -> torch.Tensor:
    """
    ∇φ(w) = w + δ ||w||^{r-2} w
    (assuming φ(w) = 0.5||w||^2 + (δ/r)||w||^r)
    """
    if delta == 0.0:
        return w

    # compute ||w|| (2-norm) as a scalar
    w_norm = torch.linalg.vector_norm(w)
    # add a small floor to avoid divergence when r-2 is negative
    eps = torch.finfo(w.dtype).eps
    w_norm_safe = torch.clamp(w_norm, min=eps)

    coef = delta * (w_norm_safe ** (r - 2.0))
    return w + coef * w


def _solve_t(
    a: torch.Tensor,
    b: float,
    delta: float,
    r: float,
    max_iter: int = 50,
    parameter_name: str = "<unknown>",
    profile_stats=None,
) -> torch.Tensor:
    """
    Solve δ * a * t^{r-1} + b * t - 1 = 0 for t>0.
    a = ||p||^{r-2} >= 0, b = 2*α*λ2 + 1 > 0

    The function is monotonically increasing, so the solution is unique.
    Solve it with Newton's method plus safeguards.
    """
    if profile_stats is not None:
        profile_stats["solve_calls"] += 1

    # analytic solution if δ=0
    if delta == 0.0:
        return torch.tensor(1.0 / b, device=a.device, dtype=a.dtype)

    # initial value: the solution for δ=0
    t = torch.tensor(1.0 / b, device=a.device, dtype=a.dtype)

    dtype_eps = torch.finfo(t.dtype).eps
    tolerance = 10.0 * dtype_eps

    for iteration in range(1, max_iter + 1):
        if profile_stats is not None:
            profile_stats["newton_iterations"] += 1
            profile_stats["maximum_iterations"] = max(
                profile_stats["maximum_iterations"],
                iteration,
            )
            maximum_by_parameter = profile_stats["maximum_by_parameter"]
            maximum_by_parameter[parameter_name] = max(
                maximum_by_parameter.get(parameter_name, 0),
                iteration,
            )
        # f(t) = δ a t^{r-1} + b t - 1
        # fp(t)= δ a (r-1) t^{r-2} + b
        # clamp because t^{r-2} can be problematic
        t_safe = torch.clamp(t, min=dtype_eps)

        t_r_1 = t_safe ** (r - 1.0)
        t_r_2 = t_safe ** (r - 2.0)

        f = delta * a * t_r_1 + b * t_safe - 1.0
        fp = delta * a * (r - 1.0) * t_r_2 + b

        step = f / fp
        t_new = t_safe - step

        # constraint t>0: if t becomes negative, fall back to half (simple backtracking)
        t_new = torch.where(t_new <= 0, 0.5 * t_safe, t_new)

        t_new_r_1 = t_new ** (r - 1.0)
        nonlinear_term = delta * a * t_new_r_1
        linear_term = b * t_new
        residual = nonlinear_term + linear_term - 1.0
        residual_scale = (
            1.0
            + torch.abs(nonlinear_term)
            + torch.abs(linear_term)
        )

        # aggregate the finiteness check and the stopping condition on the GPU
        all_finite = (
            torch.isfinite(f)
            & torch.isfinite(fp)
            & torch.isfinite(t_new)
            & torch.isfinite(residual)
            & torch.isfinite(residual_scale)
        )
        step_converged = torch.abs(t_new - t_safe) <= (
            tolerance * (1.0 + torch.abs(t_safe))
        )
        residual_converged = torch.abs(residual) <= (
            tolerance * residual_scale
        )
        converged = step_converged | residual_converged

        # status: 0=non-finite, 1=continue, 2=converged
        # give priority to the finiteness check, with one CPU/GPU synchronization per Newton iteration
        status = all_finite.to(torch.int8) + (all_finite & converged).to(torch.int8)
        status_value = status.item()
        if profile_stats is not None:
            profile_stats["status_item_calls"] += 1
        if status_value == 0:
            if profile_stats is not None:
                profile_stats["abnormal_statuses"] += 1
            raise FloatingPointError(
                "SBPG root solver produced a non-finite value "
                f"for parameter '{parameter_name}' at iteration {iteration}: "
                f"f={f.item()}, fp={fp.item()}, t_new={t_new.item()}, "
                f"residual={residual.item()}, residual_scale={residual_scale.item()}"
            )

        if status_value == 2:
            t = t_new
            break

        t = t_new
    else:
        if profile_stats is not None:
            profile_stats["max_iteration_hits"] += 1
        residual = delta * a * (t ** (r - 1.0)) + b * t - 1.0
        warnings.warn(
            "SBPG root solver reached max_iter "
            f"for parameter '{parameter_name}': iterations={max_iter}, "
            f"residual={torch.abs(residual).item():.8e}, t={t.item():.8e}",
            RuntimeWarning,
            stacklevel=2,
        )

    return t


def _solve_t_chunked(
    a: torch.Tensor,
    b: float,
    delta: float,
    r: float,
    max_iter: int = 50,
    parameter_name: str = "<unknown>",
    profile_stats=None,
    chunk_size: int = 4,
) -> torch.Tensor:
    """Solve the same scalar equation as ``_solve_t`` with fewer host syncs.

    Candidate iterations are enqueued in fixed-size chunks.  The first
    convergence or non-finite result is latched on-device; iterations later in
    the same chunk cannot change the returned value, diagnostics, or effective
    iteration count.
    """
    if chunk_size not in {1, 2, 4, 8}:
        raise ValueError(f"chunk_size must be one of 1, 2, 4, 8: {chunk_size}")
    if profile_stats is not None:
        profile_stats["solve_calls"] += 1

    if delta == 0.0:
        return torch.tensor(1.0 / b, device=a.device, dtype=a.dtype)

    t = torch.tensor(1.0 / b, device=a.device, dtype=a.dtype)
    dtype_eps = torch.finfo(t.dtype).eps
    tolerance = 10.0 * dtype_eps

    active = torch.ones((), device=a.device, dtype=torch.bool)
    # 0=continue, positive=converged iteration, negative=non-finite iteration.
    terminal_code = torch.zeros((), device=a.device, dtype=torch.int32)
    diagnostic_f = torch.zeros_like(t)
    diagnostic_fp = torch.zeros_like(t)
    diagnostic_t_new = torch.zeros_like(t)
    diagnostic_residual = torch.zeros_like(t)
    diagnostic_residual_scale = torch.zeros_like(t)

    for chunk_start in range(1, max_iter + 1, chunk_size):
        chunk_end = min(max_iter, chunk_start + chunk_size - 1)
        for iteration in range(chunk_start, chunk_end + 1):
            # Keep the operation sequence identical to the reference solver.
            t_safe = torch.clamp(t, min=dtype_eps)
            t_r_1 = t_safe ** (r - 1.0)
            t_r_2 = t_safe ** (r - 2.0)
            f = delta * a * t_r_1 + b * t_safe - 1.0
            fp = delta * a * (r - 1.0) * t_r_2 + b
            step = f / fp
            t_new = t_safe - step
            t_new = torch.where(t_new <= 0, 0.5 * t_safe, t_new)

            t_new_r_1 = t_new ** (r - 1.0)
            nonlinear_term = delta * a * t_new_r_1
            linear_term = b * t_new
            residual = nonlinear_term + linear_term - 1.0
            residual_scale = (
                1.0
                + torch.abs(nonlinear_term)
                + torch.abs(linear_term)
            )
            all_finite = (
                torch.isfinite(f)
                & torch.isfinite(fp)
                & torch.isfinite(t_new)
                & torch.isfinite(residual)
                & torch.isfinite(residual_scale)
            )
            step_converged = torch.abs(t_new - t_safe) <= (
                tolerance * (1.0 + torch.abs(t_safe))
            )
            residual_converged = torch.abs(residual) <= (
                tolerance * residual_scale
            )
            converged = step_converged | residual_converged

            newly_abnormal = active & ~all_finite
            newly_converged = active & all_finite & converged
            iteration_tensor = torch.full_like(terminal_code, iteration)
            terminal_code = torch.where(
                newly_abnormal,
                -iteration_tensor,
                torch.where(newly_converged, iteration_tensor, terminal_code),
            )

            diagnostic_f = torch.where(newly_abnormal, f, diagnostic_f)
            diagnostic_fp = torch.where(newly_abnormal, fp, diagnostic_fp)
            diagnostic_t_new = torch.where(
                newly_abnormal, t_new, diagnostic_t_new
            )
            diagnostic_residual = torch.where(
                newly_abnormal, residual, diagnostic_residual
            )
            diagnostic_residual_scale = torch.where(
                newly_abnormal, residual_scale, diagnostic_residual_scale
            )

            # The reference solver assigns t_new on both the continue and
            # convergence paths.  Freeze it after the first terminal result.
            t = torch.where(active & all_finite, t_new, t)
            active = active & all_finite & ~converged

        terminal_code_value = terminal_code.item()
        if profile_stats is not None:
            profile_stats["status_item_calls"] += 1
        if terminal_code_value < 0:
            effective_iteration = -terminal_code_value
            if profile_stats is not None:
                _record_newton_iterations(
                    profile_stats,
                    parameter_name,
                    effective_iteration,
                )
                profile_stats["abnormal_statuses"] += 1
            raise FloatingPointError(
                "SBPG root solver produced a non-finite value "
                f"for parameter '{parameter_name}' at iteration "
                f"{effective_iteration}: f={diagnostic_f.item()}, "
                f"fp={diagnostic_fp.item()}, t_new={diagnostic_t_new.item()}, "
                f"residual={diagnostic_residual.item()}, "
                f"residual_scale={diagnostic_residual_scale.item()}"
            )
        if terminal_code_value > 0:
            if profile_stats is not None:
                _record_newton_iterations(
                    profile_stats,
                    parameter_name,
                    terminal_code_value,
                )
            return t

    if profile_stats is not None:
        _record_newton_iterations(profile_stats, parameter_name, max_iter)
        profile_stats["max_iteration_hits"] += 1
    residual = delta * a * (t ** (r - 1.0)) + b * t - 1.0
    warnings.warn(
        "SBPG root solver reached max_iter "
        f"for parameter '{parameter_name}': iterations={max_iter}, "
        f"residual={torch.abs(residual).item():.8e}, t={t.item():.8e}",
        RuntimeWarning,
        stacklevel=2,
    )
    return t


def _record_newton_iterations(
    profile_stats,
    parameter_name: str,
    iterations: int,
) -> None:
    profile_stats["newton_iterations"] += iterations
    profile_stats["maximum_iterations"] = max(
        profile_stats["maximum_iterations"],
        iterations,
    )
    maximum_by_parameter = profile_stats["maximum_by_parameter"]
    maximum_by_parameter[parameter_name] = max(
        maximum_by_parameter.get(parameter_name, 0),
        iterations,
    )


def _solve_t_vectorized(
    a: torch.Tensor,
    b: float,
    delta: float,
    r: float,
    max_iter: int = 50,
    parameter_names=None,
    profile_stats=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve independent scalar Newton equations as one length-N tensor."""
    if a.ndim != 1:
        raise ValueError(f"vectorized solver expects one-dimensional a: {a.shape}")
    names = list(parameter_names or [f"parameter[{i}]" for i in range(a.numel())])
    if len(names) != a.numel():
        raise ValueError("parameter_names length must match a")
    if profile_stats is not None:
        profile_stats["solve_calls"] += a.numel()

    t = torch.full_like(a, 1.0 / b)
    iteration_counts = torch.zeros_like(a, dtype=torch.int64)
    if delta == 0.0 or a.numel() == 0:
        return t, iteration_counts

    dtype_eps = torch.finfo(t.dtype).eps
    tolerance = 10.0 * dtype_eps
    active = torch.ones_like(a, dtype=torch.bool)
    abnormal = torch.zeros_like(active)
    diagnostic_f = torch.zeros_like(t)
    diagnostic_fp = torch.zeros_like(t)
    diagnostic_t_new = torch.zeros_like(t)
    diagnostic_residual = torch.zeros_like(t)
    diagnostic_residual_scale = torch.zeros_like(t)

    for _iteration in range(1, max_iter + 1):
        t_safe = torch.clamp(t, min=dtype_eps)
        t_r_1 = t_safe ** (r - 1.0)
        t_r_2 = t_safe ** (r - 2.0)
        f = delta * a * t_r_1 + b * t_safe - 1.0
        fp = delta * a * (r - 1.0) * t_r_2 + b
        step = f / fp
        t_new = t_safe - step
        t_new = torch.where(t_new <= 0, 0.5 * t_safe, t_new)

        t_new_r_1 = t_new ** (r - 1.0)
        nonlinear_term = delta * a * t_new_r_1
        linear_term = b * t_new
        residual = nonlinear_term + linear_term - 1.0
        residual_scale = (
            1.0
            + torch.abs(nonlinear_term)
            + torch.abs(linear_term)
        )
        all_finite = (
            torch.isfinite(f)
            & torch.isfinite(fp)
            & torch.isfinite(t_new)
            & torch.isfinite(residual)
            & torch.isfinite(residual_scale)
        )
        step_converged = torch.abs(t_new - t_safe) <= (
            tolerance * (1.0 + torch.abs(t_safe))
        )
        residual_converged = torch.abs(residual) <= (
            tolerance * residual_scale
        )
        converged = step_converged | residual_converged

        iteration_counts.add_(active.to(torch.int64))
        newly_abnormal = active & ~all_finite
        diagnostic_f = torch.where(newly_abnormal, f, diagnostic_f)
        diagnostic_fp = torch.where(newly_abnormal, fp, diagnostic_fp)
        diagnostic_t_new = torch.where(
            newly_abnormal, t_new, diagnostic_t_new
        )
        diagnostic_residual = torch.where(
            newly_abnormal, residual, diagnostic_residual
        )
        diagnostic_residual_scale = torch.where(
            newly_abnormal, residual_scale, diagnostic_residual_scale
        )
        abnormal |= newly_abnormal

        # Match the scalar solver: assign t_new on both the continue and first
        # convergence paths, then freeze the element permanently.
        t = torch.where(active & all_finite, t_new, t)
        active = active & all_finite & ~converged

        has_active = active.any().item()
        if profile_stats is not None:
            profile_stats["status_item_calls"] += 1
        if not has_active:
            break

    metadata = torch.stack(
        (iteration_counts, abnormal.to(torch.int64), active.to(torch.int64)),
        dim=1,
    ).cpu().tolist()
    first_abnormal_index = next(
        (index for index, (_, is_abnormal, _) in enumerate(metadata) if is_abnormal),
        None,
    )

    # Preserve parameter-order warning/error selection.  No parameter update
    # has occurred yet, so every abnormal exit leaves the model unchanged.
    for index, (iterations, is_abnormal, hit_max_iter) in enumerate(metadata):
        if profile_stats is not None:
            _record_newton_iterations(
                profile_stats,
                names[index],
                iterations,
            )
        if is_abnormal:
            if index != first_abnormal_index:
                continue
            if profile_stats is not None:
                profile_stats["abnormal_statuses"] += 1
            raise FloatingPointError(
                "SBPG root solver produced a non-finite value "
                f"for parameter '{names[index]}' at iteration {iterations}: "
                f"f={diagnostic_f[index].item()}, "
                f"fp={diagnostic_fp[index].item()}, "
                f"t_new={diagnostic_t_new[index].item()}, "
                f"residual={diagnostic_residual[index].item()}, "
                "residual_scale="
                f"{diagnostic_residual_scale[index].item()}"
            )
        if hit_max_iter:
            if profile_stats is not None:
                profile_stats["max_iteration_hits"] += 1
            final_residual = (
                delta * a[index] * (t[index] ** (r - 1.0))
                + b * t[index]
                - 1.0
            )
            warnings.warn(
                "SBPG root solver reached max_iter "
                f"for parameter '{names[index]}': iterations={max_iter}, "
                f"residual={torch.abs(final_residual).item():.8e}, "
                f"t={t[index].item():.8e}",
                RuntimeWarning,
                stacklevel=2,
            )

    return t, iteration_counts


def _has_parameter_storage_alias(parameters) -> bool:
    storage_keys = set()
    for parameter in parameters:
        if parameter.numel() == 0:
            continue
        storage = parameter.untyped_storage()
        key = (parameter.device, storage.data_ptr())
        if key in storage_keys:
            return True
        storage_keys.add(key)
    return False


class SBPGL2(Optimizer):
    """
    SBPG with L2 regularization (TeX algorithm)
      p = α g - ∇φ(w)
      solve δ ||p||^{r-2} t^{r-1} + (2 α λ2 + 1) t - 1 = 0
      w <- - t p
    """
    def __init__(
        self,
        params,
        lr: float,
        delta: float,
        parameter_names=None,
        solver: str = "reference",
        newton_chunk_size: int = 4,
    ):
        if lr <= 0:
            raise ValueError("lr must be positive")
        if delta < 0:
            raise ValueError("delta must be non-negative")
        if solver not in {"reference", "chunked", "vectorized"}:
            raise ValueError(f"unknown SBPG solver: {solver}")
        if newton_chunk_size not in {1, 2, 4, 8}:
            raise ValueError(
                "newton_chunk_size must be one of 1, 2, 4, 8: "
                f"{newton_chunk_size}"
            )

        defaults = dict(lr=lr, lambda2=LAMBDA2, delta=delta, r=SBPG_R)
        super().__init__(params, defaults)
        self._parameter_names = parameter_names or {}
        self._timing_profiler = None
        self._solver = solver
        self._newton_chunk_size = newton_chunk_size

    def _step_vectorized_group(
        self,
        group,
        *,
        lr: float,
        lambda2: float,
        delta: float,
        r: float,
        b: float,
    ) -> bool:
        parameters = [p for p in group["params"] if p.grad is not None]
        if not parameters:
            return True
        if _has_parameter_storage_alias(parameters):
            return False
        first = parameters[0]
        if any(p.device != first.device or p.dtype != first.dtype for p in parameters):
            return False
        for p in parameters:
            if p.grad.is_sparse:
                raise RuntimeError("SBPGL2 does not support sparse gradients")

        p_vectors = []
        a_values = []
        names = []
        for p in parameters:
            g = p.grad
            p_vec = lr * g - _phi_grad(p, delta=delta, r=r)
            p_norm = torch.linalg.vector_norm(p_vec)
            eps = torch.finfo(p.dtype).eps
            p_norm_safe = torch.clamp(p_norm, min=eps)
            a = p_norm_safe ** (r - 2.0)
            p_vectors.append(p_vec)
            a_values.append(a)
            names.append(self._parameter_names.get(id(p), "<unknown>"))

        solve_started = (
            self._timing_profiler.begin_wall()
            if self._timing_profiler is not None
            else None
        )
        try:
            t_values, _ = _solve_t_vectorized(
                torch.stack(a_values),
                b=b,
                delta=delta,
                r=r,
                parameter_names=names,
                profile_stats=(
                    self._timing_profiler.newton_stats
                    if self._timing_profiler is not None
                    else None
                ),
            )
        finally:
            if self._timing_profiler is not None:
                self._timing_profiler.end_wall("solve_t", solve_started)

        for p, p_vec, t in zip(parameters, p_vectors, t_values):
            torch.mul(-t, p_vec, out=p)
        return True

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            lambda2 = float(group["lambda2"])
            delta = float(group["delta"])
            r = float(group["r"])

            b = (2.0 * lr * lambda2 + 1.0)

            if self._solver == "vectorized" and self._step_vectorized_group(
                group,
                lr=lr,
                lambda2=lambda2,
                delta=delta,
                r=r,
                b=b,
            ):
                continue

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("SBPGL2 does not support sparse gradients")

                g = p.grad

                # p_vec = α g - ∇φ(w)
                p_vec = lr * g - _phi_grad(p, delta=delta, r=r)

                # a = ||p||^{r-2}
                p_norm = torch.linalg.vector_norm(p_vec)
                eps = torch.finfo(p.dtype).eps
                p_norm_safe = torch.clamp(p_norm, min=eps)
                a = p_norm_safe ** (r - 2.0)

                # solve for scalar t
                parameter_name = self._parameter_names.get(id(p), "<unknown>")
                solve_started = (
                    self._timing_profiler.begin_wall()
                    if self._timing_profiler is not None
                    else None
                )
                try:
                    solve_t = (
                        _solve_t_chunked
                        if self._solver == "chunked"
                        else _solve_t
                    )
                    solve_kwargs = {}
                    if self._solver == "chunked":
                        solve_kwargs["chunk_size"] = self._newton_chunk_size
                    t = solve_t(
                        a=a,
                        b=b,
                        delta=delta,
                        r=r,
                        parameter_name=parameter_name,
                        profile_stats=(
                            self._timing_profiler.newton_stats
                            if self._timing_profiler is not None
                            else None
                        ),
                        **solve_kwargs,
                    )
                finally:
                    if self._timing_profiler is not None:
                        # _solve_t calls status.item() in every Newton iteration,
                        # so wall time includes the required CUDA completion and
                        # avoids adding two CUDA events per parameter tensor.
                        self._timing_profiler.end_wall("solve_t", solve_started)

                # w <- - t p_vec
                torch.mul(-t, p_vec, out=p)

        return loss

import math


def get_exponential_batch_size(
    epoch_index: int,
    init_bs: int,
    growth_interval: int,
    bs_growth_factor: float,
    max_batch_size: int,
) -> int:
    if epoch_index < 0:
        raise ValueError(f"epoch_index must be non-negative: {epoch_index}")
    if init_bs <= 0:
        raise ValueError(f"init_bs must be positive: {init_bs}")
    if growth_interval <= 0:
        raise ValueError(f"growth_interval must be positive: {growth_interval}")
    if bs_growth_factor <= 0:
        raise ValueError(f"bs_growth_factor must be positive: {bs_growth_factor}")
    if max_batch_size <= 0:
        raise ValueError(f"max_batch_size must be positive: {max_batch_size}")

    stage = epoch_index // growth_interval
    batch_size = int(init_bs * (bs_growth_factor ** stage))
    return min(batch_size, max_batch_size)


def get_polynomial_batch_size(
    epoch_index: int,
    init_bs: int,
    growth_interval: int,
    poly_power: float,
    max_batch_size: int,
) -> int:
    if epoch_index < 0:
        raise ValueError(f"epoch_index must be non-negative: {epoch_index}")
    if init_bs <= 0:
        raise ValueError(f"init_bs must be positive: {init_bs}")
    if growth_interval <= 0:
        raise ValueError(f"growth_interval must be positive: {growth_interval}")
    if poly_power < 0:
        raise ValueError(f"poly_power must be non-negative: {poly_power}")
    if max_batch_size <= 0:
        raise ValueError(f"max_batch_size must be positive: {max_batch_size}")

    stage = epoch_index // growth_interval
    batch_size = int(math.ceil(init_bs * ((stage + 1) ** poly_power)))
    return min(batch_size, max_batch_size)

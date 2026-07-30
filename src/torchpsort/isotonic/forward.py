from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor

_TARGET_CHUNK_BYTES = 64 * 1024 * 1024


@lru_cache(maxsize=16)
def _get_counts(
    device: torch.device,
    dtype: torch.dtype,
    p: int,
) -> Tensor:
    return torch.arange(p, 0, -1, device=device, dtype=dtype)


@lru_cache(maxsize=16)
def _get_idxs(
    device: torch.device,
    dtype: torch.dtype,
    p: int,
) -> Tensor:
    return torch.arange(p, device=device, dtype=dtype)


@lru_cache(maxsize=16)
def _get_chunk_size(batch_size: int, p: int, element_size: int) -> int:
    chunk = _TARGET_CHUNK_BYTES // (max(1, batch_size * p * element_size))
    chunk = max(32, min(chunk, p))
    return (chunk // 32) * 32


def _isotonic_l2_forward_chunked(x: Tensor) -> Tensor:
    batch_size, p = x.shape
    device = x.device
    dtype = x.dtype
    chunk_size = _get_chunk_size(batch_size, p, x.element_size())

    idx = _get_idxs(device, dtype, p)
    pad_cumsum = F.pad(torch.cumsum(x, dim=1), (1, 0))
    sol = torch.full((batch_size, p), -float("inf"), device=device, dtype=dtype)

    interval_buf = torch.empty((batch_size, p, chunk_size), device=device, dtype=dtype)
    count_buf = torch.empty((p, chunk_size), device=device, dtype=dtype)
    invalid_buf = torch.empty((p, chunk_size), device=device, dtype=torch.bool)

    # Process right endpoints in chunks
    for k0 in range(0, p, chunk_size):
        k1 = min(k0 + chunk_size, p)
        cs = k1 - k0

        cur_interval = interval_buf[:, :, :cs]
        cur_count = count_buf[:, :cs]
        cur_invalid = invalid_buf[:, :cs]
        idx_k = idx[k0:k1]

        # Mark invalid intervals (j > k)
        cur_invalid.copy_(idx[:, None] > idx_k[None, :])
        # Compute interval sums using prefix sums
        cur_interval.copy_(
            pad_cumsum[:, None, k0 + 1 : k1 + 1].expand(batch_size, p, cs)
        )
        cur_interval.sub_(pad_cumsum[:, :p, None])

        # Compute interval lengths
        cur_count.copy_(idx_k[None, :])
        cur_count.sub_(idx[:, None])
        cur_count.add_(1)

        # Compute valid interval means
        cur_interval.div_(cur_count)
        cur_interval.masked_fill_(cur_invalid, float("inf"))

        # Compute prefix minimums along the left endpoint dimension
        prefix_min = torch.cummin(cur_interval, dim=1).values

        # Compute chunk maximums over right endpoints
        prefix_min.masked_fill_(cur_invalid, -float("inf"))

        # Update global solution with chunk maximums
        chunk_sol = torch.max(prefix_min, dim=2).values
        torch.maximum(sol, chunk_sol, out=sol)

    return sol


def _isotonic_kl_forward_chunked(x: Tensor, w: Tensor) -> Tensor:
    batch_size, p = x.shape
    device = x.device
    dtype = x.dtype
    chunk_size = _get_chunk_size(batch_size, p, x.element_size())

    idx = _get_idxs(device, dtype, p)
    sol = torch.full((batch_size, p), float("inf"), device=device, dtype=dtype)

    interval_buf = torch.empty((batch_size, chunk_size, p), device=device, dtype=dtype)
    lse_w_buf = torch.empty((batch_size, chunk_size, p), device=device, dtype=dtype)
    invalid_buf = torch.empty((1, chunk_size, p), device=device, dtype=torch.bool)

    # Process left endpoints in chunks
    for j0 in range(0, p, chunk_size):
        j1 = min(j0 + chunk_size, p)
        cs = j1 - j0

        cur_interval = interval_buf[:, :cs, :]
        cur_invalid = invalid_buf[:, :cs, :]

        # Mark invalid intervals (j > k)
        cur_invalid.copy_(idx[None, :] < idx[j0:j1, None])

        # Compute valid interval log-sum-exp values
        cur_interval.copy_(x[:, None, :].expand(batch_size, cs, p))
        cur_interval.masked_fill_(cur_invalid, -float("inf"))
        torch.logcumsumexp(cur_interval, dim=2, out=cur_interval)

        # Compute valid interval log-sum-exp weights
        cur_w = lse_w_buf[:, :cs, :]
        cur_w.copy_(w[:, None, :].expand(batch_size, cs, p))
        cur_w.masked_fill_(cur_invalid, -float("inf"))
        torch.logcumsumexp(cur_w, dim=2, out=cur_w)

        # Compute interval objective values
        cur_interval.sub_(cur_w)

        # Compute suffix maximums for each left endpoint
        U = torch.flip(
            torch.cummax(torch.flip(cur_interval, dims=[2]), dim=2).values, dims=[2]
        )
        U.masked_fill_(cur_invalid, float("inf"))

        # Update global solution with chunk minimums
        chunk_sol = torch.min(U, dim=1).values
        torch.minimum(sol, chunk_sol, out=sol)

    return sol


def _isotonic_l2_forward_streaming(x: Tensor) -> Tensor:
    _, p = x.shape
    device = x.device
    dtype = x.dtype
    sol = torch.full_like(x, -float("inf"))

    # Compute prefix sums for interval sum queries
    x_cumsum = F.pad(torch.cumsum(x, dim=1), (1, 0))

    # Interval lengths for a fixed right endpoint k
    counts = _get_counts(device, dtype, p)
    for k in range(p):
        # Compute interval means ending at k
        interval_values = x_cumsum[:, (k + 1) : (k + 2)] - x_cumsum[:, : (k + 1)]
        count_jk = counts[(p - k - 1) :]
        interval_values.div_(count_jk)

        # Prefix minimums: V_k[b, i] = min_{j <= i} interval_values[b, j]
        prefix_min = torch.cummin(interval_values, dim=1)[0]

        # Suffix maximums: sol[b, i] = max_{k >= i} prefix_min[b, i]
        torch.maximum(sol[:, : (k + 1)], prefix_min, out=sol[:, : (k + 1)])

    return sol


def _isotonic_kl_forward_streaming(x: Tensor, w: Tensor) -> Tensor:
    _, p = x.shape
    sol = torch.full_like(x, -float("inf"))

    # Running log-sum-exp values for intervals ending at current k
    lse_x = x.clone()
    lse_w = w.clone()
    for k in range(p):
        if k > 0:
            # Update log-sum-exp values for intervals ending at k
            torch.logaddexp(lse_x[:, :k], x[:, k : (k + 1)], out=lse_x[:, :k])
            torch.logaddexp(lse_w[:, :k], w[:, k : (k + 1)], out=lse_w[:, :k])

        # Compute interval objective values: (batch_size, (k + 1))
        interval_values = lse_x[:, : (k + 1)] - lse_w[:, : (k + 1)]

        # Prefix minimums: prefix_min[b, i] = min_{j <= i} interval_values[b, j]
        prefix_min = torch.cummin(interval_values, dim=1)[0]

        # Suffix maximums: sol[b, i] = max_{k >= i} prefix_min[b, i]
        torch.maximum(sol[:, : (k + 1)], prefix_min, out=sol[:, : (k + 1)])

    return sol


def isotonic_l2_forward(x: Tensor) -> Tensor:
    if x.device.type == "cpu":
        return _isotonic_l2_forward_streaming(x)

    return _isotonic_l2_forward_chunked(x)


def isotonic_kl_forward(x: Tensor, w: Tensor) -> Tensor:
    if x.device.type == "cpu":
        return _isotonic_kl_forward_streaming(x, w)

    return _isotonic_kl_forward_chunked(x, w)

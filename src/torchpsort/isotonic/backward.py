from functools import lru_cache

import torch
from torch import Tensor


@lru_cache(maxsize=16)
def _get_offset(device: torch.device, batch_size: int, p: int) -> torch.Tensor:
    return torch.arange(
        0, batch_size * p, p, device=device, dtype=torch.long
    ).unsqueeze(1)


def _get_global_block_ids(sol: Tensor) -> Tensor:
    batch_size, p = sol.shape
    device = sol.device

    # Small tolerance for identifying pooled blocks
    tol = torch.finfo(sol.dtype).eps * 10

    # Detect boundaries between pooled isotonic blocks
    global_block_ids = torch.empty((batch_size, p), dtype=torch.long, device=device)
    global_block_ids[:, 0] = 1
    global_block_ids[:, 1:] = (torch.abs(sol[:, 1:] - sol[:, :-1]) >= tol).to(
        torch.long
    )

    # Assign block ids within each batch
    global_block_ids.cumsum_(dim=1)
    global_block_ids.sub_(1)

    # Offset block ids so different batches never collide
    offset = _get_offset(device, batch_size, p)
    global_block_ids.add_(offset)

    return global_block_ids.view(-1)


def isotonic_l2_backward(sol: Tensor, grad_output: Tensor) -> Tensor:
    batch_size, p = sol.shape
    device = sol.device
    dtype = sol.dtype
    max_num_blocks = batch_size * p
    global_block_ids = _get_global_block_ids(sol)

    # Sum gradients and count elements for each pooled block
    flat_grad_output = grad_output.reshape(-1)
    block_grad_sums = torch.zeros(max_num_blocks, device=device, dtype=dtype)
    block_grad_sums.scatter_add_(0, global_block_ids, flat_grad_output)

    block_counts = torch.zeros(max_num_blocks, device=device, dtype=dtype)
    ones = torch.ones((1,), device=device, dtype=dtype).expand_as(flat_grad_output)
    block_counts.scatter_add_(0, global_block_ids, ones).clamp_min_(1.0)

    # Compute the block average in-place
    block_grad_sums.div_(block_counts)

    # Broadcast the block average back to every element
    return block_grad_sums[global_block_ids].view(batch_size, p)


def isotonic_kl_backward(s: Tensor, sol: Tensor, grad_output: Tensor) -> Tensor:
    batch_size, p = sol.shape
    device = sol.device
    dtype = sol.dtype
    max_num_blocks = batch_size * p
    global_block_ids = _get_global_block_ids(sol)

    # Compute a numerically stable softmax within each pooled block
    flat_grad_output = grad_output.reshape(-1)
    flat_s = s.reshape(-1)
    block_max = torch.full((max_num_blocks,), -float("inf"), device=device, dtype=dtype)
    block_max.scatter_reduce_(
        0, global_block_ids, flat_s, reduce="amax", include_self=False
    )
    grad_input = flat_s.sub(block_max[global_block_ids])
    grad_input.exp_()

    # Compute softmax denominators (sum of exponentials) for each block
    block_exp_sums = torch.zeros(max_num_blocks, device=device, dtype=dtype)
    block_exp_sums.scatter_add_(0, global_block_ids, grad_input).clamp_min_(1e-6)

    # Sum upstream gradients and scale them by the softmax denominator
    block_grad_sums = torch.zeros(max_num_blocks, device=device, dtype=dtype)
    block_grad_sums.scatter_add_(0, global_block_ids, flat_grad_output)
    block_grad_sums.div_(block_exp_sums)

    # Distribute the scaled block gradient using the softmax numerator
    grad_input.mul_(block_grad_sums[global_block_ids])

    return grad_input.view(batch_size, p)

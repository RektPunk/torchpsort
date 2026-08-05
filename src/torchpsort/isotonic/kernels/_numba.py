import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def l2_forward(x: np.ndarray, sol: np.ndarray) -> None:
    batch_size, p = x.shape
    for b in prange(batch_size):
        target = np.arange(p)
        sums = np.empty(p, dtype=x.dtype)
        counts = np.ones(p, dtype=x.dtype)
        for i in range(p):
            sol[b, i] = x[b, i]
            sums[i] = x[b, i]

        i = 0
        while i < p:
            k = target[i] + 1
            if k == p:
                break
            if sol[b, i] > sol[b, k]:
                i = k
                continue
            sum_y = sums[i]
            sum_c = counts[i]
            while True:
                prev_y = sol[b, k]
                sum_y += sums[k]
                sum_c += counts[k]
                k = target[k] + 1
                if k == p or prev_y > sol[b, k]:
                    sol[b, i] = sum_y / sum_c
                    sums[i] = sum_y
                    counts[i] = sum_c
                    target[i] = k - 1
                    target[k - 1] = i
                    if i > 0:
                        i = target[i - 1]
                    break

        i = 0
        while i < p:
            k = target[i] + 1
            sol[b, (i + 1) : k] = sol[b, i]
            i = k


@njit(cache=True)
def _log_add_exp(x: float, y: float) -> float:
    larger = max(x, y)
    smaller = min(x, y)
    return larger + np.log1p(np.exp(smaller - larger))


@njit(parallel=True, cache=True)
def kl_forward(x: np.ndarray, w: np.ndarray, sol: np.ndarray) -> None:
    batch_size, p = x.shape
    for b in prange(batch_size):
        target = np.arange(p)
        lse_x = np.empty(p, dtype=x.dtype)
        lse_w = np.empty(p, dtype=x.dtype)
        for i in range(p):
            sol[b, i] = x[b, i] - w[b, i]
            lse_x[i] = x[b, i]
            lse_w[i] = w[b, i]

        i = 0
        while i < p:
            k = target[i] + 1
            if k == p:
                break
            if sol[b, i] > sol[b, k]:
                i = k
                continue
            cur_lse_x = float(lse_x[i])
            cur_lse_w = float(lse_w[i])
            while True:
                prev_y = sol[b, k]
                cur_lse_x = _log_add_exp(cur_lse_x, float(lse_x[k]))
                cur_lse_w = _log_add_exp(cur_lse_w, float(lse_w[k]))
                k = target[k] + 1
                if k == p or prev_y > sol[b, k]:
                    sol[b, i] = cur_lse_x - cur_lse_w
                    lse_x[i] = cur_lse_x
                    lse_w[i] = cur_lse_w
                    target[i] = k - 1
                    target[k - 1] = i
                    if i > 0:
                        i = target[i - 1]
                    break

        i = 0
        while i < p:
            k = target[i] + 1
            sol[b, (i + 1) : k] = sol[b, i]
            i = k

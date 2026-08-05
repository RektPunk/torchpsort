#  Copyright 2007-2020 The scikit-learn developers.
#  Copyright 2020 Google LLC.
#  Copyright 2021 Teddy Koker.
#  Copyright 2026 RektPunk
#
#  All rights reserved.
#
#  Redistribution and use in source and binary forms, with or without
#  modification, are permitted provided that the following conditions are met:
#
#    a. Redistributions of source code must retain the above copyright notice,
#       this list of conditions and the following disclaimer.
#    b. Redistributions in binary form must reproduce the above copyright
#       notice, this list of conditions and the following disclaimer in the
#       documentation and/or other materials provided with the distribution.
#    c. Neither the name of the Scikit-learn Developers  nor the names of
#       its contributors may be used to endorse or promote products
#       derived from this software without specific prior written
#       permission.
#
#  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
#  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
#  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
#  ARE DISCLAIMED. IN NO EVENT SHALL THE REGENTS OR CONTRIBUTORS BE LIABLE FOR
#  ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
#  DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
#  SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
#  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
#  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
#  OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
#  DAMAGE.

import numpy as np
from numba import jit, prange


@jit(cache=True, nogil=True, boundscheck=False, fastmath=True, parallel=True)
def l2_forward(x: np.ndarray, sol: np.ndarray) -> None:
    batch_size, p = x.shape
    for b in prange(batch_size):
        target = np.empty(p, np.int64)
        sums = np.empty(p, dtype=x.dtype)
        counts = np.ones(p, np.int64)
        for i in range(p):
            sol[b, i] = x[b, i]
            sums[i] = x[b, i]
            target[i] = i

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


@jit(fastmath=True, inline="always")
def _log_add_exp(x, y):
    if x > y:
        return x + np.log1p(np.exp(y - x))
    else:
        return y + np.log1p(np.exp(x - y))


@jit(cache=True, nogil=True, boundscheck=False, fastmath=True, parallel=True)
def kl_forward(x: np.ndarray, w: np.ndarray, sol: np.ndarray) -> None:
    batch_size, p = x.shape
    for b in prange(batch_size):
        target = np.empty(p, np.int64)
        lse_x = np.empty(p, dtype=x.dtype)
        lse_w = np.empty(p, dtype=x.dtype)
        for i in range(p):
            sol[b, i] = x[b, i] - w[b, i]
            lse_x[i] = x[b, i]
            lse_w[i] = w[b, i]
            target[i] = i

        i = 0
        while i < p:
            k = target[i] + 1
            if k == p:
                break
            if sol[b, i] > sol[b, k]:
                i = k
                continue
            cur_lse_x = lse_x[i]
            cur_lse_w = lse_w[i]
            while True:
                prev_y = sol[b, k]
                cur_lse_x = _log_add_exp(cur_lse_x, lse_x[k])
                cur_lse_w = _log_add_exp(cur_lse_w, lse_w[k])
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

import math

import torch
from torch.testing import assert_close

from torchpsort.isotonic.forward import (
    _isotonic_kl_forward_chunked,
    _isotonic_kl_forward_streaming,
    _isotonic_l2_forward_chunked,
    _isotonic_l2_forward_streaming,
    isotonic_kl_forward,
    isotonic_l2_forward,
)


def test_l2_forward_already_sorted():
    y = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
    expected = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
    out = isotonic_l2_forward(y)
    assert_close(out, expected)


def test_l2_forward_strictly_increasing():
    y = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    expected = torch.tensor([[2.5, 2.5, 2.5, 2.5]])
    out = isotonic_l2_forward(y)
    assert_close(out, expected)


def test_l2_forward_mixed_blocks():
    y = torch.tensor([[3.0, 4.0, 1.0, 2.0]])
    expected = torch.tensor([[3.5, 3.5, 1.5, 1.5]])
    out = isotonic_l2_forward(y)
    assert_close(out, expected)


def test_l2_forward_negative_values():
    y = torch.tensor([[-1.0, -3.0, -2.0]])
    expected = torch.tensor([[-1.0, -2.5, -2.5]])
    out = isotonic_l2_forward(y)
    assert_close(out, expected)


def test_l2_forward_single_element():
    y = torch.tensor([[42.0]])
    expected = torch.tensor([[42.0]])
    out = isotonic_l2_forward(y)
    assert_close(out, expected)


def test_l2_forward_batch_independence():
    y = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [2.0, 2.0, 2.0]])
    expected = torch.tensor([[2.0, 2.0, 2.0], [3.0, 2.0, 1.0], [2.0, 2.0, 2.0]])
    out = isotonic_l2_forward(y)
    assert_close(out, expected)


def test_l2_forward_monotonic():
    random_samples = torch.randn(100, 20, dtype=torch.double)
    sol = isotonic_l2_forward(random_samples)
    assert torch.all(sol[:, 1:] <= sol[:, :-1])


def test_l2_forward_idempotent():
    random_samples = torch.randn(100, 20, dtype=torch.double)
    sol1 = isotonic_l2_forward(random_samples)
    sol2 = isotonic_l2_forward(sol1)
    assert_close(sol1, sol2)


def test_l2_forward_constant():
    y = torch.full((1, 5), 3.14)
    out = isotonic_l2_forward(y)
    assert_close(out, y)


def test_l2_forward_equal_each_other():
    random_samples = torch.randn(100, 20, dtype=torch.double)
    sol1 = _isotonic_l2_forward_chunked(random_samples)
    sol2 = _isotonic_l2_forward_streaming(random_samples)
    assert_close(sol1, sol2)


def test_l2_forward_large_sequence_chunking():
    random_samples = torch.randn(10, 1000, dtype=torch.double)
    sol1 = _isotonic_l2_forward_chunked(random_samples)
    sol2 = _isotonic_l2_forward_streaming(random_samples)
    assert_close(sol1, sol2)


def test_kl_forward_already_sorted():
    y = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
    w = torch.zeros_like(y)
    expected = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
    out = isotonic_kl_forward(y, w)
    assert_close(out, expected)


def test_kl_forward_strictly_increasing():
    y = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    w = torch.zeros_like(y)
    expected_val = torch.logsumexp(y, dim=1) - math.log(4)
    expected = expected_val.unsqueeze(1).expand_as(y)
    out = isotonic_kl_forward(y, w)
    assert_close(out, expected)


def test_kl_forward_mixed_blocks():
    y = torch.tensor([[3.0, 4.0, 1.0, 2.0]])
    w = torch.zeros_like(y)
    b1 = torch.logsumexp(torch.tensor([3.0, 4.0]), dim=0) - math.log(2)
    b2 = torch.logsumexp(torch.tensor([1.0, 2.0]), dim=0) - math.log(2)
    expected = torch.tensor([[b1, b1, b2, b2]])
    out = isotonic_kl_forward(y, w)
    assert_close(out, expected)


def test_kl_forward_negative_values():
    y = torch.tensor([[-1.0, -3.0, -2.0]])
    w = torch.zeros_like(y)
    b1 = -1.0
    b2 = torch.logsumexp(torch.tensor([-3.0, -2.0]), dim=0) - math.log(2)
    expected = torch.tensor([[b1, b2, b2]])
    out = isotonic_kl_forward(y, w)
    assert_close(out, expected)


def test_kl_forward_single_element():
    y = torch.tensor([[42.0]])
    w = torch.zeros_like(y)
    expected = torch.tensor([[42.0]])
    out = isotonic_kl_forward(y, w)
    assert_close(out, expected)


def test_kl_forward_batch_independence():
    y = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [2.0, 2.0, 2.0]])
    w = torch.zeros_like(y)
    row0_val = torch.logsumexp(torch.tensor([1.0, 2.0, 3.0]), dim=0) - math.log(3)
    expected = torch.tensor(
        [[row0_val, row0_val, row0_val], [3.0, 2.0, 1.0], [2.0, 2.0, 2.0]],
    )
    out = isotonic_kl_forward(y, w)
    assert_close(out, expected)


def test_kl_forward_monotonic():
    random_samples = torch.randn(100, 20, dtype=torch.double)
    w = torch.zeros_like(random_samples)
    sol = isotonic_kl_forward(random_samples, w)
    assert torch.all(sol[:, 1:] <= sol[:, :-1] + 1e-6)


def test_kl_forward_idempotent():
    random_samples = torch.randn(100, 20, dtype=torch.double)
    w = torch.zeros_like(random_samples)
    sol1 = isotonic_kl_forward(random_samples, w)
    sol2 = isotonic_kl_forward(sol1, torch.zeros_like(sol1))
    assert_close(sol1, sol2)


def test_kl_forward_constant():
    y = torch.full((1, 5), 3.14)
    w = torch.zeros_like(y)
    out = isotonic_kl_forward(y, w)
    assert_close(out, y)


def test_kl_forward_equal_each_other():
    random_samples = torch.randn(100, 20, dtype=torch.double)
    w = torch.zeros_like(random_samples)
    sol1 = _isotonic_kl_forward_chunked(random_samples, w)
    sol2 = _isotonic_kl_forward_streaming(random_samples, w)
    assert_close(sol1, sol2)


def test_kl_forward_with_non_trivial_w():
    y = torch.randn(50, 100, dtype=torch.double)
    w = torch.randn(50, 100, dtype=torch.double)
    sol1 = _isotonic_kl_forward_chunked(y, w)
    sol2 = _isotonic_kl_forward_streaming(y, w)
    assert_close(sol1, sol2)

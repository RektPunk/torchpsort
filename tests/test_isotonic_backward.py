import torch
import torch.nn.functional as F
from torch.testing import assert_close

from torchpsort.isotonic import isotonic_kl_backward, isotonic_l2_backward


def test_l2_backward_no_blocks():
    sol = torch.tensor([[3.0, 2.0, 1.0]])
    grad_output = torch.tensor([[0.5, 1.5, -1.0]])
    expected_grad_input = torch.tensor([[0.5, 1.5, -1.0]])
    grad_input = isotonic_l2_backward(sol, grad_output)
    assert_close(grad_input, expected_grad_input)


def test_l2_backward_single_block():
    sol = torch.tensor([[2.5, 2.5, 2.5, 2.5]])
    grad_output = torch.tensor([[1.0, 3.0, -2.0, 6.0]])
    expected_grad_input = torch.tensor([[2.0, 2.0, 2.0, 2.0]])
    grad_input = isotonic_l2_backward(sol, grad_output)
    assert_close(grad_input, expected_grad_input)


def test_l2_backward_mixed_blocks():
    sol = torch.tensor([[3.5, 3.5, 1.5, 1.5, 0.5]])
    grad_output = torch.tensor([[2.0, 4.0, 5.0, -1.0, 3.0]])
    expected_grad_input = torch.tensor([[3.0, 3.0, 2.0, 2.0, 3.0]])
    grad_input = isotonic_l2_backward(sol, grad_output)
    assert_close(grad_input, expected_grad_input)


def test_l2_backward_preserves_block_average():
    grad_output = torch.randn(1, 10)
    sol = torch.ones(1, 10)
    grad_input = isotonic_l2_backward(sol, grad_output)
    expected = grad_output.mean().expand_as(grad_input)
    assert_close(grad_input, expected)


def test_kl_backward_no_blocks():
    s = torch.tensor([[3.0, 2.0, 1.0]])
    sol = torch.tensor([[3.0, 2.0, 1.0]])
    grad_output = torch.tensor([[0.5, 1.5, -1.0]])
    expected_grad_input = torch.tensor([[0.5, 1.5, -1.0]])
    grad_input = isotonic_kl_backward(s, sol, grad_output)
    assert_close(grad_input, expected_grad_input)


def test_kl_backward_single_block():
    s = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    sol = torch.tensor([[2.5, 2.5, 2.5, 2.5]])
    grad_output = torch.tensor([[1.0, 3.0, -2.0, 6.0]])
    weights = F.softmax(s, dim=1)
    grad_sum = grad_output.sum()
    expected_grad_input = weights * grad_sum
    grad_input = isotonic_kl_backward(s, sol, grad_output)
    assert_close(grad_input, expected_grad_input)


def test_kl_backward_mixed_blocks():
    s = torch.tensor([[3.0, 4.0, 1.0, 2.0, 0.5]])
    sol = torch.tensor([[2.0, 2.0, 1.0, 1.0, 0.0]])
    grad_output = torch.tensor([[2.0, 4.0, 5.0, -1.0, 3.0]])
    exp_b1 = F.softmax(torch.tensor([3.0, 4.0]), dim=0) * (2.0 + 4.0)
    exp_b2 = F.softmax(torch.tensor([1.0, 2.0]), dim=0) * (5.0 - 1.0)
    exp_b3 = F.softmax(torch.tensor([0.5]), dim=0) * 3.0
    expected_grad_input = torch.cat([exp_b1, exp_b2, exp_b3]).unsqueeze(0)
    grad_input = isotonic_kl_backward(s, sol, grad_output)
    assert_close(grad_input, expected_grad_input)


def test_kl_backward_preserves_gradient_sum_weighted():
    s = torch.randn(1, 10)
    sol = torch.ones(1, 10)
    grad_output = torch.randn(1, 10)
    grad_input = isotonic_kl_backward(s, sol, grad_output)
    expected = F.softmax(s, dim=1) * grad_output.sum()
    assert_close(grad_input, expected)

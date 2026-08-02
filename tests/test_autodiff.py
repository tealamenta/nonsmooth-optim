"""Tests for the autodiff/subgradient mismatch (Bolte-Pauwels phenomena).

These tests pin down the exact claims of Experiment 2: they will fail if a
PyTorch version ever changes the relu'(0) convention.
"""

import torch


def autodiff_grad(fn, x0: float) -> float:
    x = torch.tensor(x0, requires_grad=True)
    fn(x).backward()
    return x.grad.item()


def zero_fn(x):
    return torch.relu(x) - torch.relu(-x) - x


def identity_fn(x):
    return torch.relu(x) - torch.relu(-x)


class TestZeroFunction:
    def test_function_is_identically_zero(self):
        for v in [-2.0, -0.5, 0.0, 0.5, 2.0]:
            assert zero_fn(torch.tensor(v)).item() == 0.0

    def test_autodiff_correct_away_from_kink(self):
        for v in [-1.0, -0.3, 0.7, 2.0]:
            assert autodiff_grad(zero_fn, v) == 0.0

    def test_autodiff_spurious_at_kink(self):
        """The headline claim: autodiff returns -1, not in Clarke subdiff {0}."""
        assert autodiff_grad(zero_fn, 0.0) == -1.0


class TestIdentityFunction:
    def test_function_is_identity(self):
        for v in [-2.0, 0.0, 3.0]:
            assert identity_fn(torch.tensor(v)).item() == v

    def test_gd_halts_at_non_critical_point(self):
        """GD (x0=1, step=1) reaches x=0 in one step and never leaves."""
        x = 1.0
        for _ in range(5):
            x = x - autodiff_grad(identity_fn, x)
        assert x == 0.0
        assert autodiff_grad(identity_fn, 0.0) == 0.0  # spurious stationarity

    def test_perturbation_escapes(self):
        x = 1e-12
        x = x - autodiff_grad(identity_fn, x)
        assert x < -0.9  # descent resumes immediately

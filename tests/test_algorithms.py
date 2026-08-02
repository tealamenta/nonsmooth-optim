"""Tests for nonsmooth problems and first-order methods.

These tests check *mathematical* properties, not implementation details:
subgradient validity (via the subgradient inequality), guaranteed convergence
regimes, and the known failure modes.
"""

import numpy as np
import pytest

from src.problems import LADRegression
from src.algorithms import (
    adagrad, adam, subgradient_constant, subgradient_diminishing,
)


@pytest.fixture
def prob():
    return LADRegression(n=100, d=10, cond_decades=2.0, seed=0)


class TestLADProblem:
    def test_minimum_is_zero_at_w_star(self, prob):
        assert prob.f(prob.w_star) == pytest.approx(0.0)

    def test_f_is_nonnegative(self, prob):
        rng = np.random.default_rng(3)
        for _ in range(10):
            assert prob.f(prob.w_star + rng.standard_normal(prob.d)) >= 0

    def test_subgradient_inequality(self, prob):
        """Convexity: f(y) >= f(x) + <g, y - x> for any subgradient g at x."""
        rng = np.random.default_rng(4)
        for _ in range(20):
            x = prob.w_star + rng.standard_normal(prob.d)
            y = prob.w_star + rng.standard_normal(prob.d)
            g = prob.subgrad(x)
            assert prob.f(y) >= prob.f(x) + g @ (y - x) - 1e-10


class TestMethods:
    def test_diminishing_step_decreases_objective(self, prob):
        hist = subgradient_diminishing(prob, prob.w0(), 3000, c=1.0)
        assert hist[-1] < 0.5 * hist[0]  # meaningful progress
        assert np.all(np.diff(hist) <= 1e-12)  # best-so-far is non-increasing

    def test_constant_step_stalls_above_zero(self, prob):
        hist = subgradient_constant(prob, prob.w0(), 3000, step=0.5)
        # constant-step subgradient cannot converge to 0 on a polyhedral f
        assert hist[-1] > 1e-3

    def test_adagrad_beats_diminishing_on_ill_scaled(self):
        prob = LADRegression(n=100, d=10, cond_decades=4.0, seed=0)
        w0 = prob.w0()
        h_sub = subgradient_diminishing(prob, w0, 5000, c=1.0)
        h_ada = adagrad(prob, w0, 5000, step=1.0)
        assert h_ada[-1] < 0.1 * h_sub[-1]  # at least 10x better

    def test_adam_makes_progress(self, prob):
        hist = adam(prob, prob.w0(), 5000, step=0.05)
        assert hist[-1] < 0.05 * hist[0]

    def test_methods_do_not_modify_w0(self, prob):
        w0 = prob.w0()
        w0_copy = w0.copy()
        subgradient_diminishing(prob, w0, 100)
        adagrad(prob, w0, 100)
        adam(prob, w0, 100)
        np.testing.assert_array_equal(w0, w0_copy)

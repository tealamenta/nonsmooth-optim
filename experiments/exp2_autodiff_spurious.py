"""Experiment 2 — Automatic differentiation is NOT a subgradient oracle on nonsmooth functions.

Two classic phenomena (Bolte & Pauwels, "A mathematical model for automatic
differentiation in machine learning", NeurIPS 2020):

(a) The zero function written as  z(x) = relu(x) - relu(-x) - x  satisfies
    z(x) = 0 for all x, hence z'(x) = 0 everywhere. Autodiff (with the standard
    convention relu'(0) = 0) returns -1 at x = 0: a *spurious* value that is not
    even an element of the Clarke subdifferential {0}.

(b) The identity function written as  f(x) = relu(x) - relu(-x)  satisfies
    f(x) = x, so f has NO critical point (f' = 1 everywhere). Yet gradient
    descent with autodiff, started at x0 = 1 with step 1, lands exactly on
    x = 0, where autodiff returns 0, and halts forever: convergence to a point
    that is not Clarke-critical. An arbitrarily small random perturbation of
    the iterate escapes: the artifact is measure-zero but algorithmically real
    - exactly the kind of gap between clean theory (subgradient oracles) and
    practice (autodiff on compositional programs) at the heart of nonsmooth
    optimization for deep learning.

Outputs: results/exp2_autodiff.png, results/exp2_metrics.txt
"""

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(exist_ok=True)


def autodiff_grad(fn, x0: float) -> float:
    x = torch.tensor(x0, requires_grad=True)
    fn(x).backward()
    return x.grad.item()


def zero_fn(x):
    return torch.relu(x) - torch.relu(-x) - x


def identity_fn(x):
    return torch.relu(x) - torch.relu(-x)


def main():
    # (a) autodiff of the zero function on a grid (make sure x = 0 is included)
    grid = sorted(set(torch.linspace(-1, 1, 2001).tolist()) | {0.0})
    grads = [autodiff_grad(zero_fn, g) for g in grid]
    spurious = [(g, d) for g, d in zip(grid, grads) if abs(d) > 1e-12]
    print(f"(a) zero function: autodiff wrong at {len(spurious)} grid point(s): {spurious}")

    # (b) GD with autodiff on the identity function
    x, step = 1.0, 1.0
    traj = [x]
    for _ in range(20):
        x = x - step * autodiff_grad(identity_fn, x)
        traj.append(x)
    stuck_at = traj[-1]
    true_grad_at_stuck = 1.0  # f(x) = x, f' = 1 everywhere (Clarke subdifferential {1})
    autodiff_at_stuck = autodiff_grad(identity_fn, stuck_at)
    print(f"(b) GD trajectory: {traj[:5]} ... halts at x={stuck_at}")
    print(f"    autodiff grad at halt = {autodiff_at_stuck}, true derivative = {true_grad_at_stuck}")

    # escape with an infinitesimal perturbation
    xp = stuck_at + 1e-12
    escaped = [xp]
    for _ in range(5):
        xp = xp - step * autodiff_grad(identity_fn, xp)
        escaped.append(xp)
    print(f"    after 1e-12 perturbation, iterates resume descent: {escaped}")

    with open(RESULTS / "exp2_metrics.txt", "w") as f:
        f.write("(a) zero function z(x) = relu(x) - relu(-x) - x  (z == 0, z' == 0)\n")
        f.write(f"    autodiff returns {autodiff_grad(zero_fn, 0.0)} at x=0 "
                f"(spurious; Clarke subdifferential = {{0}})\n")
        f.write(f"    grid points with wrong autodiff value: {len(spurious)} / {len(grid)}\n\n")
        f.write("(b) identity f(x) = relu(x) - relu(-x)  (f' == 1, no critical point)\n")
        f.write(f"    GD (x0=1, step=1) halts at x = {stuck_at} after 1 step, forever\n")
        f.write(f"    autodiff grad there = {autodiff_at_stuck}, true derivative = 1\n")
        f.write(f"    1e-12 perturbation escapes: next iterates {escaped[1:3]}\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(grid, grads, ".", ms=2, label="autodiff $\\partial z$")
    axes[0].axhline(0, color="k", lw=1, alpha=0.6, label="true $z' \\equiv 0$")
    axes[0].plot([0], [-1], "rx", ms=12, mew=3, label="spurious value at $x=0$")
    axes[0].set_title("(a) autodiff of the zero function\n$z(x) = \\mathrm{relu}(x) - \\mathrm{relu}(-x) - x$")
    axes[0].set_xlabel("$x$")
    axes[0].set_ylabel("autodiff output")
    axes[0].legend()

    axes[1].plot(range(len(traj)), traj, "o-", label="GD iterates (autodiff)")
    axes[1].axhline(0, color="r", ls="--", lw=1,
                    label="halt at $x=0$: NOT Clarke-critical ($f'\\equiv 1$)")
    axes[1].set_title("(b) GD on $f(x) = \\mathrm{relu}(x) - \\mathrm{relu}(-x) = x$")
    axes[1].set_xlabel("iteration")
    axes[1].set_ylabel("$x_k$")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("Autodiff is not a subgradient oracle: spurious stationarity on nonsmooth programs")
    fig.tight_layout()
    fig.savefig(RESULTS / "exp2_autodiff.png", dpi=150)
    print(f"saved {RESULTS / 'exp2_autodiff.png'}")


if __name__ == "__main__":
    main()

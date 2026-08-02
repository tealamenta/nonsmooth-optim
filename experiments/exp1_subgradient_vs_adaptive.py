"""Experiment 1 — Subgradient methods vs adaptive methods on nonsmooth LAD regression.

Problem: f(w) = mean |X(w - w*)|, polyhedral, min value 0, with badly scaled
columns (4 decades). We compare:
  - constant-step subgradient (stalls at a plateau proportional to the step),
  - diminishing-step subgradient c/sqrt(k) (classical O(1/sqrt k) guarantee),
  - AdaGrad (adaptive per-coordinate steps, suited to bad scaling),
  - Adam (the practitioner's default, few nonsmooth guarantees).

Outputs: results/exp1_lad.png, results/exp1_metrics.txt
"""

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.problems import LADRegression
from src.algorithms import subgradient_constant, subgradient_diminishing, adagrad, adam

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"
RESULTS.mkdir(exist_ok=True)

N_ITERS = 20000


def main():
    prob = LADRegression(n=200, d=20, cond_decades=4.0, seed=0)
    w0 = prob.w0(seed=1)

    runs = {
        "subgradient, constant step 0.1": subgradient_constant(prob, w0, N_ITERS, step=0.1),
        "subgradient, step $c/\\sqrt{k}$": subgradient_diminishing(prob, w0, N_ITERS, c=1.0),
        "AdaGrad (step 1.0)": adagrad(prob, w0, N_ITERS, step=1.0),
        "Adam (step 0.05)": adam(prob, w0, N_ITERS, step=0.05),
    }

    with open(RESULTS / "exp1_metrics.txt", "w") as f:
        f.write(f"{'method':<34}{'f_best @1k':>12}{'f_best @20k':>13}\n")
        for name, hist in runs.items():
            f.write(f"{name:<34}{hist[999]:>12.2e}{hist[-1]:>13.2e}\n")
            print(f"{name:<34} f_best@1k={hist[999]:.2e}  f_best@20k={hist[-1]:.2e}")

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, hist in runs.items():
        ax.loglog(np.arange(1, len(hist) + 1), hist, label=name, lw=1.8)
    kk = np.arange(1, N_ITERS + 1)
    ax.loglog(kk, 2.0 / np.sqrt(kk), "k--", lw=1, alpha=0.6, label=r"$O(1/\sqrt{k})$ reference")
    ax.set_xlabel("iteration $k$")
    ax.set_ylabel(r"best objective $f^{best}_k$  (min $f$ = 0)")
    ax.set_title("Nonsmooth LAD regression, badly scaled (4 decades)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "exp1_lad.png", dpi=150)
    print(f"saved {RESULTS / 'exp1_lad.png'}")


if __name__ == "__main__":
    main()

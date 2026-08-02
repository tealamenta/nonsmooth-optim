# Nonsmooth Optimization for Machine Learning — Toy-Scale Experiments

Two small, fully reproducible experiments on nonsmooth first-order optimization:
**subgradient vs adaptive methods on an ill-scaled polyhedral problem**, and
**why automatic differentiation is not a subgradient oracle** (spurious
stationary points on ReLU programs). Everything runs on CPU in seconds, with
fixed seeds, on problems where the ground truth is known exactly.

## Experiment 1 — Subgradient vs adaptive methods (LAD regression)

Problem: least absolute deviations $f(w) = \frac{1}{n}\|X(w - w^\star)\|_1$ —
polyhedral, nonsmooth at the optimum, minimum value 0 — with column scales
spanning **4 orders of magnitude** (the ill-conditioning that per-coordinate
adaptive methods were designed for).

| method | best objective @ 20k iters |
|---|---|
| subgradient, constant step 0.1 | 4.4e+01 (stalls) |
| subgradient, step $c/\sqrt{k}$ | 1.3e+01 |
| AdaGrad | 1.8e-01 |
| Adam | **7.3e-02** |

![exp1](results/exp1_lad.png)

The classical $O(1/\sqrt{k})$ guarantee is scale-blind: on badly scaled data the
diminishing-step subgradient method is useless at practical horizons, while
AdaGrad's per-coordinate steps deliver a ~100x better objective — and Adam does
even better *without any nonsmooth convergence guarantee at this generality*.
The gap between what we can prove and what works is the whole story.

## Experiment 2 — Autodiff is not a subgradient oracle

Two classic phenomena (Bolte & Pauwels, NeurIPS 2020) reproduced in PyTorch:

- **(a)** The zero function written as `relu(x) - relu(-x) - x` has derivative 0
  everywhere, but autodiff returns **-1** at $x=0$ — a value that is not even in
  the Clarke subdifferential $\{0\}$.
- **(b)** The identity function written as `relu(x) - relu(-x)` has **no critical
  point** ($f' \equiv 1$), yet gradient descent (x₀=1, step 1) lands exactly on
  $x=0$, where autodiff returns 0, and **halts forever** — convergence to a
  non-Clarke-critical point. A $10^{-12}$ perturbation escapes.

![exp2](results/exp2_autodiff.png)

Training algorithms do not consume Clarke subgradients: they consume whatever
the chain rule produces on compositional programs (a *conservative field*).
Analyzing the algorithms actually used on the function classes actually
encountered — rather than idealized oracles on idealized classes — is precisely
where nonsmooth optimization theory needs to go.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m experiments.exp1_subgradient_vs_adaptive
.venv/bin/python -m experiments.exp2_autodiff_spurious
```

Runs in seconds on CPU. All seeds fixed.

## Tests

The mathematical claims are pinned by unit tests (subgradient inequality,
guaranteed convergence regimes, the exact Bolte–Pauwels failure values), run in
CI on every push:

```bash
.venv/bin/pip install pytest && .venv/bin/python -m pytest tests/ -v
```

## Layout

```
src/
  problems.py    # nonsmooth test problems (LAD regression, ill-scaled)
  algorithms.py  # subgradient (constant/diminishing), AdaGrad, Adam
experiments/
  exp1_subgradient_vs_adaptive.py
  exp2_autodiff_spurious.py
tests/           # mathematical property tests (14 tests, ~1s)
results/         # figures + metrics (committed for convenience)
```

## References

1. Duchi, Hazan & Singer, *Adaptive Subgradient Methods for Online Learning and Stochastic Optimization*, JMLR 2011.
2. Bolte & Pauwels, *A Mathematical Model for Automatic Differentiation in Machine Learning*, NeurIPS 2020.
3. Davis, Drusvyatskiy, Kakade & Lee, *Stochastic Subgradient Method Converges on Tame Functions*, FoCM 2020.
4. Défossez, Bottou, Bach & Usunier, *A Simple Convergence Proof of Adam and Adagrad*, TMLR 2022.

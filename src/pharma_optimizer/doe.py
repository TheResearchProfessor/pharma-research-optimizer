"""Coded designs. Experimental order is separate from standard design order."""

from itertools import combinations, product
from math import comb

import numpy as np
import pandas as pd

from ._validation import integer


def _frame(rows, k):
    return pd.DataFrame(rows, columns=[f"x{i + 1}" for i in range(k)], dtype=float)


def full_factorial(k, levels=2):
    """Full factorial at equally spaced coded levels in [-1, 1]."""
    k = integer(k, "k", 1, 10)
    levels = integer(levels, "levels", 2, 5)
    if levels**k > 100_000:
        raise ValueError("Design exceeds 100,000 runs")
    return _frame(product(np.linspace(-1, 1, levels), repeat=k), k)


def half_fraction(k):
    """Regular 2^(k-1) fraction with last factor = product of all other factors.

    Defining relation I=x1*x2*...*xk; resolution k. For k=3, main effects
    are aliased with two-factor interactions. This is a screening design.
    """
    k = integer(k, "k", 3, 10)
    base = full_factorial(k - 1).to_numpy()
    return _frame(np.column_stack((base, np.prod(base, axis=1))), k)


def box_behnken(k=3, centers=3):
    """Classical pairwise construction, supported for 3 or 4 factors only."""
    k = integer(k, "k", 3, 4)
    centers = integer(centers, "centers", 1, 100)
    rows = []
    for i, j in combinations(range(k), 2):
        for a, b in product((-1, 1), repeat=2):
            row = np.zeros(k)
            row[i], row[j] = a, b
            rows.append(row)
    return _frame(rows + [np.zeros(k) for _ in range(centers)], k)


def central_composite(k=3, centers=5, alpha="rotatable"):
    """Circumscribed CCD; alpha='face' keeps all points in [-1, 1].

    Rotatable alpha=(2**k)**0.25 extends beyond factorial low/high settings.
    """
    k = integer(k, "k", 2, 8)
    centers = integer(centers, "centers", 1, 100)
    if alpha not in ("rotatable", "face"):
        raise ValueError("alpha must be 'rotatable' or 'face'")
    distance = (2**k) ** 0.25 if alpha == "rotatable" else 1.0
    axial = np.vstack((np.eye(k), -np.eye(k))) * distance
    return _frame(np.vstack((full_factorial(k), axial, np.zeros((centers, k)))), k)


def simplex_lattice(k=3, degree=2):
    """Mixture fractions on a simplex lattice, summing to 1 per run.

    Fit with a mixture-specific model, not the ordinary quadratic RSM below.
    """
    k = integer(k, "k", 2, 10)
    degree = integer(degree, "degree", 1, 20)
    if comb(degree + k - 1, k - 1) > 100_000:
        raise ValueError("Design exceeds 100,000 runs")

    def compositions(total, parts):
        if parts == 1:
            yield (total,)
        else:
            for value in range(total + 1):
                for rest in compositions(total - value, parts - 1):
                    yield (value,) + rest

    return _frame(np.array(list(compositions(degree, k))) / degree, k)


def decode(design, bounds):
    """Map coded -1/+1 to low/high in user-specified physical units."""
    if list(bounds) != list(design.columns):
        raise ValueError("bounds keys must match design columns and order")
    result = design.copy()
    for column, pair in bounds.items():
        lo, hi = np.asarray(pair, dtype=float)
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError("Each factor requires finite low < high bounds")
        result[column] = (lo + hi) / 2 + design[column] * (hi - lo) / 2
    return result


def randomize(design, seed=42):
    result = design.sample(frac=1, random_state=seed).copy()
    result.insert(0, "standard_run", result.index.to_numpy() + 1)
    result = result.reset_index(drop=True)
    result.insert(0, "run_order", np.arange(1, len(result) + 1))
    return result

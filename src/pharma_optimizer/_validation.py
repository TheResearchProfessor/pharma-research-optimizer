"""Shared strict validation. Missing/nonfinite observations are never silently removed."""

import numpy as np


def vector(values, name, minimum=1, positive=False, nonnegative=False):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or len(a) < minimum or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be a finite 1D array with at least {minimum} observations")
    if positive and np.any(a <= 0):
        raise ValueError(f"{name} must be strictly positive")
    if nonnegative and np.any(a < 0):
        raise ValueError(f"{name} must be nonnegative")
    return a


def aligned(*arrays):
    if len({len(a) for a in arrays}) != 1:
        raise ValueError("Input arrays must have equal lengths")


def integer(value, name, low, high):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or not low <= value <= high
    ):
        raise ValueError(f"{name} must be an integer from {low} to {high}")
    return int(value)

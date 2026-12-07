"""Cumulative fractional-release models; explicit time unit and zero initial release."""

import numpy as np

from ._validation import aligned, vector
from .fitting import nonlinear_fit


def fit_release(time, fraction, model="higuchi", time_unit="h"):
    """Unweighted nonlinear fit on the original fractional-release scale.

    Fractions must be relative to known total releasable amount, not divided by
    the last observation. Peppas uses only 0 < fraction <= 0.60 and time > 0.
    Other models use all supplied rows; Higuchi validity still needs review.
    """
    x = vector(time, "time", minimum=3, nonnegative=True)
    y = vector(fraction, "released fraction", minimum=3, nonnegative=True)
    aligned(x, y)
    if np.any(y > 1) or np.any(np.diff(x) <= 0):
        raise ValueError("Fractions must lie in [0,1] and time must increase strictly")
    if time_unit not in ("s", "min", "h", "day"):
        raise ValueError("time_unit must be s, min, h or day")
    if np.ptp(y) == 0:
        raise ValueError("Release response must vary")
    if np.any((x == 0) & (y != 0)):
        raise ValueError(
            "These models assume zero release at time zero; burst release needs another model"
        )
    notes = [
        f"Time unit: {time_unit}; fractional release (0..1). Zero initial release assumed.",
        "Fits do not establish release mechanism; cumulative errors may be correlated.",
        "Compare AIC only for the same observations, response scale and error model.",
    ]
    if np.any(np.diff(y) < 0):
        notes.append(
            "Observed cumulative release decreases; review assay noise and sampling correction."
        )
    mask = np.ones(len(x), dtype=bool)
    if model == "zero_order":
        fun, names, initial, bounds = lambda t, k: k * t, ["k"], [max(y) / max(x)], (0, np.inf)
    elif model == "first_order":
        fun, names, initial, bounds = (
            lambda t, k: -np.expm1(-k * t),
            ["k"],
            [1 / max(x)],
            (0, np.inf),
        )
    elif model == "higuchi":
        fun, names, initial, bounds = (
            lambda t, k: k * np.sqrt(t),
            ["k"],
            [max(y) / np.sqrt(max(x))],
            (0, np.inf),
        )
        notes.append(
            "Higuchi requires diffusion-dominated matrix conditions, sink conditions and negligible swelling/erosion."
        )
    elif model == "peppas":
        mask = (x > 0) & (y > 0) & (y <= 0.60)
        x, y = x[mask], y[mask]
        if len(x) < 3:
            raise ValueError(
                "Peppas requires at least 3 positive-time points with 0 < fraction <= 0.60"
            )
        fun, names, initial, bounds = (
            lambda t, k, n: k * t**n,
            ["k", "n"],
            [max(y) / np.sqrt(max(x)), 0.5],
            ([0, 0], [np.inf, 3]),
        )
        notes.append(
            "Peppas early-release subset only; n interpretation depends on geometry. n constrained to [0,3]."
        )
    else:
        raise ValueError("model must be zero_order, first_order, higuchi or peppas")
    result = nonlinear_fit(model, fun, names, x, y, initial, bounds, notes)
    result.observations.insert(0, "source_row", np.flatnonzero(mask))
    result.observations.rename(columns={"x": f"time_{time_unit}"}, inplace=True)
    return result


def sampling_corrected_fraction(concentration, vessel_volume, sample_volume, total_mass):
    """Equal-volume withdrawals replaced with drug-free medium after each sample.

    Mass at sample n = C_n*V + v*sum(C_previous). Concentration, volume and total
    mass must use compatible units (e.g. mg/mL, mL, mg). No correction for degradation.
    """
    c = vector(concentration, "concentration", nonnegative=True)
    if (
        not np.isfinite([vessel_volume, sample_volume, total_mass]).all()
        or not 0 <= sample_volume < vessel_volume
        or total_mass <= 0
    ):
        raise ValueError("Require 0 <= sample volume < vessel volume and positive total mass")
    previous = np.r_[0, np.cumsum(c[:-1])]
    return (c * vessel_volume + sample_volume * previous) / total_mass

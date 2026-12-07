"""Steady flow and oscillatory rheology. Stress/moduli: Pa; rate/frequency: s^-1/rad s^-1."""

import numpy as np
import pandas as pd

from ._validation import aligned, integer, vector
from .fitting import nonlinear_fit


def power_law(rate, consistency, exponent):
    return consistency * np.asarray(rate) ** exponent


def herschel_bulkley(rate, yield_stress, consistency, exponent):
    return yield_stress + power_law(rate, consistency, exponent)


def cross_viscosity(rate, eta_infinity, delta_eta, time_constant, exponent):
    """eta0=eta_infinity+delta_eta; parameterization enforces eta0 >= eta_infinity."""
    return eta_infinity + delta_eta / (1 + (time_constant * np.asarray(rate)) ** exponent)


def fit_flow(rate_s, response, model="power_law"):
    """Fit stress (Pa) for power law/HB; viscosity (Pa.s) for Cross.

    Uses unweighted original-scale residuals. Instrument uncertainty, slip, inertia,
    equilibration, and appropriate shear-rate range require experimental review.
    """
    x = vector(rate_s, "shear rate / s^-1", minimum=3, positive=True)
    y = vector(response, "stress / Pa or Cross viscosity / Pa.s", minimum=3, positive=True)
    aligned(x, y)
    if len(np.unique(x)) < 3:
        raise ValueError("At least three distinct shear rates are required")
    slope, intercept = np.polyfit(np.log(x), np.log(y), 1)
    n0 = float(np.clip(slope, 0.05, 2.5))
    k0 = float(np.exp(intercept))
    if model == "power_law":
        fun, names, initial = power_law, ["K_Pa_s_n", "n"], [k0, n0]
        bounds = ([0, 0], [np.inf, 5])
    elif model == "herschel_bulkley":
        fun, names, initial = (
            herschel_bulkley,
            ["yield_stress_Pa", "K_Pa_s_n", "n"],
            [min(y) * 0.5, k0, n0],
        )
        bounds = ([0, 0, 0], [np.inf, np.inf, 5])
    elif model == "cross":
        fun, names = (
            cross_viscosity,
            ["eta_infinity_Pa_s", "delta_eta_Pa_s", "time_constant_s", "m"],
        )
        initial = [min(y) * 0.5, max(y) - min(y) * 0.5, 1 / np.median(x), 1]
        bounds = ([0, 0, 0, 0], [np.inf, np.inf, np.inf, 5])
    else:
        raise ValueError("model must be power_law, herschel_bulkley or cross")
    return nonlinear_fit(
        model,
        fun,
        names,
        x,
        y,
        initial,
        bounds,
        ["Exponent constrained to [0,5]; inspect parameter bounds and residuals."],
    )


def oscillatory(omega_rad_s, storage_pa, loss_pa):
    omega = vector(omega_rad_s, "angular frequency / rad s^-1", positive=True)
    gp = vector(storage_pa, "storage modulus / Pa", positive=True)
    gpp = vector(loss_pa, "loss modulus / Pa", nonnegative=True)
    aligned(omega, gp, gpp)
    magnitude = np.hypot(gp, gpp)
    return pd.DataFrame(
        {
            "omega_rad_s": omega,
            "storage_pa": gp,
            "loss_pa": gpp,
            "complex_modulus_pa": magnitude,
            "tan_delta": gpp / gp,
            "complex_viscosity_pa_s": magnitude / omega,
        }
    )


def crossover_points(axis, storage_pa, loss_pa):
    """Linear interpolation of all measured G'=G'' crossings, in supplied axis units.

    A temperature crossover is an operational marker, not a universal gel point.
    """
    x = vector(axis, "sweep axis", minimum=2)
    a = vector(storage_pa, "storage", nonnegative=True)
    b = vector(loss_pa, "loss", nonnegative=True)
    aligned(x, a, b)
    if np.any(np.diff(x) <= 0):
        raise ValueError("Sweep axis must increase strictly; split heating and cooling branches")
    delta = a - b
    if np.any((delta[:-1] == 0) & (delta[1:] == 0)):
        raise ValueError("Equality spans an interval; no unique crossover in that interval")
    roots = x[delta == 0].tolist()
    for i in np.flatnonzero(delta[:-1] * delta[1:] < 0):
        roots.append(float(x[i] - delta[i] * (x[i + 1] - x[i]) / (delta[i + 1] - delta[i])))
    return sorted(roots)


def lvr_limit(strain, storage_pa, baseline_points=3, tolerance=0.05):
    """First departure from initial G' plateau, using relative deviation criterion.

    Strain units are preserved. Requires a stable initial baseline. A baseline
    inside the LVR must be experimentally established; this heuristic cannot prove it.
    """
    x = vector(strain, "strain", positive=True, minimum=4)
    y = vector(storage_pa, "storage", positive=True)
    aligned(x, y)
    baseline_points = integer(baseline_points, "baseline_points", 2, len(x) - 1)
    if np.any(np.diff(x) <= 0) or not 0 < tolerance < 1:
        raise ValueError("Require increasing strain and 0 < tolerance < 1")
    baseline = float(np.mean(y[:baseline_points]))
    deviation = np.abs(y / baseline - 1)
    if np.any(deviation[:baseline_points] > tolerance):
        raise ValueError("Initial points do not form a stable plateau")
    failures = np.flatnonzero(deviation > tolerance)
    first = int(failures[0]) if len(failures) else None
    return {
        "baseline_pa": baseline,
        "last_within_tolerance": float(x[first - 1] if first else x[-1]),
        "first_outside_tolerance": float(x[first]) if first is not None else None,
        "limit_observed": first is not None,
        "tolerance": tolerance,
    }


def hysteresis_area(rate_s, up_stress_pa, down_stress_pa):
    """Signed integral (up-down) d(rate), Pa/s; same increasing rate grid required.

    Loop area is protocol-dependent and alone does not establish thixotropy.
    """
    x = vector(rate_s, "rate", minimum=2, nonnegative=True)
    up = vector(up_stress_pa, "up stress", nonnegative=True)
    down = vector(down_stress_pa, "down stress", nonnegative=True)
    aligned(x, up, down)
    if np.any(np.diff(x) <= 0):
        raise ValueError("Supply both branches on the same strictly increasing rate grid")
    from scipy.integrate import trapezoid

    return float(trapezoid(up - down, x))

"""Common nonlinear least-squares diagnostics on the original response scale."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


@dataclass
class FitResult:
    model: str
    parameters: dict
    parameter_se: dict
    observations: pd.DataFrame
    metrics: dict
    notes: list


def nonlinear_fit(name, function, names, x, y, initial, bounds, notes=None):
    if len(x) <= len(names):
        raise ValueError("Need more observations than fitted parameters")
    if len(np.unique(x)) <= len(names):
        raise ValueError("Need more distinct predictor values than fitted parameters")
    params, covariance = curve_fit(
        function, x, y, p0=initial, bounds=bounds, maxfev=50_000, x_scale="jac"
    )
    predicted = function(x, *params)
    residual = y - predicted
    sse = float(residual @ residual)
    total = float(np.sum((y - np.mean(y)) ** 2))
    n, p = len(y), len(params)
    # Gaussian residual likelihood: p regression parameters plus residual variance.
    likelihood_k = p + 1
    aic = float(n * np.log(max(sse / n, np.finfo(float).tiny)) + 2 * likelihood_k)
    aicc = (
        aic + 2 * likelihood_k * (likelihood_k + 1) / (n - likelihood_k - 1)
        if n > likelihood_k + 1
        else None
    )
    se = np.sqrt(np.maximum(0, np.diag(covariance)))
    notes = list(notes or [])
    if not np.isfinite(covariance).all() or np.linalg.cond(covariance) > 1e12:
        notes.append(
            "Parameter covariance is ill-conditioned; uncertainty estimates may be unreliable."
        )
    return FitResult(
        name,
        dict(zip(names, params.tolist())),
        dict(zip(names, se.tolist())),
        pd.DataFrame({"x": x, "observed": y, "fitted": predicted, "residual": residual}),
        {
            "n": n,
            "parameters": p,
            "sse": sse,
            "rmse": float(np.sqrt(sse / n)),
            "r_squared": 1 - sse / total if total > 0 else None,
            "aic": aic,
            "aicc": aicc,
        },
        notes,
    )

"""Linear calibration and first-order propagation of measurement uncertainty."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from ._validation import aligned, vector


@dataclass
class LinearCalibration:
    fit: object
    x_range: tuple
    x_unit: str
    y_unit: str

    def predict(self, reference_values, confidence=0.95):
        x = vector(reference_values, "reference values")
        if not 0 < confidence < 1:
            raise ValueError("confidence must be between 0 and 1")
        if np.any((x < self.x_range[0]) | (x > self.x_range[1])):
            raise ValueError("Prediction outside calibrated reference range")
        return self.fit.get_prediction(np.column_stack((np.ones(len(x)), x))).summary_frame(
            alpha=1 - confidence
        )

    def inverse(self, responses):
        """Point estimates only; no inverse-prediction interval is asserted."""
        y = vector(responses, "responses")
        intercept, slope = self.fit.params
        ci = np.asarray(self.fit.conf_int(alpha=0.05))[1]
        if slope == 0 or ci[0] <= 0 <= ci[1]:
            raise ValueError("Slope is not distinguishable from zero at 95%; inversion is unstable")
        x = (y - intercept) / slope
        if np.any((x < self.x_range[0]) | (x > self.x_range[1])):
            raise ValueError("Inverse estimate outside calibrated reference range")
        return pd.DataFrame({"response": y, "reference_estimate": x})

    def summary(self):
        return {
            "intercept": float(self.fit.params[0]),
            "slope": float(self.fit.params[1]),
            "r_squared": float(self.fit.rsquared),
            "residual_sd": float(np.sqrt(self.fit.mse_resid)),
            "n": int(self.fit.nobs),
            "x_unit": self.x_unit,
            "y_unit": self.y_unit,
            "reference_range": self.x_range,
            "note": "OLS assumes negligible reference error and independent constant-variance response errors. Inverse results are point estimates, not uncertainty intervals.",
        }


def linear_calibration(reference, response, *, x_unit, y_unit):
    x, y = vector(reference, "reference", 3), vector(response, "response", 3)
    aligned(x, y)
    if len(np.unique(x)) < 3 or np.ptp(y) == 0:
        raise ValueError("Need at least three distinct reference values and varying responses")
    if (
        not isinstance(x_unit, str)
        or not x_unit.strip()
        or not isinstance(y_unit, str)
        or not y_unit.strip()
    ):
        raise ValueError(
            "Declare reference and response units (use 'dimensionless' if appropriate)"
        )
    matrix = np.column_stack((np.ones(len(x)), x))
    if np.linalg.matrix_rank(matrix) != 2:
        raise ValueError("Calibration matrix is rank deficient; rescale reference values")
    return LinearCalibration(
        sm.OLS(y, matrix).fit(), (float(min(x)), float(max(x))), x_unit, y_unit
    )


def propagate_uncertainty(gradient, covariance):
    """u_y = sqrt(g.T C g), including correlations; first-order linearization.

    Derivatives and covariance must use compatible units. Input uncertainties are
    standard uncertainties. This is not an expanded uncertainty or confidence interval.
    """
    g = vector(gradient, "gradient")
    c = np.asarray(covariance, dtype=float)
    if c.shape != (len(g), len(g)) or not np.isfinite(c).all():
        raise ValueError("Covariance must be a finite square matrix matching the gradient")
    scale = max(float(np.max(np.abs(c))), np.finfo(float).tiny)
    if not np.allclose(c, c.T, rtol=1e-10, atol=1e-12 * scale):
        raise ValueError("Covariance must be symmetric")
    if np.linalg.eigvalsh(c).min() < -1e-12 * scale:
        raise ValueError("Covariance must be positive semidefinite")
    variance = float(g @ c @ g)
    if not np.isfinite(variance):
        raise ValueError("Uncertainty calculation overflow")
    return {
        "variance": max(0.0, variance),
        "standard_uncertainty": float(np.sqrt(max(0.0, variance))),
        "method": "first-order covariance propagation",
    }

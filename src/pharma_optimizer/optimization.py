"""Full quadratic OLS and bounded multi-response desirability optimization."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import differential_evolution

from ._validation import aligned, vector


def quadratic_matrix(x):
    x = pd.DataFrame(x).astype(float)
    if x.empty or x.columns.duplicated().any() or not np.isfinite(x.to_numpy()).all():
        raise ValueError("Factors must be a nonempty finite table with unique columns")
    values = {"Intercept": np.ones(len(x))}
    for c in x:
        values[str(c)] = x[c].to_numpy()
    for c in x:
        values[f"{c}^2"] = x[c].to_numpy() ** 2
    for a, b in combinations(x.columns, 2):
        values[f"{a}:{b}"] = x[a].to_numpy() * x[b].to_numpy()
    expected = 1 + 2 * x.shape[1] + x.shape[1] * (x.shape[1] - 1) // 2
    if len(values) != expected:
        raise ValueError("Factor names collide with generated polynomial terms")
    return pd.DataFrame(values)


@dataclass
class SurfaceModel:
    fit: object
    factors: list
    limits: np.ndarray
    x: pd.DataFrame
    y: np.ndarray

    def predict(self, x, allow_extrapolation=False, alpha=0.05):
        x = pd.DataFrame(x)
        if list(x.columns) != self.factors:
            raise ValueError("Prediction factor names and order must match training data")
        a = x.to_numpy(dtype=float)
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")
        if not allow_extrapolation and np.any((a < self.limits[:, 0]) | (a > self.limits[:, 1])):
            raise ValueError("Prediction outside observed marginal factor ranges")
        return self.fit.get_prediction(quadratic_matrix(x)).summary_frame(alpha=alpha)

    def diagnostics(self):
        influence = self.fit.get_influence()
        return pd.DataFrame(
            {
                "observed": self.y,
                "fitted": self.fit.fittedvalues,
                "residual": self.fit.resid,
                "leverage": influence.hat_matrix_diag,
                "cooks_distance": influence.cooks_distance[0],
            }
        )

    def anova(self):
        """Overall regression ANOVA, not term-by-term sequential tests."""
        return pd.DataFrame(
            {
                "source": ["regression", "residual"],
                "sum_sq": [self.fit.ess, self.fit.ssr],
                "df": [self.fit.df_model, self.fit.df_resid],
                "F": [self.fit.fvalue, np.nan],
                "p_value": [self.fit.f_pvalue, np.nan],
            }
        )

    def lack_of_fit(self):
        """Pure-error lack-of-fit F test; requires exact replicated factor rows."""
        frame = self.x.copy()
        frame["__response__"] = self.y
        groups = frame.groupby(self.factors, dropna=False)["__response__"]
        pure_ss = float(groups.apply(lambda v: ((v - v.mean()) ** 2).sum()).sum())
        pure_df = len(frame) - groups.ngroups
        lof_df = self.fit.df_resid - pure_df
        if pure_df <= 0 or lof_df <= 0 or pure_ss <= np.finfo(float).eps:
            raise ValueError(
                "Lack-of-fit needs replication with nonzero pure error and remaining df"
            )
        lof_ss = max(0.0, float(self.fit.ssr) - pure_ss)
        f = (lof_ss / lof_df) / (pure_ss / pure_df)
        return {
            "F": f,
            "p_value": float(stats.f.sf(f, lof_df, pure_df)),
            "pure_error_df": pure_df,
            "lack_of_fit_df": float(lof_df),
        }


def fit_quadratic(x, y):
    x = pd.DataFrame(x).reset_index(drop=True)
    if "__response__" in x.columns:
        raise ValueError("Reserved factor name __response__")
    y = vector(y, "response", minimum=3)
    aligned(x, y)
    matrix = quadratic_matrix(x)
    if len(x) <= matrix.shape[1]:
        raise ValueError("Need more runs than model coefficients for residual degrees of freedom")
    if np.linalg.matrix_rank(matrix) < matrix.shape[1]:
        raise ValueError("Rank-deficient quadratic design; add runs or use a suitable model")
    if np.ptp(y) == 0:
        raise ValueError("Response must vary")
    fit = sm.OLS(y, matrix).fit()
    return SurfaceModel(fit, list(x.columns), np.array([x.min(), x.max()]).T, x, y)


def desirability(value, goal, low, high, target=None, shape=1.0):
    """Derringer-style 0..1 desirability; thresholds are user-defined research choices."""
    if not np.isfinite([low, high, shape]).all() or low >= high or shape <= 0:
        raise ValueError("Require finite low < high and positive shape")
    value = np.asarray(value, dtype=float)
    if not np.isfinite(value).all():
        raise ValueError("Response values must be finite")
    if goal == "maximize":
        d = np.clip((value - low) / (high - low), 0, 1)
    elif goal == "minimize":
        d = np.clip((high - value) / (high - low), 0, 1)
    elif goal == "target":
        if target is None or not low < target < high:
            raise ValueError("Target must lie strictly between low and high")
        d = np.clip(
            np.minimum((value - low) / (target - low), (high - value) / (high - target)), 0, 1
        )
    else:
        raise ValueError("goal must be maximize, minimize or target")
    return d**shape


def optimize(models, specifications, bounds, weights=None, seed=42):
    """Bounded numerical search; independent responses, no mixture constraints.

    A numerical candidate is not an experimentally validated optimum. Bounds must
    lie within each model's marginal observed range; that box is not a convex hull.
    """
    if not models or set(models) != set(specifications):
        raise ValueError("Provide a specification for every response model")
    first = next(iter(models.values()))
    if list(bounds) != first.factors:
        raise ValueError("bounds must match model factors in order")
    b = np.asarray(list(bounds.values()), dtype=float)
    if b.shape != (len(first.factors), 2) or not np.isfinite(b).all() or np.any(b[:, 0] >= b[:, 1]):
        raise ValueError("Invalid search bounds")
    for name, model in models.items():
        if (
            model.factors != first.factors
            or np.any(b[:, 0] < model.limits[:, 0])
            or np.any(b[:, 1] > model.limits[:, 1])
        ):
            raise ValueError("Search bounds must be inside every model's observed factor ranges")
        desirability(0.0, **specifications[name])
    w = np.ones(len(models)) if weights is None else vector(weights, "weights", positive=True)
    aligned(w, models)

    def evaluate(point):
        matrix = quadratic_matrix(pd.DataFrame([point], columns=first.factors)).to_numpy()
        predictions = {
            name: float(matrix[0] @ model.fit.params.to_numpy()) for name, model in models.items()
        }
        ds = np.array([desirability(predictions[n], **specifications[n]) for n in models])
        score = 0.0 if np.any(ds == 0) else float(np.exp(np.dot(w, np.log(ds)) / w.sum()))
        return score, predictions

    result = differential_evolution(lambda p: -evaluate(p)[0], b, seed=seed, tol=1e-8)
    score, predictions = evaluate(result.x)
    if score <= 0:
        raise ValueError(
            "No positive-desirability candidate found; review thresholds or search bounds"
        )
    return {
        "factors": dict(zip(first.factors, result.x.tolist())),
        "predictions": predictions,
        "desirability": score,
        "converged": bool(result.success),
        "message": str(result.message),
    }

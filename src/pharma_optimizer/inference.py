"""General-purpose, explicit exploratory inference with reproducible settings."""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from ._validation import aligned, integer, vector


def correlation(x, y, *, method, assumptions_confirmed=False):
    if not assumptions_confirmed:
        raise ValueError(
            "Review independent pairs, outliers and the selected correlation assumptions"
        )
    x, y = vector(x, "x", 3), vector(y, "y", 3)
    aligned(x, y)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError("Correlation is undefined for constant values")
    if method == "pearson":
        r = stats.pearsonr(x, y)
    elif method == "spearman":
        r = stats.spearmanr(x, y)
    else:
        raise ValueError("method must be pearson or spearman")
    return {
        "method": method,
        "n": len(x),
        "coefficient": float(r.statistic),
        "p_value": float(r.pvalue),
        "note": "Association is not causation. Pearson inference assumes appropriate bivariate distribution; Spearman p-values are asymptotic and may be inaccurate for small samples or many ties.",
    }


def bootstrap_interval(
    values,
    *,
    statistic="mean",
    confidence=0.95,
    resamples=5000,
    seed=42,
    independent_units_confirmed=False,
):
    """IID percentile bootstrap of mean or median; bounded memory via small batches."""
    if not independent_units_confirmed:
        raise ValueError("Confirm that rows are independent experimental units")
    values = vector(values, "values", 3)
    if len(values) > 100_000:
        raise ValueError("At most 100,000 observations supported")
    integer(resamples, "resamples", 100, 100_000)
    integer(seed, "seed", 0, 2**32 - 1)
    if len(values) * resamples > 100_000_000:
        raise ValueError("Bootstrap exceeds 100 million sampled values; reduce resamples")
    if statistic not in ("mean", "median") or not 0 < confidence < 1:
        raise ValueError("Select mean/median and 0 < confidence < 1")
    fun = np.mean if statistic == "mean" else np.median
    rng = np.random.default_rng(seed)
    estimates = np.empty(resamples)
    batch = max(1, min(100, 1_000_000 // len(values)))
    for start in range(0, resamples, batch):
        count = min(batch, resamples - start)
        sampled = rng.choice(values, size=(count, len(values)), replace=True)
        estimates[start : start + count] = fun(sampled, axis=1)
    interval = np.quantile(estimates, [(1 - confidence) / 2, (1 + confidence) / 2])
    return {
        "statistic": statistic,
        "estimate": float(fun(values)),
        "ci_low": float(interval[0]),
        "ci_high": float(interval[1]),
        "confidence": confidence,
        "resamples": resamples,
        "seed": seed,
        "note": "IID percentile bootstrap; not for clustered, serial or repeated observations. Coverage can be poor for small, discrete or biased samples; a collapsed interval is not proof of zero uncertainty.",
    }


def adjust_pvalues(pvalues, *, method="holm", alpha=0.05):
    p = vector(pvalues, "p-values")
    if np.any((p < 0) | (p > 1)) or not 0 < alpha < 1:
        raise ValueError("Require p-values in [0,1] and 0 < alpha < 1")
    if method not in ("holm", "fdr_bh"):
        raise ValueError("method must be holm or fdr_bh")
    reject, adjusted, _, _ = multipletests(p, alpha=alpha, method=method)
    return pd.DataFrame({"p_value": p, "adjusted_p_value": adjusted, "reject_at_alpha": reject})

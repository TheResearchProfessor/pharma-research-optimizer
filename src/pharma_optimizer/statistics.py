"""Explicit design-aware statistical analyses; no automatic test selection."""

import numpy as np
from scipy import stats

from ._validation import aligned, vector


def describe(values, confidence=0.95):
    a = vector(values, "values", minimum=2)
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    mean, sd = float(np.mean(a)), float(np.std(a, ddof=1))
    half = float(stats.t.ppf((1 + confidence) / 2, len(a) - 1) * sd / np.sqrt(len(a)))
    return {
        "n": len(a),
        "mean": mean,
        "sd": sd,
        "median": float(np.median(a)),
        "mean_ci_low": mean - half,
        "mean_ci_high": mean + half,
        "confidence": confidence,
    }


def normality(values):
    a = vector(values, "values", minimum=3)
    if len(a) > 5000 or np.ptp(a) == 0:
        raise ValueError("Shapiro-Wilk requires varying data and at most 5000 observations here")
    r = stats.shapiro(a)
    return {
        "W": float(r.statistic),
        "p_value": float(r.pvalue),
        "note": "A nonsignificant result does not establish normality; also inspect Q-Q plots and design.",
    }


def compare_two(a, b, *, method, design, assumptions_confirmed=False, confidence=0.95):
    """User must choose method/design and confirm assumptions (see docs/METHODS.md).

    Technical replicates must first be reduced to independent experimental units.
    Pairing is positional and requires identical subject order.
    """
    if not assumptions_confirmed:
        raise ValueError("Review independence/pairing, distribution and variance assumptions first")
    a, b = vector(a, "group a", 3), vector(b, "group b", 3)
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    allowed = {
        "welch": "independent",
        "student": "independent",
        "paired_t": "paired",
        "mann_whitney": "independent",
        "wilcoxon": "paired",
    }
    if method not in allowed or design != allowed[method]:
        raise ValueError("Selected test is incompatible with the experimental design")
    if design == "paired":
        aligned(a, b)
    result = {
        "method": method,
        "design": design,
        "n_a": len(a),
        "n_b": len(b),
        "alternative": "two-sided",
        "confidence": confidence,
    }
    if method in ("welch", "student", "paired_t"):
        if method == "paired_t":
            delta = a - b
            variance = np.var(delta, ddof=1)
            se, df = np.sqrt(variance / len(a)), len(a) - 1
            effect = np.mean(delta) / np.sqrt(variance) if variance > 0 else None
            effect_name = "cohen_dz"
            normality_values = (
                {"differences": normality(delta)} if np.ptp(delta) and len(delta) <= 5000 else {}
            )
        else:
            va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
            pooled = ((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2)
            if method == "welch":
                se = np.sqrt(va / len(a) + vb / len(b))
                denom = (va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1)
                df = se**4 / denom if denom > 0 else 0
            else:
                se, df = np.sqrt(pooled * (1 / len(a) + 1 / len(b))), len(a) + len(b) - 2
            effect = (np.mean(a) - np.mean(b)) / np.sqrt(pooled) if pooled > 0 else None
            effect_name = "cohen_d_pooled_descriptive"
            normality_values = {
                name: normality(v)
                for name, v in (("a", a), ("b", b))
                if np.ptp(v) and len(v) <= 5000
            }
        if se <= 0 or df <= 0:
            raise ValueError("Zero sampling variance; inferential t-test undefined")
        difference = float(np.mean(a) - np.mean(b))
        statistic = difference / se
        critical = stats.t.ppf((1 + confidence) / 2, df)
        result.update(
            {
                "statistic": float(statistic),
                "p_value": float(2 * stats.t.sf(abs(statistic), df)),
                "df": float(df),
                "mean_difference_a_minus_b": difference,
                "ci_low": float(difference - critical * se),
                "ci_high": float(difference + critical * se),
                effect_name: float(effect) if effect is not None else None,
                "normality_diagnostics": normality_values,
            }
        )
    else:
        if method == "wilcoxon" and np.all(a == b):
            raise ValueError("All paired differences are zero")
        test = (
            stats.mannwhitneyu(a, b, alternative="two-sided", method="auto")
            if method == "mann_whitney"
            else stats.wilcoxon(a, b, alternative="two-sided", method="auto")
        )
        result.update(
            {
                "statistic": float(test.statistic),
                "p_value": float(test.pvalue),
                "note": "Rank tests concern distributions/ranks; a median-shift interpretation needs additional assumptions.",
            }
        )
    return result


def one_way(groups, *, method, assumptions_confirmed=False):
    """Independent groups only: classical equal-variance ANOVA or Kruskal-Wallis."""
    if not assumptions_confirmed:
        raise ValueError("Confirm independent experimental units and test assumptions first")
    if len(groups) < 2:
        raise ValueError("At least two independent groups required")
    arrays = [vector(v, str(k), minimum=3) for k, v in groups.items()]
    if any(np.ptp(a) == 0 for a in arrays):
        raise ValueError("Every group must contain variation for these diagnostics")
    if method == "anova":
        r = stats.f_oneway(*arrays)
    elif method == "kruskal":
        r = stats.kruskal(*arrays)
    else:
        raise ValueError("method must be anova or kruskal")
    lev = stats.levene(*arrays, center="median")
    return {
        "method": method,
        "statistic": float(r.statistic),
        "p_value": float(r.pvalue),
        "brown_forsythe_p": float(lev.pvalue),
        "note": "Omnibus test only. Review residuals; pre-specify contrasts or use multiplicity-adjusted post-hoc tests.",
    }


def tukey(groups, *, assumptions_confirmed=False):
    """Tukey HSD for independent, approximately normal, equal-variance groups."""
    if not assumptions_confirmed or len(groups) < 2:
        raise ValueError("Confirm Tukey assumptions and provide at least two groups")
    from statsmodels.stats.multicomp import pairwise_tukeyhsd

    arrays = [vector(v, str(k), minimum=3) for k, v in groups.items()]
    labels = np.concatenate([[str(k)] * len(v) for k, v in zip(groups, arrays)])
    return pairwise_tukeyhsd(np.concatenate(arrays), labels)

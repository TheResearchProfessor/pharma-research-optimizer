"""Explicit study planning and reproducible balanced randomization."""

import math

import numpy as np
import pandas as pd
from statsmodels.stats.power import TTestIndPower, TTestPower

from ._validation import integer


def ttest_sample_size(effect_size, *, design, alpha=0.05, power=0.8, attrition=0.0):
    """Two-sided t-test planning; independent groups use equal sizes/pooled SD.

    Paired effect size uses SD of differences; returns number of pairs. Not
    applicable to cluster/repeated-measures/survival/noninferiority designs.
    """
    if not np.isfinite([effect_size, alpha, power, attrition]).all():
        raise ValueError("Planning inputs must be finite")
    if not 0.001 <= effect_size <= 10 or not 0 < alpha < power < 1 or not 0 <= attrition < 1:
        raise ValueError(
            "Require effect size .001..10, 0 < alpha < power < 1, and attrition in [0,1)"
        )
    if design not in ("independent", "paired"):
        raise ValueError("design must be independent or paired")
    calculator = TTestIndPower() if design == "independent" else TTestPower()
    estimate = float(
        calculator.solve_power(
            effect_size=effect_size, alpha=alpha, power=power, alternative="two-sided"
        )
    )
    if not np.isfinite(estimate) or estimate > 10_000_000:
        raise ValueError("Sample-size solution is unavailable or impractically large")
    n = max(2, math.ceil(estimate))
    achieved = float(calculator.power(effect_size, n, alpha, alternative="two-sided"))
    # Guard against numerical root rounding at the requested boundary.
    while achieved < power:
        n += 1
        achieved = float(calculator.power(effect_size, n, alpha, alternative="two-sided"))
    recruited = math.ceil(n / (1 - attrition))
    return {
        "design": design,
        "effect_size": effect_size,
        "alpha": alpha,
        "target_power": power,
        "analyzable_per_group_or_pairs": n,
        "recruit_per_group_or_pairs": recruited,
        "total_recruitment": recruited * 2 if design == "independent" else recruited,
        "achieved_power_at_analyzable_n": achieved,
        "unit": "independent units per group" if design == "independent" else "complete pairs",
        "note": "Use a justified prespecified effect size; attrition inflation is an expectation, not a guarantee. Technical replicates do not increase independent n.",
    }


def allocate_groups(identifiers, groups, *, strata=None, seed=42):
    """Random assignment balanced within each stratum (group counts differ by <=1).

    Seed is reproducible, not secret. This is not allocation concealment or clinical
    randomization software. Overall totals may differ across small strata.
    """
    ids = list(identifiers)
    groups = list(groups)
    integer(len(ids), "number of identifiers", 2, 100_000)
    integer(len(groups), "number of groups", 2, min(100, len(ids)))
    integer(seed, "seed", 0, 2**32 - 1)
    if any(not isinstance(v, str) or not v.strip() for v in ids + groups):
        raise ValueError("Identifiers and group names must be nonempty strings")
    if len(set(ids)) != len(ids) or len(set(groups)) != len(groups):
        raise ValueError("Identifiers and group names must be unique")
    blocks = ["all"] * len(ids) if strata is None else list(strata)
    if len(blocks) != len(ids) or any(not isinstance(v, str) or not v.strip() for v in blocks):
        raise ValueError("Supply one nonempty string stratum per identifier")
    rng = np.random.default_rng(seed)
    result = pd.DataFrame({"sample_id": ids, "stratum": blocks, "group": ""})
    for block in sorted(set(blocks)):
        idx = np.flatnonzero(result.stratum.to_numpy() == block)
        repeats, remainder = divmod(len(idx), len(groups))
        labels = groups * repeats + rng.permutation(groups)[:remainder].tolist()
        result.loc[idx, "group"] = rng.permutation(labels)
    return result

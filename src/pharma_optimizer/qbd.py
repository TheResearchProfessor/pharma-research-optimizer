"""Traceable risk scoring and exploratory pointwise acceptance screening."""

import numpy as np
import pandas as pd


def fmea(table):
    """RPN=S*O*D for integer scores 1..10. Larger detection means harder to detect.

    RPN is an ordinal prioritization aid; equal products need not imply equal risk.
    Severity must also be reviewed independently. No automatic acceptance cutoff.
    """
    table = pd.DataFrame(table).copy()
    required = ["failure_mode", "severity", "occurrence", "detection"]
    if table.empty or not set(required).issubset(table):
        raise ValueError(f"FMEA requires nonempty columns {required}")
    if table.failure_mode.isna().any() or table.failure_mode.astype(str).str.strip().eq("").any():
        raise ValueError("Every failure mode requires a description")
    scores = table[required[1:]].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or np.any(
        (scores < 1) | (scores > 10) | (scores != np.floor(scores))
    ):
        raise ValueError("FMEA scores must be integers from 1 to 10")
    table["rpn"] = np.prod(scores, axis=1).astype(int)
    return table.sort_values(["rpn", "severity"], ascending=False).reset_index(drop=True)


def screen_points(predictions, limits):
    """Point estimates only: not an approved design space or probability of success."""
    result = pd.DataFrame(predictions).copy()
    if result.empty or not limits:
        raise ValueError("Provide predictions and at least one response limit")
    accepted = np.ones(len(result), dtype=bool)
    for name, pair in limits.items():
        if name not in result:
            raise ValueError(f"Missing response {name}")
        lo, hi = pair
        values = result[name].to_numpy(dtype=float)
        if not np.isfinite([lo, hi]).all() or lo > hi or not np.isfinite(values).all():
            raise ValueError("Finite predictions and ordered limits required")
        result[f"{name}_within_limits"] = (values >= lo) & (values <= hi)
        accepted &= result[f"{name}_within_limits"].to_numpy()
    result["all_within_limits"] = accepted
    return result

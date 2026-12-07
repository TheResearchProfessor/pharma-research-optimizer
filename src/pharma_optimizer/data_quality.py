"""Nondestructive audits for tabular experimental data from any discipline."""

import numpy as np
import pandas as pd


def audit_table(data, *, numeric_columns=(), id_column=None, bounds=None):
    """Report problems without imputing, deleting, reordering or modifying data.

    Row positions are zero-based. IQR flags are exploratory, not exclusion rules.
    Numeric conversion is used only for diagnostics, never written back to input.
    """
    frame = pd.DataFrame(data)
    if frame.empty or frame.columns.duplicated().any():
        raise ValueError("Supply a nonempty table with unique column names")
    if not all(isinstance(c, str) for c in frame):
        raise ValueError("Column names must be strings")
    numeric_columns = list(numeric_columns)
    bounds = dict(bounds or {})
    required = set(numeric_columns) | set(bounds)
    if id_column is not None:
        required.add(id_column)
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(frame.columns))}")
    if not set(bounds).issubset(numeric_columns):
        raise ValueError("Bounded columns must be explicitly selected as numeric")
    report = {
        "rows": len(frame),
        "columns": len(frame.columns),
        "duplicate_row_positions": np.flatnonzero(frame.duplicated(keep=False)).tolist(),
        "missing_by_column": frame.isna().sum().astype(int).to_dict(),
        "numeric": {},
    }
    if id_column is not None:
        ids = frame[id_column]
        report["identifier"] = {
            "column": id_column,
            "missing": int(ids.isna().sum()),
            "duplicate_positions": np.flatnonzero(
                ids.notna() & ids.duplicated(keep=False)
            ).tolist(),
        }
    for column in numeric_columns:
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        invalid = frame[column].notna().to_numpy() & np.isnan(values)
        finite = np.isfinite(values)
        valid = values[finite]
        item = {
            "invalid_numeric_positions": np.flatnonzero(invalid).tolist(),
            "infinite_positions": np.flatnonzero(np.isinf(values)).tolist(),
            "finite_count": len(valid),
            "constant": bool(len(valid) > 0 and np.ptp(valid) == 0),
            "iqr_flag_positions": [],
        }
        if len(valid) >= 4:
            q1, q3 = np.quantile(valid, [0.25, 0.75])
            iqr = q3 - q1
            item["iqr_fences"] = [float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)]
            item["iqr_flag_positions"] = np.flatnonzero(
                finite & ((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr))
            ).tolist()
        if column in bounds:
            lo, hi = bounds[column]
            if not np.isfinite([lo, hi]).all() or lo > hi:
                raise ValueError("Bounds must be finite and ordered")
            item["outside_bounds_positions"] = np.flatnonzero(
                finite & ((values < lo) | (values > hi))
            ).tolist()
        report["numeric"][column] = item
    report["note"] = (
        "Flags require review; no observations were changed or excluded. Declare units and experimental units separately."
    )
    return report

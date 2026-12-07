"""CSV/XLSX import and reproducible, local-only analysis export."""

import hashlib
import json
import platform
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__


def read_table(source, required=()):
    name = getattr(source, "name", str(source))
    suffix = Path(name).suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(source)
    elif suffix == ".xlsx":
        frame = pd.read_excel(source, engine="openpyxl")
    else:
        raise ValueError("Use a CSV or XLSX file")
    if frame.empty or not set(required).issubset(frame.columns):
        raise ValueError(f"Empty table or missing required columns: {list(required)}")
    return frame


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def report_json(analysis, settings, input_bytes=None):
    """Settings and optional raw-file SHA256 are recorded; NaN/Inf become JSON null."""
    dependencies = {}
    for name in ("numpy", "scipy", "pandas", "statsmodels", "matplotlib", "openpyxl"):
        try:
            dependencies[name] = version(name)
        except PackageNotFoundError:
            dependencies[name] = "not installed"
    report = {
        "software": "pharma-research-optimizer",
        "version": __version__,
        "environment": {"python": platform.python_version(), "dependencies": dependencies},
        "created_utc": datetime.now(UTC).isoformat(),
        "settings": settings,
        "input_sha256": hashlib.sha256(input_bytes).hexdigest()
        if input_bytes is not None
        else None,
        "analysis": analysis,
    }
    return json.dumps(_clean(report), indent=2, allow_nan=False)

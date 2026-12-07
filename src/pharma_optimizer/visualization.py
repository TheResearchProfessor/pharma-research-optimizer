"""Matplotlib figures with explicit labels and vector/raster export."""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure


def fit_figure(result, xlabel, ylabel):
    data = result.observations
    xcol = next(c for c in data if c == "x" or c.startswith("time_"))
    order = np.argsort(data[xcol])
    with mpl.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}):
        fig = Figure(figsize=(10, 4), layout="constrained")
        axes = fig.subplots(1, 2)
        axes[0].scatter(data[xcol], data.observed, color="#197c80", label="Observed")
        axes[0].plot(
            data[xcol].iloc[order], data.fitted.iloc[order], color="#a74928", label=result.model
        )
        axes[0].set(xlabel=xlabel, ylabel=ylabel)
        axes[0].legend(frameon=False)
        axes[1].scatter(data.fitted, data.residual, color="#197c80")
        axes[1].axhline(0, color="gray", linestyle="--", linewidth=1)
        axes[1].set(xlabel=f"Fitted {ylabel}", ylabel=f"Residual {ylabel}")
    return fig


def export_figure(figure, path, dpi=600):
    path = Path(path)
    if path.suffix.lower() not in (".png", ".tif", ".tiff", ".svg", ".pdf"):
        raise ValueError("Supported formats: PNG, TIFF, SVG, PDF")
    if dpi < 300:
        raise ValueError("Use at least 300 dpi for publication raster export")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, bbox_inches="tight")

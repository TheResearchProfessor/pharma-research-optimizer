import numpy as np
import pytest

from pharma_optimizer.release import fit_release
from pharma_optimizer.visualization import export_figure, fit_figure


@pytest.mark.parametrize("extension", ["png", "tiff", "svg", "pdf"])
def test_headless_exports(tmp_path, extension):
    t = np.arange(6)
    result = fit_release(t, 0.1 * np.sqrt(t))
    figure = fit_figure(result, "Time (h)", "Released fraction")
    path = tmp_path / f"figure.{extension}"
    export_figure(figure, path, dpi=300)
    assert path.stat().st_size > 1000
    assert figure.axes[0].get_xlabel() == "Time (h)"


def test_large_paired_sample():
    from pharma_optimizer.statistics import compare_two

    rng = np.random.default_rng(12)
    a = rng.normal(size=5001)
    b = a + rng.normal(0.2, 0.5, size=5001)
    result = compare_two(a, b, method="paired_t", design="paired", assumptions_confirmed=True)
    assert np.isfinite(result["p_value"])
    assert result["normality_diagnostics"] == {}

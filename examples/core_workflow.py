"""Run from any directory after installation. Outputs go to analysis-output/."""

from pathlib import Path

import pandas as pd

from pharma_optimizer import optimization, release, rheology
from pharma_optimizer.io import report_json
from pharma_optimizer.visualization import export_figure, fit_figure

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / "analysis-output"
    output.mkdir(exist_ok=True)
    data = pd.read_csv(ROOT / "data/synthetic_formulation.csv")
    x = data[["x1", "x2", "x3"]]
    model = optimization.fit_quadratic(x, data.size_nm)
    model.diagnostics().to_csv(output / "rsm_diagnostics.csv", index=False)
    model.anova().to_csv(output / "rsm_anova.csv", index=False)
    flow = pd.read_csv(ROOT / "data/synthetic_flow.csv")
    flow_fit = rheology.fit_flow(flow.rate_s, flow.stress_pa, "herschel_bulkley")
    data = pd.read_csv(ROOT / "data/synthetic_release.csv")
    fit = release.fit_release(data.time, data.fraction, "higuchi", "h")
    figure = fit_figure(fit, "Time (h)", "Released fraction")
    for extension in ["png", "svg", "pdf", "tiff"]:
        export_figure(figure, output / f"synthetic_release.{extension}")
    report = report_json(
        {"release": fit.parameters, "flow": flow_fit.parameters},
        {"data": "SYNTHETIC", "release_model": "higuchi", "time_unit": "h"},
    )
    (output / "analysis.json").write_text(report, encoding="utf-8")
    print(f"Synthetic workflow completed: {output}")


if __name__ == "__main__":
    main()

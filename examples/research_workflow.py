"""Cross-disciplinary synthetic workflow; writes local reproducibility report."""

from pathlib import Path

from pharma_optimizer.data_quality import audit_table
from pharma_optimizer.inference import bootstrap_interval, correlation
from pharma_optimizer.io import read_table, report_json
from pharma_optimizer.measurement import linear_calibration, propagate_uncertainty
from pharma_optimizer.planning import ttest_sample_size
from pharma_optimizer.units import convert

ROOT = Path(__file__).resolve().parents[1]


def main():
    path = ROOT / "data/synthetic_research.csv"
    frame = read_table(path)
    fit = linear_calibration(
        frame.reference, frame.signal, x_unit="reference-unit", y_unit="signal-unit"
    )
    report = {
        "quality": audit_table(
            frame, numeric_columns=["reference", "signal"], id_column="sample_id"
        ),
        "calibration": fit.summary(),
        "association": correlation(
            frame.reference, frame.signal, method="pearson", assumptions_confirmed=True
        ),
        "mean_measurement": bootstrap_interval(
            frame.measurement, independent_units_confirmed=True, seed=42
        ),
        "planning_example": ttest_sample_size(0.5, design="independent"),
        "uncertainty_example": propagate_uncertainty([1, 1], [[4, 1], [1, 9]]),
        "unit_example": {"one_mg_per_ml_in_g_per_l": convert(1, "mg/mL", "g/L")},
    }
    output = ROOT / "analysis-output/research-report.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(
        report_json(
            report,
            {"data": "SYNTHETIC", "seed": 42, "purpose": "method demonstration"},
            path.read_bytes(),
        ),
        encoding="utf-8",
    )
    print(f"Saved synthetic research report: {output}")


if __name__ == "__main__":
    main()

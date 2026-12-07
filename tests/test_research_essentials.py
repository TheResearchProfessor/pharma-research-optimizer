import json

import numpy as np
import pandas as pd
import pytest

from pharma_optimizer import data_quality as dq
from pharma_optimizer import inference, measurement, planning, units
from pharma_optimizer.cli import main
from pharma_optimizer.io import report_json


def test_data_audit_preserves_input_and_identifies_failures():
    frame = pd.DataFrame(
        {"sample": ["a", "b", "b", None, "e", "f"], "value": [1, 2, "bad", None, np.inf, -1]}
    )
    before = frame.copy(deep=True)
    r = dq.audit_table(
        frame, numeric_columns=["value"], id_column="sample", bounds={"value": (0, 3)}
    )
    pd.testing.assert_frame_equal(frame, before)
    assert r["identifier"]["duplicate_positions"] == [1, 2]
    assert r["missing_by_column"]["value"] == 1
    assert r["numeric"]["value"]["invalid_numeric_positions"] == [2]
    assert r["numeric"]["value"]["infinite_positions"] == [4]
    assert r["numeric"]["value"]["outside_bounds_positions"] == [5]


def test_duplicate_and_iqr_flags():
    r = dq.audit_table({"x": [1, 1, 1, 1, 20]}, numeric_columns=["x"])
    assert r["duplicate_row_positions"] == [0, 1, 2, 3]
    assert r["numeric"]["x"]["iqr_flag_positions"] == [4]
    with pytest.raises(ValueError):
        dq.audit_table({"x": [1]}, bounds={"x": (0, 2)})


@pytest.mark.parametrize(
    "value,source,target,expected",
    [
        (1, "g", "mg", 1000),
        (1, "L", "mL", 1000),
        (1, "mg/mL", "g/L", 1),
        (1, "mg/L", "ug/mL", 1),
        (1, "mol/L", "umol/L", 1e6),
        (0, "degC", "K", 273.15),
        (32, "degF", "degC", 0),
        (1, "bar", "Pa", 1e5),
        (1, "h", "s", 3600),
        (1, "m", "nm", 1e9),
    ],
)
def test_known_unit_conversions(value, source, target, expected):
    assert units.convert(value, source, target) == pytest.approx(expected, rel=1e-12, abs=1e-10)
    assert units.convert(units.convert(value, source, target), target, source) == pytest.approx(
        value, abs=1e-10
    )


def test_temperature_difference_and_dimension_guards():
    assert units.convert(18, "degF", "K", temperature_difference=True) == 10
    for value, source, target in [
        (1, "g", "mol"),
        (-1, "K", "degC"),
        (np.nan, "g", "mg"),
        (1, "mystery", "g"),
    ]:
        with pytest.raises(ValueError):
            units.convert(value, source, target)


@pytest.mark.parametrize("design,expected", [("independent", 64), ("paired", 34)])
def test_power_planning_reference(design, expected):
    r = planning.ttest_sample_size(0.5, design=design, attrition=0.1)
    assert r["analyzable_per_group_or_pairs"] == expected
    assert r["achieved_power_at_analyzable_n"] >= 0.8
    assert r["recruit_per_group_or_pairs"] == int(np.ceil(expected / 0.9))


def test_stratified_randomization_is_balanced_and_reproducible():
    ids = [f"S{i}" for i in range(21)]
    strata = ["batch1"] * 10 + ["batch2"] * 11
    a = planning.allocate_groups(ids, ["A", "B", "C"], strata=strata)
    b = planning.allocate_groups(ids, ["A", "B", "C"], strata=strata)
    pd.testing.assert_frame_equal(a, b)
    assert a.sample_id.tolist() == ids
    counts = a.groupby(["stratum", "group"]).size().unstack(fill_value=0)
    assert ((counts.max(axis=1) - counts.min(axis=1)) <= 1).all()
    with pytest.raises(ValueError):
        planning.allocate_groups(["same", "same"], ["A", "B"])


def test_calibration_known_equation_and_domain_guards():
    x = np.arange(6.0)
    fit = measurement.linear_calibration(x, 2 + 3 * x, x_unit="mg/L", y_unit="mV")
    assert fit.summary()["slope"] == pytest.approx(3)
    assert fit.summary()["intercept"] == pytest.approx(2)
    assert fit.inverse([8]).reference_estimate.iloc[0] == pytest.approx(2)
    assert fit.predict([2])["mean"].iloc[0] == pytest.approx(8)
    with pytest.raises(ValueError, match="outside"):
        fit.inverse([100])
    with pytest.raises(ValueError, match="outside"):
        fit.predict([10])


def test_unstable_calibration_and_covariance():
    fit = measurement.linear_calibration(np.arange(6.0), [1, 3, 2, 2, 3, 1], x_unit="m", y_unit="V")
    with pytest.raises(ValueError, match="unstable"):
        fit.inverse([2])
    r = measurement.propagate_uncertainty([1, 1], [[4, 1], [1, 9]])
    assert r["standard_uncertainty"] == pytest.approx(np.sqrt(15))
    assert measurement.propagate_uncertainty([1, -1], [[4, 4], [4, 4]])["variance"] == 0
    for covariance in [[[1, 2], [2, 1]], [[1, 0], [1, 2]], [[-1e-20, 0], [0, -1e-20]]]:
        with pytest.raises(ValueError):
            measurement.propagate_uncertainty([1, 1], covariance)


def test_general_inference_known_results():
    r = inference.correlation(
        [1, 2, 3, 4], [2, 4, 6, 8], method="pearson", assumptions_confirmed=True
    )
    assert r["coefficient"] == pytest.approx(1)
    np.testing.assert_allclose(
        inference.adjust_pvalues([0.01, 0.04, 0.03, 0.2], method="holm").adjusted_p_value,
        [0.04, 0.09, 0.09, 0.2],
    )
    np.testing.assert_allclose(
        inference.adjust_pvalues([0.01, 0.04, 0.03, 0.2], method="fdr_bh").adjusted_p_value,
        [0.04, 0.16 / 3, 0.16 / 3, 0.2],
    )
    with pytest.raises(ValueError):
        inference.correlation([1, 2, 3], [3, 2, 1], method="pearson")


def test_bootstrap_repeatability_and_independence_gate():
    x = np.arange(1.0, 51.0)
    a = inference.bootstrap_interval(x, independent_units_confirmed=True, resamples=2000)
    b = inference.bootstrap_interval(x, independent_units_confirmed=True, resamples=2000)
    assert a == b
    assert a["ci_low"] < 25.5 < a["ci_high"]
    assert a["estimate"] == 25.5
    with pytest.raises(ValueError):
        inference.bootstrap_interval(x)


def test_provenance_and_audit_cli(tmp_path):
    p = tmp_path / "input.csv"
    pd.DataFrame({"x": [1, 2, 3]}).to_csv(p, index=False)
    out = tmp_path / "report.json"
    main(["audit", str(p), "--numeric", "x", "--output", str(out)])
    report = json.loads(out.read_text())
    assert report["analysis"]["numeric"]["x"]["finite_count"] == 3
    assert report["environment"]["python"]
    assert "numpy" in report["environment"]["dependencies"]
    assert "input_sha256" in json.loads(report_json({}, {}, b"data"))

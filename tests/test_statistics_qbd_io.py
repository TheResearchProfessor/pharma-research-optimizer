import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from pharma_optimizer import qbd
from pharma_optimizer import statistics as s
from pharma_optimizer.cli import main
from pharma_optimizer.io import read_table, report_json

A = np.array([1.2, 2.3, 1.5, 2.8, 3.1, 1.7])
B = np.array([2.0, 2.2, 3.8, 4.1, 2.7, 3.4])


@pytest.mark.parametrize(
    "method,design",
    [
        ("welch", "independent"),
        ("student", "independent"),
        ("paired_t", "paired"),
        ("mann_whitney", "independent"),
        ("wilcoxon", "paired"),
    ],
)
def test_tests_agree_with_reference(method, design):
    r = s.compare_two(A, B, method=method, design=design, assumptions_confirmed=True)
    ref = {
        "welch": lambda: stats.ttest_ind(A, B, equal_var=False),
        "student": lambda: stats.ttest_ind(A, B, equal_var=True),
        "paired_t": lambda: stats.ttest_rel(A, B),
        "mann_whitney": lambda: stats.mannwhitneyu(A, B, alternative="two-sided"),
        "wilcoxon": lambda: stats.wilcoxon(A, B, alternative="two-sided"),
    }[method]()
    assert r["p_value"] == pytest.approx(ref.pvalue)
    assert r["statistic"] == pytest.approx(ref.statistic)
    if method == "welch":
        ci = ref.confidence_interval()
        assert r["ci_low"] == pytest.approx(ci.low)
        assert r["ci_high"] == pytest.approx(ci.high)


def test_stats_guard_and_describe():
    with pytest.raises(ValueError, match="Review"):
        s.compare_two(A, B, method="welch", design="independent")
    with pytest.raises(ValueError, match="incompatible"):
        s.compare_two(A, B, method="paired_t", design="independent", assumptions_confirmed=True)
    with pytest.raises(ValueError, match="variance"):
        s.compare_two(
            [1] * 4, [2] * 4, method="welch", design="independent", assumptions_confirmed=True
        )
    d = s.describe([1, 2, 3, 4, 5])
    assert d["mean"] == 3
    assert d["sd"] == pytest.approx(np.sqrt(2.5))
    assert d["mean_ci_low"] == pytest.approx(3 - stats.t.ppf(0.975, 4) * np.sqrt(0.5))


@pytest.mark.parametrize("method", ["anova", "kruskal"])
def test_omnibus(method):
    groups = {"a": A, "b": B, "c": A + 2}
    r = s.one_way(groups, method=method, assumptions_confirmed=True)
    ref = (stats.f_oneway if method == "anova" else stats.kruskal)(*groups.values())
    assert r["p_value"] == pytest.approx(ref.pvalue)
    assert len(s.tukey(groups, assumptions_confirmed=True).pvalues) == 3


def test_fmea_and_screening():
    r = qbd.fmea(
        {"failure_mode": ["a", "b"], "severity": [5, 10], "occurrence": [4, 1], "detection": [3, 1]}
    )
    assert r.rpn.tolist() == [60, 10]
    for value in [0, 11, 1.5, np.nan]:
        with pytest.raises(ValueError):
            qbd.fmea(
                {"failure_mode": ["a"], "severity": [value], "occurrence": [1], "detection": [1]}
            )
    screened = qbd.screen_points({"size": [90, 120, 150]}, {"size": (100, 150)})
    assert screened.all_within_limits.tolist() == [False, True, True]


def test_import_export_and_cli(tmp_path):
    df = pd.DataFrame({"time": [0, 1, 4, 9, 16], "fraction": [0, 0.1, 0.2, 0.3, 0.4]})
    for ext in ["csv", "xlsx"]:
        path = tmp_path / f"data.{ext}"
        if ext == "csv":
            df.to_csv(path, index=False)
        else:
            df.to_excel(path, index=False)
        pd.testing.assert_frame_equal(read_table(path), df)
    report = json.loads(report_json({"a": np.nan}, {"seed": 42}, b"data"))
    assert report["analysis"]["a"] is None
    assert len(report["input_sha256"]) == 64
    main(["release", str(tmp_path / "data.csv"), "--output", str(tmp_path / "fit.json")])
    assert json.loads((tmp_path / "fit.json").read_text())["analysis"]["parameters"][
        "k"
    ] == pytest.approx(0.1)
    main(["doe", "--output", str(tmp_path / "design.csv")])
    assert len(pd.read_csv(tmp_path / "design.csv")) == 15

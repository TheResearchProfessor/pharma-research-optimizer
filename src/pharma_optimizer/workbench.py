"""Optional Streamlit pages for shared research methods; imported only by the app."""

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from . import data_quality, inference, measurement, planning, units
from .io import read_table, report_json

PAGES = [
    "Data Quality",
    "Unit Converter",
    "Calibration & Uncertainty",
    "Study Planning",
    "General Statistics",
]


def _data(root):
    file = st.file_uploader("CSV or XLSX data", type=["csv", "xlsx"])
    if file is None:
        path = Path(root) / "data/synthetic_research.csv"
        st.info("SYNTHETIC cross-disciplinary example. Replace it with your own measurements.")
        frame, raw = read_table(path), path.read_bytes()
    else:
        raw = file.getvalue()
        frame = read_table(file)
    st.dataframe(frame, hide_index=True)
    return frame, raw


def _report(result, settings, raw=None):
    st.download_button(
        "Download reproducible report",
        report_json(result, settings, raw),
        "research-report.json",
        "application/json",
    )


def render_research(page, root):
    st.header(page)
    if page == "Data Quality":
        data, raw = _data(root)
        numeric = st.multiselect(
            "Columns expected to be numeric",
            list(data),
            default=list(data.select_dtypes(include="number").columns),
        )
        identifier = st.selectbox("Identifier column", ["(none)"] + list(data))
        result = data_quality.audit_table(
            data, numeric_columns=numeric, id_column=None if identifier == "(none)" else identifier
        )
        st.json(result)
        st.caption(
            "Positions are zero-based. Missing values, duplicate rows and IQR flags are not automatic reasons to delete observations."
        )
        _report(
            result,
            {"analysis": "data_quality", "numeric_columns": numeric, "identifier": identifier},
            raw,
        )
    elif page == "Unit Converter":
        dimension = st.selectbox("Physical quantity", sorted({v[0] for v in units.UNITS.values()}))
        available = [name for name, spec in units.UNITS.items() if spec[0] == dimension]
        source = st.selectbox("From unit", available)
        target = st.selectbox("To unit", available, index=min(1, len(available) - 1))
        value = st.number_input("Value", value=1.0, format="%.8f")
        difference = (
            st.checkbox("Temperature difference (rather than absolute temperature)")
            if dimension == "temperature"
            else False
        )
        result = units.convert(value, source, target, temperature_difference=difference)
        st.metric("Converted value", f"{result:.10g} {target}")
        st.caption(
            "Explicit unit list. Molar-to-mass conversion needs molecular weight; Hz-to-rad/s requires a separate 2π calculation."
        )
        _report(
            {"value": result, "unit": target},
            {"input": value, "from": source, "to": target, "temperature_difference": difference},
        )
    elif page == "Calibration & Uncertainty":
        mode = st.selectbox("Measurement method", ["Linear calibration", "Uncertainty propagation"])
        if mode == "Linear calibration":
            data, raw = _data(root)
            columns = list(data.select_dtypes(include="number").columns)
            if len(columns) < 2:
                raise ValueError("Calibration requires two numeric columns")
            xcol = st.selectbox("Reference column", columns)
            ycol = st.selectbox("Measured response column", columns, index=1)
            if xcol == ycol:
                raise ValueError("Select different reference and response columns")
            xunit = st.text_input("Reference unit", "reference-unit")
            yunit = st.text_input("Response unit", "signal-unit")
            fit = measurement.linear_calibration(data[xcol], data[ycol], x_unit=xunit, y_unit=yunit)
            st.json(fit.summary())
            predictions = fit.predict(data[xcol])
            chart = pd.DataFrame(
                {
                    "reference": data[xcol].to_numpy(),
                    "measured": data[ycol].to_numpy(),
                    "fitted": predictions["mean"].to_numpy(),
                }
            )
            st.scatter_chart(chart, x="reference", y=["measured", "fitted"])
            st.dataframe(predictions, hide_index=True)
            signal = st.number_input(
                "Signal to invert (point estimate only)", value=float(np.median(data[ycol]))
            )
            if st.button("Estimate reference value"):
                st.dataframe(fit.inverse([signal]), hide_index=True)
            st.caption(
                "OLS assumes negligible reference error and independent constant-variance signal errors. A high R² does not prove calibration validity."
            )
            _report(
                {"fit": fit.summary(), "predictions": predictions.to_dict("records")},
                {
                    "analysis": "linear_calibration",
                    "x": xcol,
                    "y": ycol,
                    "x_unit": xunit,
                    "y_unit": yunit,
                },
                raw,
            )
        else:
            st.caption(
                "For y=f(x₁,x₂), enter local derivatives and standard uncertainties in compatible units."
            )
            g1 = st.number_input("Derivative ∂y/∂x₁", value=1.0)
            g2 = st.number_input("Derivative ∂y/∂x₂", value=1.0)
            u1 = st.number_input("Standard uncertainty u(x₁)", min_value=0.0, value=0.1)
            u2 = st.number_input("Standard uncertainty u(x₂)", min_value=0.0, value=0.2)
            rho = st.number_input("Input correlation", min_value=-1.0, max_value=1.0, value=0.0)
            cov = [[u1 * u1, rho * u1 * u2], [rho * u1 * u2, u2 * u2]]
            result = measurement.propagate_uncertainty([g1, g2], cov)
            st.json(result)
            st.caption(
                "First-order standard uncertainty, not a 95% confidence interval. Strong nonlinearities may need Monte Carlo propagation."
            )
            _report(result, {"gradient": [g1, g2], "covariance": cov})
    elif page == "Study Planning":
        mode = st.selectbox("Planning method", ["T-test sample size", "Balanced allocation"])
        if mode == "T-test sample size":
            design = st.selectbox("Design", ["independent", "paired"])
            effect = st.number_input(
                "Prespecified standardized effect size", min_value=0.001, max_value=10.0, value=0.5
            )
            alpha = st.number_input("Type-I error α", min_value=0.001, max_value=0.2, value=0.05)
            power = st.number_input("Target power", min_value=0.5, max_value=0.999, value=0.8)
            attrition = st.number_input(
                "Expected attrition fraction", min_value=0.0, max_value=0.9, value=0.1
            )
            result = planning.ttest_sample_size(
                effect, design=design, alpha=alpha, power=power, attrition=attrition
            )
            st.json(result)
            st.caption(
                "Two-sided t-test only. Independent design uses two equal-sized groups and pooled SD; paired design uses SD of differences. Not a universal sample-size calculator."
            )
            _report(result, {"analysis": "ttest_sample_size", "attrition": attrition})
        else:
            count = st.number_input(
                "Number of independent samples", min_value=2, max_value=10000, value=24
            )
            group_count = st.number_input("Number of groups", min_value=2, max_value=20, value=3)
            seed = st.number_input("Allocation seed", min_value=0, max_value=1000000, value=42)
            ids = [f"S{i + 1:04d}" for i in range(count)]
            groups = [f"Group {i + 1}" for i in range(group_count)]
            result = planning.allocate_groups(ids, groups, seed=seed)
            st.dataframe(result, hide_index=True)
            st.download_button(
                "Download allocation CSV", result.to_csv(index=False), "allocation.csv", "text/csv"
            )
            st.caption(
                "Seeded assignment is reproducible, not concealed or blinded. The API additionally supports explicit strata and sample IDs."
            )
            _report(result.to_dict("records"), {"analysis": "balanced_allocation", "seed": seed})
    elif page == "General Statistics":
        mode = st.selectbox(
            "Analysis", ["Correlation", "Bootstrap interval", "Multiple-testing correction"]
        )
        if mode == "Multiple-testing correction":
            values = st.text_input("Comma-separated p-values", "0.01, 0.04, 0.03, 0.2")
            method = st.selectbox("Correction", ["holm", "fdr_bh"])
            alpha = st.number_input(
                "Family threshold α", min_value=0.001, max_value=0.2, value=0.05
            )
            result = inference.adjust_pvalues(
                [float(v.strip()) for v in values.split(",")], method=method, alpha=alpha
            )
            st.dataframe(result, hide_index=True)
            st.caption(
                "Prespecify the complete hypothesis family. Holm controls family-wise error; BH controls FDR under independence or suitable positive dependence."
            )
            _report(result.to_dict("records"), {"method": method, "alpha": alpha})
        else:
            data, raw = _data(root)
            numeric = list(data.select_dtypes(include="number").columns)
            if not numeric:
                raise ValueError("At least one numeric column required")
            default_variable = (
                numeric.index("measurement")
                if mode == "Bootstrap interval" and "measurement" in numeric
                else 0
            )
            xcol = st.selectbox("Variable", numeric, index=default_variable)
            if mode == "Correlation":
                ycol = st.selectbox("Second variable", numeric, index=min(1, len(numeric) - 1))
                method = st.selectbox("Correlation method", ["pearson", "spearman"])
            else:
                statistic = st.selectbox("Statistic", ["mean", "median"])
                resamples = st.number_input(
                    "Bootstrap resamples", min_value=100, max_value=100000, value=5000
                )
                seed = st.number_input("Bootstrap seed", min_value=0, max_value=1000000, value=42)
            confirmed = st.checkbox(
                "I have reviewed independence, experimental units and method assumptions"
            )
            if st.button("Run research analysis"):
                if mode == "Correlation":
                    if xcol == ycol:
                        raise ValueError("Select two different variables")
                    result = inference.correlation(
                        data[xcol], data[ycol], method=method, assumptions_confirmed=confirmed
                    )
                    settings = {"analysis": mode, "method": method, "x": xcol, "y": ycol}
                else:
                    result = inference.bootstrap_interval(
                        data[xcol],
                        statistic=statistic,
                        resamples=resamples,
                        seed=seed,
                        independent_units_confirmed=confirmed,
                    )
                    settings = {
                        "analysis": mode,
                        "column": xcol,
                        "statistic": statistic,
                        "seed": seed,
                        "resamples": resamples,
                    }
                st.json(result)
                _report(result, settings, raw)

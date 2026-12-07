"""Local research dashboard. Run: streamlit run app/streamlit_app.py"""

import io
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

from pharma_optimizer import __version__, doe, optimization, qbd, release, rheology, statistics
from pharma_optimizer.io import read_table, report_json
from pharma_optimizer.visualization import fit_figure
from pharma_optimizer.workbench import PAGES, render_research

ROOT = Path(__file__).resolve().parents[1]
st.set_page_config(
    page_title="Research Essentials · Pharma Research Optimizer", page_icon="🧪", layout="wide"
)
st.title("Research Essentials + Pharmaceutical Research")
st.caption(
    f"Shared scientific methods · v{__version__} · Local analysis · Synthetic examples included"
)
page = st.sidebar.radio(
    "Workspace",
    ["Overview"]
    + PAGES
    + [
        "DoE Laboratory",
        "Formulation Optimizer",
        "QbD Risk Assessment",
        "Rheology Analyzer",
        "Drug Release Kinetics",
        "Statistical Analysis",
    ],
)
st.sidebar.caption(
    "Research software. Confirm methods and experimental assumptions before interpretation."
)


def dataset(filename, required):
    uploaded = st.file_uploader("Upload experimental CSV or XLSX", type=["csv", "xlsx"])
    if uploaded is None:
        st.info("SYNTHETIC demonstration data — replace with your measured data for research.")
        raw = (ROOT / "data" / filename).read_bytes()
        frame = read_table(ROOT / "data" / filename, required)
    else:
        raw = uploaded.getvalue()
        frame = read_table(uploaded, required)
    st.caption("Required columns: " + ", ".join(required))
    st.dataframe(frame, hide_index=True, width="stretch")
    return frame, raw


def download_report(result, settings, raw=None):
    st.download_button(
        "Download analysis JSON",
        report_json(result, settings, raw),
        "analysis.json",
        "application/json",
    )


def display_fit(result, xlabel, ylabel, raw, settings):
    st.subheader("Fit and diagnostics")
    st.json(
        {
            "parameters": result.parameters,
            "parameter_se": result.parameter_se,
            "metrics": result.metrics,
        }
    )
    figure = fit_figure(result, xlabel, ylabel)
    st.pyplot(figure)
    image = io.BytesIO()
    figure.savefig(image, format="png", dpi=300, bbox_inches="tight")
    st.download_button("Download 300 dpi figure", image.getvalue(), "fit.png", "image/png")
    plt.close(figure)
    st.dataframe(result.observations, hide_index=True)
    for note in result.notes:
        st.caption(note)
    download_report(
        {
            "parameters": result.parameters,
            "parameter_se": result.parameter_se,
            "metrics": result.metrics,
            "notes": result.notes,
            "observations": result.observations.to_dict("records"),
        },
        settings,
        raw,
    )


try:
    if page in PAGES:
        render_research(page, ROOT)
    elif page == "Overview":
        st.markdown("""### From experimental design to interpretable results
Choose a workspace in the sidebar. Every analyzer starts with clearly labeled synthetic
data so you can inspect the expected file structure before uploading your measurements.

| Workspace | Working tools |
|---|---|
| Data Quality | Missing values, duplicates, numeric validity and exploratory outlier flags |
| Unit Converter | Explicit compatible units and absolute/difference temperature handling |
| Calibration & Uncertainty | Linear OLS calibration and covariance-based uncertainty propagation |
| Study Planning | Explicit t-test power planning and seeded balanced allocation |
| General Statistics | Pearson/Spearman, bootstrap intervals, Holm/BH multiplicity correction |
| DoE Laboratory | Factorial, half fraction, Box–Behnken, CCD, simplex lattice |
| Formulation Optimizer | Full quadratic regression, ANOVA, residuals, bounded desirability |
| QbD Risk Assessment | FMEA scoring and transparent risk register |
| Rheology Analyzer | Power law, Herschel–Bulkley, Cross, oscillatory properties, LVR, crossovers |
| Drug Release Kinetics | Zero order, first order, Higuchi, early-release Peppas |
| Statistical Analysis | Explicit independent/paired tests, descriptive statistics |

The Python library also provides sampling correction, pointwise QbD screening,
one-way ANOVA, Kruskal–Wallis and Tukey HSD. See `docs/METHODS.md` for assumptions.
""")
        st.warning(
            "Research software with computational tests. It has not undergone independent laboratory or clinical validation."
        )
    elif page == "DoE Laboratory":
        st.header("Design your experiment")
        kind = st.selectbox(
            "Design",
            [
                "Box–Behnken",
                "Central composite",
                "Full factorial",
                "Half fraction",
                "Simplex lattice",
            ],
        )
        k = st.number_input("Number of factors / mixture components", 2, 8, 3)
        centers = st.number_input("Center replicates (BBD / CCD)", 1, 30, 3)
        seed = st.number_input("Randomization seed", 0, 100000, 42)
        alpha = st.selectbox("CCD axial placement", ["face", "rotatable"])
        if kind == "Box–Behnken":
            table = doe.box_behnken(k, centers)
        elif kind == "Central composite":
            table = doe.central_composite(k, centers, alpha)
        elif kind == "Full factorial":
            table = doe.full_factorial(k)
        elif kind == "Half fraction":
            table = doe.half_fraction(k)
            st.warning(
                f"Defining relation I=x1×…×x{k}; resolution {k}. Review aliasing before interpretation."
            )
        else:
            degree = st.number_input("Lattice degree", 1, 10, 2)
            table = doe.simplex_lattice(k, degree)
            st.caption("Mixture fractions sum to 1. Ordinary quadratic RSM is not a mixture model.")
        if kind != "Simplex lattice":
            physical = st.checkbox("Convert coded levels to physical settings")
            if physical:
                bounds = {}
                for c in table:
                    cols = st.columns(3)
                    lo = cols[0].number_input(f"{c}: low", value=0.0)
                    hi = cols[1].number_input(f"{c}: high", value=1.0)
                    cols[2].text_input(f"{c}: unit / factor description", key=f"unit_{c}")
                    bounds[c] = (lo, hi)
                table = doe.decode(table, bounds)
            st.caption(
                "Rotatable CCD axial points can exceed low/high factorial settings. Check physical feasibility."
            )
        table = doe.randomize(table, seed)
        st.dataframe(table, hide_index=True)
        st.download_button(
            "Download design CSV", table.to_csv(index=False), "design.csv", "text/csv"
        )
    elif page == "Formulation Optimizer":
        st.header("Quadratic response surface")
        frame, raw = dataset(
            "synthetic_formulation.csv", ["x1", "x2", "x3", "size_nm", "efficiency_pct"]
        )
        st.caption(
            "x1–x3 are coded factors. Fit on independent runs, including true experimental replicates."
        )
        model_size = optimization.fit_quadratic(frame[["x1", "x2", "x3"]], frame.size_nm)
        model_eff = optimization.fit_quadratic(frame[["x1", "x2", "x3"]], frame.efficiency_pct)
        response = st.selectbox("Inspect response", ["size_nm", "efficiency_pct"])
        model = model_size if response == "size_nm" else model_eff
        st.text(model.fit.summary().as_text())
        st.dataframe(model.anova(), hide_index=True)
        st.dataframe(model.diagnostics(), hide_index=True)
        try:
            st.json({"lack_of_fit": model.lack_of_fit()})
        except ValueError as exc:
            st.caption(str(exc))
        st.subheader("Two-response desirability search")
        cols = st.columns(2)
        size_good = cols[0].number_input("Size: desirable at or below (nm)", value=100.0)
        size_bad = cols[0].number_input("Size: unacceptable at or above (nm)", value=220.0)
        eff_bad = cols[1].number_input("Efficiency: unacceptable at or below (%)", value=50.0)
        eff_good = cols[1].number_input("Efficiency: desirable at or above (%)", value=95.0)
        st.caption(
            "Equal response weights; seed 42. Searches the observed marginal factor box, which may include untested combinations."
        )
        if st.button("Find candidate formulation"):
            models = {"size_nm": model_size, "efficiency_pct": model_eff}
            specs = {
                "size_nm": {"goal": "minimize", "low": size_good, "high": size_bad},
                "efficiency_pct": {"goal": "maximize", "low": eff_bad, "high": eff_good},
            }
            bounds = {c: (float(frame[c].min()), float(frame[c].max())) for c in model.factors}
            result = optimization.optimize(models, specs, bounds)
            st.json(result)
            st.warning(
                "Candidate only. Verify feasibility, prediction intervals and independent confirmation batches."
            )
            download_report(result, {"specifications": specs, "bounds": bounds, "seed": 42}, raw)
    elif page == "QbD Risk Assessment":
        st.header("FMEA risk register")
        frame, raw = dataset(
            "synthetic_fmea.csv", ["failure_mode", "severity", "occurrence", "detection"]
        )
        st.caption(
            "Scores 1–10. Detection=10 means hardest to detect. Edit scores and rationale below."
        )
        edited = st.data_editor(frame, num_rows="dynamic", hide_index=True)
        result = qbd.fmea(edited)
        st.dataframe(result, hide_index=True)
        st.warning(
            "RPN supports prioritization; review severity independently. RPN is not a probability or a validated acceptance threshold."
        )
        st.download_button(
            "Download risk register", result.to_csv(index=False), "fmea.csv", "text/csv"
        )
        download_report(
            result.to_dict("records"),
            {"method": "FMEA", "edited_input": edited.to_dict("records")},
            raw,
        )
    elif page == "Rheology Analyzer":
        st.header("Rheology and hydrogel analysis")
        mode = st.selectbox(
            "Analysis", ["Steady flow", "Oscillatory", "Amplitude sweep", "Temperature crossover"]
        )
        if mode == "Steady flow":
            frame, raw = dataset("synthetic_flow.csv", ["rate_s", "stress_pa", "viscosity_pa_s"])
            model = st.selectbox("Flow model", ["power_law", "herschel_bulkley", "cross"])
            col = "viscosity_pa_s" if model == "cross" else "stress_pa"
            fit = rheology.fit_flow(frame.rate_s, frame[col], model)
            display_fit(
                fit,
                "Shear rate (s⁻¹)",
                "Viscosity (Pa·s)" if model == "cross" else "Stress (Pa)",
                raw,
                {"model": model, "response": col},
            )
        elif mode == "Oscillatory":
            frame, raw = dataset(
                "synthetic_oscillatory.csv", ["omega_rad_s", "storage_pa", "loss_pa"]
            )
            result = rheology.oscillatory(frame.omega_rad_s, frame.storage_pa, frame.loss_pa)
            st.caption("Angular frequency ω in rad/s; convert frequency f in Hz using ω=2πf.")
            st.dataframe(result, hide_index=True)
            download_report(result.to_dict("records"), {"analysis": mode}, raw)
        elif mode == "Amplitude sweep":
            frame, raw = dataset("synthetic_amplitude.csv", ["strain_pct", "storage_pa"])
            tolerance = st.number_input("Relative plateau tolerance", 0.01, 0.30, 0.05)
            result = rheology.lvr_limit(frame.strain_pct, frame.storage_pa, tolerance=tolerance)
            st.json(result)
            st.caption(
                "Strain output is in percent. Initial three points must belong to an established low-strain plateau."
            )
            download_report(
                result, {"analysis": mode, "tolerance": tolerance, "baseline_points": 3}, raw
            )
        else:
            frame, raw = dataset(
                "synthetic_temperature.csv", ["temperature_c", "storage_pa", "loss_pa"]
            )
            result = rheology.crossover_points(frame.temperature_c, frame.storage_pa, frame.loss_pa)
            st.json({"crossovers_c": result})
            st.caption(
                "Operational G′=G″ crossings at the measurement frequency; not a universal gelation temperature."
            )
            download_report({"crossovers_c": result}, {"analysis": mode}, raw)
    elif page == "Drug Release Kinetics":
        st.header("Drug release kinetics")
        frame, raw = dataset("synthetic_release.csv", ["time", "fraction"])
        unit = st.selectbox("Time unit in the input", ["h", "min", "s", "day"])
        model = st.selectbox("Release model", ["higuchi", "zero_order", "first_order", "peppas"])
        st.caption(
            "Input is fraction 0–1 relative to known releasable amount. Correct for sampling before fitting."
        )
        fit = release.fit_release(frame.time, frame.fraction, model, unit)
        display_fit(
            fit, f"Time ({unit})", "Released fraction", raw, {"model": model, "time_unit": unit}
        )
    elif page == "Statistical Analysis":
        st.header("Explicit two-group analysis")
        frame, raw = dataset("synthetic_groups.csv", ["a", "b"])
        design = st.selectbox("Experimental design", ["independent", "paired"])
        choices = (
            ["welch", "student", "mann_whitney"]
            if design == "independent"
            else ["paired_t", "wilcoxon"]
        )
        method = st.selectbox("Test (chosen by researcher)", choices)
        st.json({"a": statistics.describe(frame.a), "b": statistics.describe(frame.b)})
        st.markdown("""Use one value per independent experimental unit. For paired data, rows must
match subjects. Review Q–Q plots and outliers; Student's t requires equal variances,
paired t requires approximately normal differences, and Wilcoxon assumes symmetric
paired differences. A nonsignificant normality test does not prove the assumption.""")
        confirmed = st.checkbox(
            "I have reviewed experimental units, pairing and this test's assumptions"
        )
        if st.button("Run selected test"):
            result = statistics.compare_two(
                frame.a, frame.b, method=method, design=design, assumptions_confirmed=confirmed
            )
            st.json(result)
            download_report(
                result,
                {"method": method, "design": design, "assumptions_confirmed": confirmed},
                raw,
            )
except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
    st.error(f"Analysis could not run: {exc}")
    st.caption(
        "Review input columns, units, missing values and experimental design. No rows were silently removed."
    )

# Architecture and development roadmap

## Shared research layer — implemented in v0.2.0

Data quality, explicit unit conversion, linear calibration, first-order uncertainty,
t-test power planning, balanced/stratified allocation, correlation, bootstrap intervals,
multiplicity correction and environment-aware reports are now available. Five additional
dashboard pages and notebooks make these methods accessible beyond pharmaceutics.
See [Research Essentials](RESEARCH_ESSENTIALS.md) for applicability and limitations.
Future extensions should be driven by concrete datasets and domain validation, not
by a promise to implement every scientific field.

## Phase 1 — implemented core, v0.1.0

`src/pharma_optimizer/` is the installable library. `app/` contains the Streamlit
workbench; both the UI and CLI call the same numerical functions. `tests/` tests
equations, validation, reference agreement and dashboard interactions. `data/`
and `examples/` provide seeded synthetic workflows. `notebooks/` has one worked
example for each of the six core modules. `templates/` holds editable QbD records.

| Module | Implemented |
|---|---|
| DoE | 2–5-level full factorial; regular half fraction; 3/4-factor BBD; face/rotatable CCD; simplex lattice; decoding; randomized run order |
| Optimization | Full quadratic OLS; confidence/prediction intervals; overall regression ANOVA; leverage/Cook's distance; pure-error lack-of-fit; bounded weighted desirability |
| QbD | FMEA; exploratory pointwise response-limit screening; QTPP/CQA/CMA/CPP/control strategy templates |
| Rheology | Power law/HB stress fits; Cross viscosity fit; oscillatory quantities; plateau-based LVR marker; all interpolated crossovers; signed hysteresis area |
| Release | Four zero-initial-release models; early-release Peppas filtering; equal-volume replacement correction; residuals and AIC/AICc |
| Statistics | Descriptive t intervals; Shapiro–Wilk; explicit Student/Welch/paired t/Mann–Whitney/Wilcoxon; classical one-way ANOVA/Kruskal–Wallis; Tukey HSD |
| Infrastructure | CSV/XLSX imports; CLI; JSON reports with input hashes; PNG/TIFF/SVG/PDF export; GitHub Actions; installable wheel |

## Phase 2 — planned, not implemented

Nanocarrier mass-balance tools; qPCR and ELISA; noncompartmental PK with auditable
terminal-phase selection; repeated-measures/mixed models; two-way ANOVA; more
post-hoc methods; response surface plots; bootstrap uncertainty and robustness
assessment; mixture-specific regression; f2 comparisons with eligibility checks.

## Phase 3 — planned, not implemented

Group-aware ML pipelines and held-out evaluation; RDKit descriptors; docking
workflow provenance; animal-study allocation and power tools; DOI metadata utilities.
No empty modules stand in for these features. Each addition needs a method note,
reference dataset, failure-case tests and an executable example before release.

## Acceptance standard

Install on supported Python; recover known numerical parameters; agree with
reference calculations; reject malformed data; execute notebooks and dashboard
tests; record limitations. Computational verification is not independent scientific
validation or regulatory qualification.

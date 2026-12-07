# Local computational verification — 2026-12-07

## Environment

Windows x86-64, CPython 3.12.8. Core resolved dependencies: NumPy 2.5.5,
SciPy 1.18.1, pandas 2.3.3, statsmodels 0.14.6, Matplotlib 3.11.2,
OpenPyXL 3.1.5, Streamlit 1.68.0, pytest 8.4.2.
Exact installed dependency versions are recorded in
`requirements-lock-windows-py312.txt` (Windows/Python 3.12 snapshot).

## Results

| Check | Observed result |
|---|---|
| Unit/integration/dashboard suite | 67 passed, no warnings; 40.91 seconds |
| Library statement coverage | 91% (498/545 statements) |
| Six notebook examples | All executed successfully in Python kernels |
| End-to-end example | RSM tables, fit report and PNG/TIFF/SVG/PDF written successfully |
| Streamlit server | Health endpoint returned `ok`; root HTML returned HTTP 200 |
| Wheel/source distribution | Both built successfully |
| Wheel installation | Installed into separate target; import path checked and known release calculation recovered k=0.1 |
| Lint/format | Ruff checks and formatting passed |

Tests verify analytical parameter recovery for power law, HB, Cross and all four
release models; design balance and fraction aliasing; full quadratic prediction;
known single/multi-response optima; pure-error lack-of-fit prerequisites; oscillatory
units; sampling mass balance; statistical agreement with SciPy; invalid input
rejection; CSV/XLSX round trips; CLI reports; image export; and dashboard actions.

The paired-large-sample regression test checks that optional Shapiro diagnostics
do not prevent valid t-test calculations above the diagnostic's sample limit.
Coverage is statement coverage of the library, not a proof of scientific correctness.

## Reproduction

From the project directory after installing development dependencies:

```text
python -m pytest --cov=pharma_optimizer --cov-report=term-missing
python -m ruff check .
python -m ruff format --check .
python scripts/execute_notebooks.py
python examples/core_workflow.py
python -m build
```

In the local restricted workspace, pytest's temporary directory and Jupyter's
configuration/runtime directories were redirected into `work/`. A temporary
dashboard server was stopped after the HTTP check. No service was published.
The wheel smoke test used an isolated package target but shared the tested dependency
environment; this is not a separate clean-machine or cross-platform qualification.

## Limits

No independent experimental dataset, interlaboratory comparison, clinical use,
regulatory qualification or hosted GitHub Actions run is claimed. Windows with
Python 3.12 was exercised locally; the configured Linux/Python 3.11/3.13 matrix
must still run after publication. The broader roadmap is not implemented in v0.1.0.

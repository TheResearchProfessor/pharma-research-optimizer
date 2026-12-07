# Contributing

Use Python 3.11–3.13. Create a virtual environment, then install `pip install -e ".[app,dev]"`.
Run `ruff check .`, `ruff format --check .`, `pytest`, and
`python scripts/execute_notebooks.py` before proposing changes.

For a scientific feature, include an equation, units, assumptions, traceable
references, analytical or independently calculated test values, invalid-input
tests, and a synthetic example notebook. Do not silently remove observations,
invent references or imply experimental validation from a simulated test.
Preserve input provenance and random seeds. Use optional dependencies for heavy
future modules. Describe behavior changes and limitations in CHANGELOG.md.

Avoid committing private research data or credentials. Open issues with a minimal
synthetic reproduction, software versions and the expected scientific behavior.

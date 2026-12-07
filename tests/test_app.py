from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.mark.parametrize(
    "page",
    [
        "Overview",
        "DoE Laboratory",
        "Formulation Optimizer",
        "QbD Risk Assessment",
        "Rheology Analyzer",
        "Drug Release Kinetics",
        "Statistical Analysis",
    ],
)
def test_dashboard_pages(page):
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception
    assert not app.error


def test_statistical_assumption_gate():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Statistical Analysis").run()
    app.button[0].click().run()
    assert len(app.error) == 1
    app.checkbox[0].check().run()
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert len(app.json) == 2


@pytest.mark.parametrize("mode", ["Oscillatory", "Amplitude sweep", "Temperature crossover"])
def test_rheology_modes(mode):
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Rheology Analyzer").run()
    app.selectbox[0].set_value(mode).run()
    assert not app.exception
    assert not app.error


def test_optimizer_action():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Formulation Optimizer").run()
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert len(app.json) == 2

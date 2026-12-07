from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from pharma_optimizer.workbench import PAGES

APP = Path(__file__).resolve().parents[1] / "app/streamlit_app.py"


@pytest.mark.parametrize("page", PAGES)
def test_research_pages(page):
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception
    assert not app.error


@pytest.mark.parametrize(
    "page,mode",
    [
        ("Calibration & Uncertainty", "Uncertainty propagation"),
        ("Study Planning", "Balanced allocation"),
        ("General Statistics", "Multiple-testing correction"),
    ],
)
def test_alternative_modes(page, mode):
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.sidebar.radio[0].set_value(page).run()
    app.selectbox[0].set_value(mode).run()
    assert not app.exception
    assert not app.error


@pytest.mark.parametrize("mode", ["Correlation", "Bootstrap interval"])
def test_research_assumption_gate(mode):
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    app.sidebar.radio[0].set_value("General Statistics").run()
    app.selectbox[0].set_value(mode).run()
    app.button[0].click().run()
    assert app.error
    app.checkbox[0].check().run()
    app.button[0].click().run()
    assert not app.exception
    assert not app.error

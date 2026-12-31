"""Runs the Streamlit app without a browser and checks that it works."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def app():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    return at


def pick(at, label):
    return next(w for w in list(at.selectbox) + list(at.number_input) if w.label.startswith(label))


def test_shows_an_estimate(app):
    assert app.metric[0].label == "Estimated fair price"
    assert app.metric[0].value.startswith("PKR ")


def test_deal_checker(app):
    pick(app, "Asking price").set_value(100_000).run()
    assert "Below the likely range" in app.success[0].value
    pick(app, "Asking price").set_value(150_000_000).run()
    assert "Above the likely range" in app.error[0].value
    assert not app.exception


def test_every_brand_works(app):
    for make in pick(app, "Make").options:
        pick(app, "Make").select(make).run()
        assert not app.exception, make


def test_market_explorer_filter(app):
    pick(app, "Brand").select("Honda").run()
    pick(app, "Car model").select("Honda Civic").run()
    assert not app.exception

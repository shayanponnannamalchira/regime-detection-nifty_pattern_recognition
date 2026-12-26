"""The dashboard must run with only app/requirements.txt installed. Skipped when Streamlit is missing."""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"


@pytest.fixture
def app():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    return at


def pick(at, label, value):
    next(s for s in at.selectbox if s.label == label).set_value(value)


def test_every_model_and_cost_setting_renders(app):
    for method in ("GMM", "KMeans", "AE", "VolQ"):
        pick(app, "Model", method)
        assert not app.run().exception
    for cost in ("gross", "futures_slip5", "cash_delivery"):
        pick(app, "Trading costs", cost)
        pick(app, "When the trade happens", 1)
        assert not app.run().exception


def test_empty_selections_and_toggle(app):
    app.multiselect[0].set_value([])
    app.toggle[0].set_value(True)
    app.run()
    assert not app.exception
    assert any("at least one strategy" in i.value for i in app.info)


def test_filter_matches_hand_calculation():
    spec = importlib.util.spec_from_file_location("dashboard", APP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # 90% calm, then two rough days: prior 0.135, posterior 0.081 / 0.1675, and 0.838 after the second
    assert mod.filter_belief([True, True], 0.95, 0.90) == pytest.approx([0.4836, 0.8373], abs=2e-3)

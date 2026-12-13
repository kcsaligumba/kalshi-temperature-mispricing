"""The app must reproduce the test-evaluation numbers exactly."""

import numpy as np
import pandas as pd
import pytest

from src.app import App, _label, edges_and_flags, render
from src.config import path

PREDS = path("processed") / "preds_test.parquet"
pytestmark = pytest.mark.skipif(not PREDS.exists(), reason="run the pipeline and scripts/evaluate_test.py first")


@pytest.fixture(scope="module")
def app():
    return App.load()


def test_labels():
    assert _label(np.nan, 43) == "<= 43°F" and _label(52, np.nan) == ">= 52°F" and _label(44, 45) == "44-45°F"


def test_flags_follow_threshold():
    q, bid, ask = np.array([0.6, 0.1, 0.5]), np.array([0.40, 0.30, 0.00]), np.array([0.45, 0.33, 0.01])
    ey, en, flag = edges_and_flags(q, bid, ask, tau=0.05)
    assert list(flag) == ["BUY YES", "BUY NO", "BUY YES"]
    assert np.isnan(en[2])                                         # no bid: NO side not tradable
    assert list(edges_and_flags(q, bid, ask, tau=0.5)[2]) == ["", "", ""]


def test_one_test_day_matches_evaluation(app):
    s9 = pd.read_parquet(PREDS)
    for snap in ["10:00", "13:00"]:
        out, s = app.table("CHI", "2026-12-01", snap)
        ref = s9[(s9["city"] == "CHI") & (s9["date"].astype(str) == "2026-12-01") & (s9["snapshot"] == snap)]
        m = out.merge(ref, on="ticker")
        assert len(m) == 6
        assert np.allclose(m["model"], m["p_P3"], atol=1e-9)
        assert np.allclose(m["forecast_only_P2"], m["p_P2"], atol=1e-9)
        assert np.allclose(m["market"], m["p_market"], atol=1e-12)
        assert out["model"].sum() == pytest.approx(1.0)
        assert out["won"].sum() == 1 and not s["in_sample"]
        assert "CHI 2026-12-01" in render(out, s)


def test_scan_matches_betting_simulation(app):
    bt = pd.read_csv(path("results") / "betting_test.csv").set_index("strategy")
    f = app.scan("test", "10:00", "P3", tau=0.0)
    ref = bt.loc["P3 market stack, tau = 0 (not the frozen rule)"]
    assert len(f) == ref["n_bets"]
    assert f["profit"].sum() == pytest.approx(ref["pnl"], abs=1e-6)
    assert app.scan("test", "10:00", "P3").empty                 # frozen tau: no flags, as in the test evaluation


def test_training_days_marked_in_sample(app):
    _, s = app.table("NYC", "2025-07-04")
    assert s["in_sample"]

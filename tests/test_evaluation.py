"""Fees, betting simulation, paired cluster bootstrap, frozen model rebuild."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation.betting import favourite_bets, longshot_no_bets, simulate, summarise, taker_fee
from src.evaluation.bootstrap import paired_diff, resample_means
from src.models.proposed import FrozenModel


def test_taker_fee():
    assert taker_fee(0.5) == pytest.approx(0.0175)                    # 0.07 * 0.25
    assert taker_fee(0.5, round_to=0.01) == pytest.approx(0.02)       # old round-up-to-the-cent rule
    assert taker_fee(0.01) == pytest.approx(0.0007)                   # 0.000693 rounded up
    assert taker_fee(0.0) == 0 and taker_fee(1.0) == 0


def _event():
    return pd.DataFrame({
        "city": "NYC", "date": "2026-11-20", "snapshot": "10:00", "event_ticker": "E",
        "ticker": list("abcdef"), "y": [0, 0, 1, 0, 0, 0],
        "bid": [0.01, 0.10, 0.40, 0.30, 0.05, 0.00], "ask": [0.02, 0.12, 0.42, 0.33, 0.07, 0.01],
        "market_prob": [0.015, 0.11, 0.41, 0.315, 0.06, 0.005],
        "p": [0.0, 0.05, 0.70, 0.10, 0.10, 0.05]})


def test_simulate_sides_prices_and_profit():
    bets = simulate(_event(), "p", tau=0.02).set_index("ticker")
    assert bets.loc["c", "side"] == "YES" and bets.loc["c", "price"] == 0.42
    assert bets.loc["c", "profit"] == pytest.approx(1 - 0.42 - taker_fee(0.42))
    assert bets.loc["d", "side"] == "NO" and bets.loc["d", "price"] == pytest.approx(0.70)
    assert bets.loc["d", "profit"] == pytest.approx(1 - 0.70 - taker_fee(0.70))
    assert "f" not in bets.index or bets.loc["f", "side"] == "YES"     # bid 0: NO side not tradable
    assert bets.index.is_unique                                       # never both sides of one bracket
    assert simulate(_event(), "p", tau=0.9).empty


def test_favourite_and_longshot_strategies():
    fav = favourite_bets(_event())
    assert list(fav["ticker"]) == ["c"] and fav["won"].iloc[0] == 1
    ls = longshot_no_bets(_event())
    assert set(ls["ticker"]) == {"a"}                                 # f is < 5% but has no bid
    assert ls["price"].iloc[0] == pytest.approx(0.99)


def test_summarise_totals():
    s = summarise(simulate(_event(), "p", tau=0.02), n_boot=200)
    assert s["n_bets"] >= 2 and s["pnl_ci_low"] <= s["pnl"] <= s["pnl_ci_high"]


def _scored(n_days=60, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_days):
        for city in ["NYC", "CHI"]:
            y = np.zeros(6)
            y[rng.integers(6)] = 1
            a = np.clip(y * 0.6 + rng.uniform(0, 0.2, 6), 0, 1)
            rows.append(pd.DataFrame({"city": city, "date": d, "y": y, "a": a, "b": a + 0.05}))
    return pd.concat(rows, ignore_index=True)


def test_bootstrap_reproducible_and_paired():
    df = _scored()
    r1 = paired_diff(df, "a", "b", n_boot=500, seed=7)
    r2 = paired_diff(df, "a", "b", n_boot=500, seed=7)
    assert r1 == r2
    assert r1["ci_low"] <= r1["diff"] <= r1["ci_high"]
    same = paired_diff(df, "a", "a", n_boot=200)
    assert same["diff"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0 and not same["significant"]
    assert r1["n_clusters"] == 120 and paired_diff(df, "a", "b", cluster=("date",), n_boot=50)["n_clusters"] == 60


def test_resample_means_constant_clusters():
    sums, counts = np.array([[2.0], [4.0]]), np.array([2.0, 4.0])     # every row equals 1
    assert np.allclose(resample_means(sums, counts, n_boot=50), 1.0)


def test_frozen_model_rebuild_sums_to_one(make_day, make_brackets):
    day = make_day(80)
    br = make_brackets(day)
    cfg = {"chosen_variant": "P3", "lightgbm_params": {"learning_rate": 0.1}, "k_folds": 4, "min_sigma": 0.75,
           "distribution": {"dist": "t", "df": 6.0}, "floor_margin": 0.0, "use_obs": True,
           "use_market_features": False}
    out = FrozenModel(cfg).fit(day, br).predict(day.head(20), br[br["event_ticker"].isin(day.head(20)["event_ticker"])])
    g = (out["event_ticker"] + out["snapshot"]).to_numpy()
    for col in ["p_P1", "p_P2", "p_P3"]:
        assert np.allclose(out[col].groupby(g).sum(), 1.0)

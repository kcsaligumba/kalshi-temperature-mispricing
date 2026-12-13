"""Error model, truncation, stacker, and the frozen config."""

import numpy as np
import pandas as pd
import pytest
import yaml

from src.config import path
from src.models.error_model import (ErrorModel, MarketStacker, attach_dist, bracket_model_probs,
                                    time_folds)


@pytest.fixture(scope="module")
def fitted(make_day):
    day = make_day()
    return day, ErrorModel(params={"learning_rate": 0.1}, k_folds=4).fit(day)


def test_time_folds_are_ordered_disjoint_and_keep_days_together():
    dates = np.repeat(pd.date_range("2025-01-01", periods=50).date, 2)       # two snapshots per day
    folds = time_folds(dates, k=5)
    seen = np.concatenate([ho for _, ho in folds])
    assert sorted(seen) == list(range(len(dates)))                         # each row held out once
    prev_max = None
    for tr, ho in folds:
        assert not set(tr) & set(ho)
        held = pd.to_datetime(pd.Series(dates[ho]))
        assert not set(held) & set(pd.to_datetime(pd.Series(dates[tr])))   # a day is never split
        if prev_max is not None:
            assert held.min() > prev_max                                   # contiguous, in order
        prev_max = held.max()


def test_error_model_learns_bias_and_calibrated_spread(fitted):
    day, m = fitted
    assert abs(m.oof["mu"].mean() - 1.5) < 0.7
    z = (day["target_error"] - m.oof["mu"]) / m.oof["sigma"]
    assert 0.8 < np.sqrt((z ** 2).mean()) < 1.25
    assert (m.predict_dist(day)["sigma"] >= m.min_sigma).all()


@pytest.mark.parametrize("dist,margin", [("normal", None), ("t", None), ("normal", 0.0), ("t", 1.0)])
def test_bracket_probs_sum_to_one(fitted, make_brackets, dist, margin):
    day, m = fitted
    br = attach_dist(make_brackets(day.head(40)), m.predict_dist(day), day)
    p = bracket_model_probs(br, dist, 6.0, floor_margin=margin)
    assert ((p >= 0) & (p <= 1)).all()
    s = pd.Series(p).groupby((br["event_ticker"] + br["snapshot"]).to_numpy()).sum()
    assert np.allclose(s, 1.0)


def test_truncation_zeroes_brackets_below_observed_max(fitted, make_brackets):
    day, m = fitted
    br = attach_dist(make_brackets(day.head(40)), m.predict_dist(day), day)
    p = bracket_model_probs(br, "normal", floor_margin=0.0)
    impossible = br["hi"] + 0.5 <= br["obs_max_so_far"] - 0.5      # whole bracket below the floor edge
    assert impossible.any()
    assert np.allclose(p[impossible.to_numpy()], 0.0, atol=1e-9)


def test_stacker_sums_to_one_and_uses_both_inputs(fitted, make_brackets):
    day, m = fitted
    br = attach_dist(make_brackets(day), m.predict_dist(day), day)
    br["p_P2"] = bracket_model_probs(br, "normal", floor_margin=0.0)
    st = MarketStacker().fit(br, "p_P2")
    p = st.predict(br)
    assert np.allclose(pd.Series(p).groupby((br["event_ticker"] + br["snapshot"]).to_numpy()).sum(), 1.0)
    assert st.weights()["w_model"] > 0                  # constant market here, so the model must carry it


def test_final_config_frozen():
    f = path("results") / "final_config.yaml"
    if not f.exists():
        pytest.skip("run scripts/train_model.py first")
    cfg = yaml.safe_load(f.read_text())
    for key in ["frozen_at_utc", "chosen_variant", "lightgbm_params", "distribution", "val_brier_10"]:
        assert key in cfg
    assert cfg["chosen_variant"] in cfg["val_brier_10"]

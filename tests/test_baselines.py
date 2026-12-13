"""Tests: bracket probabilities, scoring rules, and the baselines.

    python -m pytest tests/test_baselines.py -v
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.config import path
from src.evaluation.metrics import brier, log_loss, reliability, rps
from src.models.distributions import bracket_probs, normalise_by_event

LO = pd.array([None, 41, 43, 45, 47, 49], dtype="Int64")
HI = pd.array([40, 42, 44, 46, 48, None], dtype="Int64")

# ---------------------------------------------------------------- distributions


def test_bracket_probs_sum_to_one_and_match_normal():
    p = bracket_probs(LO, HI, loc=45.8, scale=2.1)
    assert p.sum() == pytest.approx(1.0)
    assert p[3] == pytest.approx(stats.norm.cdf(0.7 / 2.1) - stats.norm.cdf(-1.3 / 2.1))


def test_student_t_has_heavier_tails():
    n = bracket_probs(LO, HI, 45.0, 2.0)
    t = bracket_probs(LO, HI, 45.0, 2.0, dist="t", df=3)
    assert t[0] > n[0] and t[-1] > n[-1] and t.sum() == pytest.approx(1.0)


def test_truncation_at_observed_floor():
    p = bracket_probs(LO, HI, 44.0, 2.0, floor=45.0)      # 45 already observed
    assert p.sum() == pytest.approx(1.0)
    assert np.allclose(p[:3], 0.0)                          # brackets entirely below 45 are impossible


def test_normalise_by_event():
    p = normalise_by_event(np.array([1.0, 3.0, 2.0, 2.0]), ["a", "a", "b", "b"])
    assert np.allclose(p, [0.25, 0.75, 0.5, 0.5])


# ---------------------------------------------------------------- metrics

def _event(p, winner=2, ev="E"):
    return pd.DataFrame({"event_ticker": ev, "snapshot": "10:00", "centre": np.arange(len(p)),
                         "p": p, "y": [int(i == winner) for i in range(len(p))]})


def test_perfect_and_uniform_scores():
    perfect = _event([0, 0, 1, 0])
    assert brier(perfect, "p") == 0 and rps(perfect, "p") == 0
    assert log_loss(perfect, "p") == pytest.approx(0, abs=1e-9)
    uniform = _event([0.25] * 4)
    assert brier(uniform, "p") == pytest.approx((3 * 0.25 ** 2 + 0.75 ** 2) / 4)
    assert log_loss(uniform, "p") == pytest.approx(np.log(4))


def test_rps_rewards_near_misses():
    near = _event([0, 1, 0, 0, 0], winner=2)
    far = _event([1, 0, 0, 0, 0], winner=2)
    assert brier(near, "p") == brier(far, "p")             # Brier can't tell them apart
    assert rps(near, "p") < rps(far, "p")                  # RPS can


def test_reliability_bins():
    df = pd.DataFrame({"p": [0.1, 0.1, 0.9, 0.9], "y": [0, 1, 1, 1]})
    r = reliability(df, "p", bins=(0, 0.5, 1.0001))
    assert list(r["freq_yes"]) == [0.5, 1.0]


# ---------------------------------------------------------------- data tests

PREDS = path("processed") / "preds_baselines_val.parquet"
needs_data = pytest.mark.skipif(not PREDS.exists(), reason="run scripts/train_baselines.py first")


@needs_data
def test_predictions_are_distributions():
    v = pd.read_parquet(PREDS)
    for col in ["p_market", "p_naive", "p_logit"]:
        s = v.groupby(["event_ticker", "snapshot"])[col].sum()
        assert np.allclose(s, 1.0), col
        assert v[col].between(0, 1).all()


@needs_data
def test_no_leakage_alarm():
    """The market is hard to beat. A forecast-only baseline scoring far better than the market
    would point to leakage; the logistic model (which sees the price) should be close to it."""
    v = pd.read_parquet(PREDS)
    m, n, lg = brier(v, "p_market"), brier(v, "p_naive"), brier(v, "p_logit")
    assert n > 0.8 * m
    assert abs(lg - m) < 0.02

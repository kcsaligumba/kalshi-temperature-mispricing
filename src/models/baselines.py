"""Baselines. Each `predict_*` returns one probability per bracket row; within every
(event, snapshot) the probabilities sum to 1.

M   market: the de-vigged market price. This is the bar the project has to beat.
B1  naive forecast: high ~ Normal(NBM forecast + city bias, city sigma), with bias and sigma
    estimated from the training residuals. No observations, no market. A physical baseline.
B2  logistic regression (the proposal's baseline): one row per bracket, predicting whether it wins
    from the market price, where the bracket sits relative to the forecast, and the time left.
    Regularisation strength C is chosen on validation. Outputs are renormalised per event.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..columns import PRIMARY_FC as FC
from ..columns import event_groups
from .distributions import bracket_probs, normalise_by_event


# ---------------------------------------------------------------- M: market

def predict_market(df: pd.DataFrame) -> np.ndarray:
    return df["market_prob"].to_numpy(dtype=float)


# ---------------------------------------------------------------- B1: naive forecast

@dataclass
class NaiveForecast:
    bias: pd.Series = None     # per city: mean of (official high - NBM)
    sigma: pd.Series = None    # per city: std of the same

    def fit(self, day_train: pd.DataFrame) -> "NaiveForecast":
        d = day_train.drop_duplicates(["city", "date"])          # one row per day (both snapshots share the target)
        self.bias = d.groupby("city")["target_error"].mean()
        self.sigma = d.groupby("city")["target_error"].std()
        return self

    def predict(self, br: pd.DataFrame) -> np.ndarray:
        loc = br[FC].to_numpy() + br["city"].map(self.bias).to_numpy()
        scale = br["city"].map(self.sigma).to_numpy()
        return normalise_by_event(bracket_probs(br["lo"], br["hi"], loc, scale), event_groups(br))


# ---------------------------------------------------------------- B2: logistic regression

LOGIT_FEATURES = ["mkt_logit", "edge_lo", "edge_hi", "hours_left", "is_low_tail", "is_high_tail"]


def logit_features(br: pd.DataFrame) -> pd.DataFrame:
    """Market price on the logit scale; the bracket edges relative to the NBM forecast
    (clipped to +-15 °F so open tails are finite); time left; tail flags."""
    p = br["market_prob"].clip(0.005, 0.995)
    return pd.DataFrame({
        "mkt_logit": np.log(p / (1 - p)),
        "edge_lo": br["edge_lo_minus_fc"].clip(-15, 15),
        "edge_hi": br["edge_hi_minus_fc"].clip(-15, 15),
        "hours_left": br["hours_left"],
        "is_low_tail": br["is_low_tail"].astype(float),
        "is_high_tail": br["is_high_tail"].astype(float),
    }, index=br.index)


@dataclass
class LogisticBaseline:
    C: float = 1.0
    model: object = None

    def fit(self, br_train: pd.DataFrame) -> "LogisticBaseline":
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=2000))
        with warnings.catch_warnings():          # newer scikit-learn renames C to alpha = 1/C
            warnings.simplefilter("ignore", FutureWarning)
            self.model.fit(logit_features(br_train)[LOGIT_FEATURES], br_train["y"])
        return self

    def predict(self, br: pd.DataFrame) -> np.ndarray:
        p = self.model.predict_proba(logit_features(br)[LOGIT_FEATURES])[:, 1]
        return normalise_by_event(p, event_groups(br))


def tune_logistic(br_train, br_val, grid=(0.001, 0.01, 0.1, 1.0, 10.0), metric=None):
    """Fit one model per C on train, score on validation; return (best model, table)."""
    from ..evaluation.metrics import brier
    rows, best = [], None
    for C in grid:
        m = LogisticBaseline(C=C).fit(br_train)
        v = br_val.assign(p=m.predict(br_val))
        score = (metric or brier)(v, "p")
        rows.append({"C": C, "val_brier": score})
        if best is None or score < best[0]:
            best = (score, m)
    return best[1], pd.DataFrame(rows)

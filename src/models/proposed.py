"""Rebuild the proposed model exactly as frozen in results/final_config.yaml (by train_model.py).

`FrozenModel(cfg).fit(day_fit, br_fit)` fits the error model and the market stacker with the frozen
settings; `.predict(day, br)` returns P1, P2 and P3 bracket probabilities for any rows. Nothing is
re-tuned here: tree counts come out of the same out-of-fold procedure as in train_model.py, and the
stacker is refitted on out-of-fold P2 probabilities of the fitting data.
"""

import pandas as pd

from ..columns import PRIMARY_FC
from .error_model import ErrorModel, MarketStacker, attach_dist, bracket_model_probs


def fit_stacker(em: ErrorModel, day_fit: pd.DataFrame, br_fit: pd.DataFrame, dist: str, df: float,
                margin: float) -> MarketStacker:
    """P3: fit the market stacker on the fitting brackets, using the error model's OUT-OF-FOLD
    distribution (in-sample P2 would look too good and get too much weight)."""
    oof = em.oof.assign(loc=day_fit[PRIMARY_FC] + em.oof["mu"])
    tb = attach_dist(br_fit, oof, day_fit)
    tb["p_P2"] = bracket_model_probs(tb, dist, df, floor_margin=margin)
    return MarketStacker().fit(tb, "p_P2")


class FrozenModel:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.dist = cfg["distribution"]["dist"]
        self.df = float(cfg["distribution"]["df"] or 6.0)
        self.margin = cfg["floor_margin"] if cfg["floor_margin"] is not None else 0.0

    def fit(self, day_fit: pd.DataFrame, br_fit: pd.DataFrame) -> "FrozenModel":
        c = self.cfg
        self.em = ErrorModel(params=c["lightgbm_params"], use_obs=c["use_obs"],
                             use_market=c["use_market_features"], dist=self.dist, df=self.df,
                             k_folds=c["k_folds"], min_sigma=c["min_sigma"]).fit(day_fit)
        self.stacker = fit_stacker(self.em, day_fit, br_fit, self.dist, self.df, self.margin)
        return self

    def predict(self, day: pd.DataFrame, br: pd.DataFrame) -> pd.DataFrame:
        b = attach_dist(br, self.em.predict_dist(day), day)
        b["p_P1"] = bracket_model_probs(b, self.dist, self.df)
        b["p_P2"] = bracket_model_probs(b, self.dist, self.df, floor_margin=self.margin)
        b["p_P3"] = self.stacker.predict(b)
        return b


def chosen_column(cfg: dict) -> str:
    """Column holding the frozen variant's probabilities (P2_mkt / P2_fconly map onto p_P2)."""
    return {"P1": "p_P1", "P3": "p_P3"}.get(cfg["chosen_variant"], "p_P2")

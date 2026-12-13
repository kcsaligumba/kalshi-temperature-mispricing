"""The proposed model.

P1  LightGBM error model. Predict the NBM forecast error (official high - NBM) with one
    gradient-boosted model for the mean and a second for the spread, then turn
    high ~ D(loc = NBM + mean, scale) into bracket probabilities with `bracket_probs`.
      - mean model:  LightGBM regression on target_error.
      - scale model: LightGBM regression on log(residual^2), fitted on OUT-OF-FOLD residuals of the
        mean model (in-sample residuals are too small and would make the spread overconfident).
        A single factor k then rescales sigma^2 so that mean(residual^2 / sigma^2) = 1 out of fold.
      - D is Normal or Student-t. The t scale is shrunk by sqrt((df-2)/df) so both have the same
        variance and differ only in tail shape.
P2  P1 + truncation: the high cannot end below what has already been observed, so the distribution
    is cut at obs_max_so_far - margin and renormalised (margin absorbs METAR vs CLI rounding).
P3  Market stacking: logistic regression on [logit(market), logit(P2)], fitted on training
    brackets using out-of-fold P2 probabilities, renormalised per event.

Folds are contiguous blocks of dates on the training set (time-ordered, disjoint, both snapshots
of a day always in the same fold), so out-of-fold predictions never use the same day's outcome.
"""

import warnings
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..columns import DAY_KEY, event_groups
from ..columns import PRIMARY_FC as FC
from .distributions import bracket_probs, normalise_by_event

CITIES = ["NYC", "CHI", "MIA", "AUS", "DEN", "PHL", "LAX"]

# ---------------------------------------------------------------- features

FORECAST_FEATURES = ["city_code", "fc_nbm", "nbm_revision", "gfs_minus_nbm", "ecmwf_minus_nbm",
                     "gfs_revision", "ecmwf_revision", "fc_spread", "fc_trend", "n_models",
                     "month", "doy_sin", "doy_cos", "snapshot_hour"]
OBS_FEATURES = ["obs_minus_fc", "obs_last_minus_fc", "fc_rest_minus_obs", "hours_left",
                "obs_last_age_min", "n_obs"]
MARKET_FEATURES = ["mkt_minus_fc", "mkt_sd", "mkt_max_prob"]


def make_features(day: pd.DataFrame) -> pd.DataFrame:
    """Model inputs from the day table. Forecasts of the other models enter as differences from
    NBM, so the trees learn when the models disagree rather than the temperature level twice."""
    f = pd.DataFrame(index=day.index)
    f["city_code"] = pd.Categorical(day["city"], categories=CITIES).codes
    f["fc_nbm"] = day[FC]
    f["nbm_revision"] = day[FC] - day[f"{FC}_d2"]
    for m, short in [("fc_gfs_seamless", "gfs"), ("fc_ecmwf_ifs025", "ecmwf")]:
        f[f"{short}_minus_nbm"] = day[m] - day[FC]
        f[f"{short}_revision"] = day[m] - day[f"{m}_d2"]
    for c in ["fc_spread", "fc_trend", "n_models", "month", "doy_sin", "doy_cos", "snapshot_hour",
              "obs_minus_fc", "fc_rest_minus_obs", "hours_left", "obs_last_age_min", "n_obs",
              "mkt_minus_fc", "mkt_sd", "mkt_max_prob"]:
        f[c] = day[c]
    f["obs_last_minus_fc"] = day["obs_last"] - day[FC]
    return f.astype(float).assign(city_code=f["city_code"].astype(int))


def feature_list(use_obs: bool = True, use_market: bool = False) -> list[str]:
    return FORECAST_FEATURES + (OBS_FEATURES if use_obs else []) + (MARKET_FEATURES if use_market else [])


# ---------------------------------------------------------------- time-block folds

def time_folds(dates, k: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """k contiguous date blocks. Returns (train_idx, holdout_idx) positional index pairs."""
    d = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    uniq = np.sort(d.unique())
    blocks = np.array_split(uniq, k)
    out = []
    for b in blocks:
        hold = d.isin(b).to_numpy()
        out.append((np.flatnonzero(~hold), np.flatnonzero(hold)))
    return out


# ---------------------------------------------------------------- P1 / P2

BASE_PARAMS = dict(objective="regression", n_estimators=2000, learning_rate=0.05, num_leaves=15,
                   min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                   reg_lambda=1.0, verbose=-1, random_state=441)


def _fit_lgb(X, y, params, Xv=None, yv=None, n_estimators=None):
    p = dict(BASE_PARAMS, **params)
    if n_estimators is not None:
        p["n_estimators"] = n_estimators
    m = lgb.LGBMRegressor(**p)
    kw = {"categorical_feature": ["city_code"]}
    if Xv is not None:
        kw.update(eval_X=Xv, eval_y=yv, callbacks=[lgb.early_stopping(100, verbose=False)])
    m.fit(X, y, **kw)
    return m


@dataclass
class ErrorModel:
    params: dict = field(default_factory=dict)       # LightGBM overrides (num_leaves, learning_rate, ...)
    use_obs: bool = True
    use_market: bool = False
    dist: str = "normal"                              # "normal" or "t"
    df: float = 6.0
    k_folds: int = 5
    min_sigma: float = 0.75                           # °F; the CLI is rounded to 1 °F anyway

    def fit(self, day_train: pd.DataFrame) -> "ErrorModel":
        d = day_train.reset_index(drop=True)
        self.features = feature_list(self.use_obs, self.use_market)
        X, y = make_features(d)[self.features], d["target_error"].to_numpy()
        folds = time_folds(d["date"], self.k_folds)

        # mean model: out-of-fold predictions, early stopping on the held-out block picks tree counts
        oof_mu, n_trees = np.zeros(len(d)), []
        for tr, ho in folds:
            m = _fit_lgb(X.iloc[tr], y[tr], self.params, X.iloc[ho], y[ho])
            n_trees.append(m.best_iteration_ or m.n_estimators)
            oof_mu[ho] = m.predict(X.iloc[ho])
        self.n_trees_mean = int(np.mean(n_trees))
        self.mean_model = _fit_lgb(X, y, self.params, n_estimators=self.n_trees_mean)

        # scale model on log squared out-of-fold residuals, itself out of fold for calibration
        r2 = (y - oof_mu) ** 2
        z = np.log(r2 + 0.25)                        # +0.25 keeps exact hits (r = 0) finite
        scale_params = dict(self.params, num_leaves=7, min_child_samples=100)
        oof_g, n_trees = np.zeros(len(d)), []
        for tr, ho in folds:
            m = _fit_lgb(X.iloc[tr], z[tr], scale_params, X.iloc[ho], z[ho])
            n_trees.append(m.best_iteration_ or m.n_estimators)
            oof_g[ho] = m.predict(X.iloc[ho])
        self.n_trees_scale = max(int(np.mean(n_trees)), 10)
        self.scale_model = _fit_lgb(X, z, scale_params, n_estimators=self.n_trees_scale)
        self.k = float(np.mean(r2 / np.exp(oof_g)))   # calibration: mean(r^2 / sigma^2) = 1 out of fold

        self.oof = pd.DataFrame({"mu": oof_mu, "sigma": self._sigma(oof_g)}, index=day_train.index)
        self.oof_nll = gaussian_nll(y, oof_mu, self.oof["sigma"].to_numpy())
        return self

    def _sigma(self, g):
        return np.maximum(np.sqrt(self.k * np.exp(g)), self.min_sigma)

    def predict_dist(self, day: pd.DataFrame) -> pd.DataFrame:
        """Per day-row predicted error mean `mu`, spread `sigma`, and loc = NBM + mu."""
        X = make_features(day)[self.features]
        mu = self.mean_model.predict(X)
        sigma = self._sigma(self.scale_model.predict(X))
        return pd.DataFrame({"mu": mu, "sigma": sigma, "loc": day[FC].to_numpy() + mu}, index=day.index)

    def importance(self) -> pd.DataFrame:
        return pd.DataFrame({
            "feature": self.features,
            "gain_mean": self.mean_model.booster_.feature_importance("gain"),
            "gain_scale": self.scale_model.booster_.feature_importance("gain"),
        }).sort_values("gain_mean", ascending=False)


def gaussian_nll(y, mu, sigma) -> float:
    return float(np.mean(0.5 * np.log(2 * np.pi * sigma ** 2) + (y - mu) ** 2 / (2 * sigma ** 2)))


def attach_dist(br: pd.DataFrame, day_dist: pd.DataFrame, day: pd.DataFrame) -> pd.DataFrame:
    """Copy each day-row's (loc, sigma) onto its bracket rows by city, date and snapshot."""
    keys = DAY_KEY
    d = day[keys].join(day_dist[["loc", "sigma"]])
    out = br.drop(columns=["loc", "sigma"], errors="ignore").merge(d, on=keys, how="left", validate="m:1")
    out.index = br.index
    return out


def bracket_model_probs(br: pd.DataFrame, dist: str = "normal", df: float = 6.0,
                        floor_margin: float | None = None) -> np.ndarray:
    """P1 (floor_margin None) or P2 bracket probabilities from rows that carry loc and sigma."""
    scale = br["sigma"].to_numpy()
    if dist == "t":
        scale = scale * np.sqrt((df - 2) / df)
    floor = None if floor_margin is None else br["obs_max_so_far"].to_numpy() - floor_margin
    p = bracket_probs(br["lo"], br["hi"], br["loc"].to_numpy(), scale, dist=dist, df=df, floor=floor)
    return normalise_by_event(np.clip(p, 0, 1), event_groups(br))


# ---------------------------------------------------------------- P3

def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 0.005, 0.995)
    return np.log(p / (1 - p))


@dataclass
class MarketStacker:
    """Logistic regression on [logit(market), logit(model)]: learns how much to trust each."""
    C: float = 1.0

    def fit(self, br: pd.DataFrame, p_model: str, y: str = "y") -> "MarketStacker":
        self.p_model = p_model
        self.lr = LogisticRegression(C=self.C, max_iter=1000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.lr.fit(self._X(br), br[y])
        return self

    def _X(self, br):
        return np.column_stack([_logit(br["market_prob"]), _logit(br[self.p_model])])

    def predict(self, br: pd.DataFrame) -> np.ndarray:
        p = self.lr.predict_proba(self._X(br))[:, 1]
        return normalise_by_event(p, event_groups(br))

    def weights(self) -> dict:
        return {"intercept": float(self.lr.intercept_[0]), "w_market": float(self.lr.coef_[0, 0]),
                "w_model": float(self.lr.coef_[0, 1])}

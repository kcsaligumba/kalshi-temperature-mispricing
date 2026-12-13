"""The proof-of-concept app.

Given a city, a date and a snapshot (10:00 or 13:00 local standard time), show every bracket of
that day's Kalshi market with:
    market   the de-vigged market probability (what traders think)
    model    the frozen proposed model's probability (P3; P2, the forecast-only model, alongside)
    edge     expected profit per $1 contract after the taker fee, for buying YES at the ask or
             NO at 1 - bid, if the model probability were right
    flag     BUY YES / BUY NO when the edge is above the threshold tau chosen on validation

The model is the one frozen in results/final_config.yaml, fitted on train + validation exactly as
in the test evaluation, and cached in data/models/ so later calls are instant. For a date in the training or
validation window the model has seen that day's outcome, so those rows are marked in-sample.
"""

import pickle
from dataclasses import dataclass
from datetime import date as Date

import numpy as np
import pandas as pd
import yaml

from .columns import DAY_KEY
from .config import path
from .evaluation.betting import taker_fee
from .models.proposed import FrozenModel

MODEL_LABELS = {"P3": "P3 market stack", "P2": "P2 truncated"}


@dataclass
class App:
    model: FrozenModel
    taus: dict
    day: pd.DataFrame
    br: pd.DataFrame

    # ------------------------------------------------------------ loading

    @classmethod
    def load(cls, refit: bool = False) -> "App":
        p, res = path("processed"), path("results")
        day = pd.read_parquet(p / "day_table.parquet")
        br = pd.read_parquet(p / "bracket_table.parquet")
        day, br = day[day["model_ok"]], br[br["model_ok"]]
        model = cls._model(day, br, refit)
        tau_tab = pd.read_csv(res / "tau_val.csv")
        taus = tau_tab.loc[tau_tab.groupby("model")["val_pnl"].idxmax()].set_index("model")["tau"].to_dict()
        return cls(model, taus, day, br)

    @staticmethod
    def _model(day, br, refit) -> FrozenModel:
        cache = path("processed").parent / "models" / "frozen_model.pkl"
        cfg_text = (path("results") / "final_config.yaml").read_text()
        if cache.exists() and not refit:
            with open(cache, "rb") as fh:
                saved = pickle.load(fh)
            if saved["config"] == cfg_text:              # refit if the frozen config ever changed
                return saved["model"]
        fit = day["split"].isin(["train", "val"])
        model = FrozenModel(yaml.safe_load(cfg_text)).fit(day[fit], br[br["split"].isin(["train", "val"])])
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as fh:
            pickle.dump({"config": cfg_text, "model": model}, fh)
        return model

    # ------------------------------------------------------------ queries

    def available(self, city: str | None = None, split: str | None = None) -> pd.DataFrame:
        d = self.day
        if city:
            d = d[d["city"] == city]
        if split:
            d = d[d["split"] == split]
        return d[DAY_KEY + ["split"]].sort_values(DAY_KEY).reset_index(drop=True)

    def table(self, city: str, date, snapshot: str = "10:00", model: str = "P3",
              tau: float | None = None) -> tuple[pd.DataFrame, dict]:
        """The bracket table for one market-day and snapshot, plus a summary dict."""
        date = Date.fromisoformat(str(date)) if not isinstance(date, Date) else date
        key = (self.day["city"] == city) & (self.day["date"] == date) & (self.day["snapshot"] == snapshot)
        d = self.day[key]
        if d.empty:
            raise KeyError(f"no usable market for {city} {date} {snapshot}")
        b = self.br[(self.br["city"] == city) & (self.br["date"] == date) & (self.br["snapshot"] == snapshot)]
        pr = self.model.predict(d, b).sort_values("centre")
        col = f"p_{model}"
        tau = self.taus[MODEL_LABELS[model]] if tau is None else tau

        ask, bid, q = pr["ask"].to_numpy(), pr["bid"].to_numpy(), pr[col].to_numpy()
        edge_yes, edge_no, flag = edges_and_flags(q, bid, ask, tau)

        out = pd.DataFrame({
            "bracket": [_label(lo, hi) for lo, hi in zip(pr["lo"], pr["hi"])],
            "bid": bid, "ask": ask,
            "market": pr["market_prob"].to_numpy(),
            "model": q,
            "forecast_only_P2": pr["p_P2"].to_numpy(),
            "edge_yes": edge_yes, "edge_no": edge_no,
            "flag": flag,
            "won": pr["y"].astype(int).to_numpy(),
            "ticker": pr["ticker"].to_numpy(),
        })
        r = d.iloc[0]
        summary = {
            "city": city, "date": str(date), "snapshot": snapshot, "split": r["split"],
            "in_sample": r["split"] in ("train", "val"),
            "model": MODEL_LABELS[model], "tau": tau,
            "nbm_forecast": float(r["fc_ncep_nbm_conus"]),
            "model_high": float(pr["loc"].iloc[0]), "model_sigma": float(pr["sigma"].iloc[0]),
            "market_mean_high": float(r["mkt_mean"]),
            "observed_max_so_far": float(r["obs_max_so_far"]),
            "hours_left": float(r["hours_left"]),
            "official_high": int(r["high"]),
            "n_flags": int((flag != "").sum()),
        }
        return out, summary


    def scan(self, split: str = "test", snapshot: str = "10:00", model: str = "P3",
             tau: float | None = None) -> pd.DataFrame:
        """Every flagged bracket in a window (one prediction pass), with how it settled."""
        tau = self.taus[MODEL_LABELS[model]] if tau is None else tau
        d = self.day[(self.day["split"] == split) & (self.day["snapshot"] == snapshot)]
        b = self.br[(self.br["split"] == split) & (self.br["snapshot"] == snapshot)]
        pr = self.model.predict(d, b)
        q = pr[f"p_{model}"].to_numpy()
        edge_yes, edge_no, flag = edges_and_flags(q, pr["bid"].to_numpy(), pr["ask"].to_numpy(), tau)
        out = pr[["city", "date", "ticker", "lo", "hi", "bid", "ask", "market_prob", "y"]].assign(
            model=q, edge_yes=edge_yes, edge_no=edge_no, flag=flag)
        out = out[out["flag"] != ""].copy()
        yes = out["flag"] == "BUY YES"
        price = np.where(yes, out["ask"], 1 - out["bid"])
        out["profit"] = np.where(yes, out["y"], 1 - out["y"]) - price - taker_fee(price)
        return out.sort_values(["date", "city"]).reset_index(drop=True)


def edges_and_flags(q, bid, ask, tau):
    """Edge after the taker fee for YES at the ask and NO at 1 - bid (NaN where there is no quote),
    and the flag. Same rule as the betting simulation in the test evaluation."""
    edge_yes = np.where((ask >= 0.01) & (ask <= 0.99), q - ask - taker_fee(ask), np.nan)
    edge_no = np.where((bid >= 0.01) & (bid <= 0.99), bid - q - taker_fee(1 - bid), np.nan)
    flag = np.where(edge_yes > tau, "BUY YES", np.where(edge_no > tau, "BUY NO", ""))
    return edge_yes, edge_no, flag


def _label(lo, hi) -> str:
    lo = None if pd.isna(lo) else int(lo)
    hi = None if pd.isna(hi) else int(hi)
    if lo is None:
        return f"<= {hi}°F"
    if hi is None:
        return f">= {lo}°F"
    return f"{lo}-{hi}°F"


def render(out: pd.DataFrame, s: dict) -> str:
    """Plain-text report for the command line."""
    head = [
        f"{s['city']} {s['date']}  snapshot {s['snapshot']} LST  ({s['split']} window"
        + (", IN-SAMPLE: the model was fitted on this day)" if s["in_sample"] else ", out of sample)"),
        f"NBM forecast {s['nbm_forecast']:.1f}°F | model {s['model_high']:.1f} ± {s['model_sigma']:.1f}°F"
        f" | market mean {s['market_mean_high']:.1f}°F | observed so far {s['observed_max_so_far']:.0f}°F,"
        f" {s['hours_left']:.0f} h left",
        f"Model: {s['model']}; flag when edge after fees > {s['tau']:.2f}",
        "",
    ]
    t = out.drop(columns=["ticker"]).copy()
    for c in ["market", "model", "forecast_only_P2"]:
        t[c] = (100 * t[c]).map("{:5.1f}%".format)
    for c in ["bid", "ask"]:
        t[c] = (100 * t[c]).map("{:3.0f}¢".format)
    for c in ["edge_yes", "edge_no"]:
        t[c] = t[c].map(lambda v: "   -  " if pd.isna(v) else f"{100 * v:+5.1f}¢")
    t["won"] = t["won"].map({1: "WON", 0: ""})
    foot = ["", f"{s['n_flags']} flag(s). Official high: {s['official_high']}°F."]
    return "\n".join(head) + t.to_string(index=False) + "\n" + "\n".join(foot)

"""Scoring rules for bracket probabilities. Lower is better for all three.

brier     mean over bracket rows of (p - y)^2. The primary metric.
log_loss  mean over events of -log(p of the bracket that won), probabilities clipped at 1e-4.
rps       ranked probability score: brackets are ordered, so a forecast that puts its mass one
          bracket away from the winner should score better than one five brackets away.
          Mean over events of sum_k (CDF_p(k) - CDF_y(k))^2 / (K - 1).
"""

import numpy as np
import pandas as pd

from ..columns import EVENT_KEY as GROUP


def brier(df: pd.DataFrame, p: str) -> float:
    return float(((df[p] - df["y"]) ** 2).mean())


def log_loss(df: pd.DataFrame, p: str, eps: float = 1e-4) -> float:
    return float(-np.log(df.loc[df["y"] == 1, p].clip(eps, 1)).mean())


def rps(df: pd.DataFrame, p: str) -> float:
    d = df.sort_values(GROUP + ["centre"])
    g = d.groupby(GROUP, sort=False)
    cp, cy = g[p].cumsum(), g["y"].cumsum()
    k = g["y"].transform("size")
    per_row = (cp - cy) ** 2 / (k - 1)
    return float(per_row.groupby([d[c] for c in GROUP]).sum().mean())


def score_table(df: pd.DataFrame, models: dict[str, str], by: list[str] | None = None) -> pd.DataFrame:
    """Brier / log loss / RPS for each model column, optionally per group (e.g. snapshot)."""
    rows = []
    groups = df.groupby(by) if by else [((), df)]
    for key, g in groups:
        for name, col in models.items():
            r = {"model": name, "brier": brier(g, col), "log_loss": log_loss(g, col), "rps": rps(g, col),
                 "n_events": g.groupby(GROUP).ngroups}
            if by:
                r.update(dict(zip(by, key if isinstance(key, tuple) else (key,))))
            rows.append(r)
    out = pd.DataFrame(rows)
    return out[(by or []) + ["model", "brier", "log_loss", "rps", "n_events"]]


def reliability(df: pd.DataFrame, p: str, bins=(0, .02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0001)):
    """Calibration table: within bins of predicted probability, the mean prediction vs how often
    the bracket actually won."""
    b = pd.cut(df[p], bins=list(bins), right=False)
    t = df.groupby(b, observed=True).agg(mean_pred=(p, "mean"), freq_yes=("y", "mean"), n=("y", "size"))
    return t.reset_index().rename(columns={p: "bin"})

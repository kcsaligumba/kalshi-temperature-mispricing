"""Paired cluster bootstrap.

Brackets of the same market-day are strongly dependent (exactly one wins), and so are the two
snapshots of a day. So we resample whole clusters with replacement: by default a market-day
(city x date), and as a robustness check a calendar date (all cities on a date together, which
also covers weather systems hitting several cities at once).

Paired: every replicate scores BOTH models on the same resampled clusters and records the
difference, so day-to-day difficulty cancels out. A difference is called significant when its 95%
interval excludes 0.
"""

import numpy as np
import pandas as pd


def cluster_sums(df: pd.DataFrame, value_cols: list[str], cluster: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Per-cluster sums of each value column, and per-cluster row counts."""
    g = df.groupby(cluster, sort=True)
    return g[value_cols].sum().to_numpy(dtype=float), g.size().to_numpy(dtype=float)


def resample_means(sums: np.ndarray, counts: np.ndarray, n_boot: int = 5000, seed: int = 441) -> np.ndarray:
    """Ratio-of-sums mean for each column over `n_boot` cluster resamples: shape (n_boot, n_cols)."""
    rng = np.random.default_rng(seed)
    k = len(counts)
    idx = rng.integers(0, k, size=(n_boot, k))
    w = np.zeros((n_boot, k))
    np.add.at(w, (np.arange(n_boot)[:, None], idx), 1.0)          # how often each cluster was drawn
    return (w @ sums) / (w @ counts)[:, None]


def paired_diff(df: pd.DataFrame, a: str, b: str, loss: str = "brier", cluster=("city", "date"),
                n_boot: int = 5000, seed: int = 441, alpha: float = 0.05) -> dict:
    """Mean loss of model a minus model b with a paired cluster-bootstrap CI.

    loss "brier" uses per-bracket squared error (the primary metric); "log_loss" uses
    -log p(winning bracket) per event.
    """
    d = df.copy()
    if loss == "brier":
        d["la"], d["lb"] = (d[a] - d["y"]) ** 2, (d[b] - d["y"]) ** 2
    elif loss == "log_loss":
        d = d[d["y"] == 1].copy()
        d["la"], d["lb"] = -np.log(d[a].clip(1e-4, 1)), -np.log(d[b].clip(1e-4, 1))
    else:
        raise ValueError(loss)
    d["diff"] = d["la"] - d["lb"]
    sums, counts = cluster_sums(d, ["diff"], list(cluster))
    boot = resample_means(sums, counts, n_boot, seed)[:, 0]
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    est = float(d["diff"].mean())
    return {"model": a, "vs": b, "loss": loss, "cluster": "+".join(cluster), "diff": est,
            "ci_low": float(lo), "ci_high": float(hi), "rel_diff_pct": 100 * est / float(d["lb"].mean()),
            "significant": bool(lo > 0 or hi < 0), "n_clusters": len(counts)}

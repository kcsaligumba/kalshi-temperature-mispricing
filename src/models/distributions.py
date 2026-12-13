"""Turn a predictive distribution for the day's high temperature into bracket probabilities.

The official high is a whole number of °F, so bracket [lo, hi] wins when the continuous high T
rounds into it:  P = F(hi + 0.5) - F(lo - 0.5), with open tails using F(+inf) = 1 and F(-inf) = 0.
Every distributional model (naive baseline, LightGBM error model) goes through `bracket_probs`.
"""

import numpy as np
import pandas as pd
from scipy import stats


def edges(lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """Continuous edges of each bracket: lower = lo - 0.5 (or -inf), upper = hi + 0.5 (or +inf)."""
    lo = pd.to_numeric(pd.Series(lo), errors="coerce").to_numpy(dtype=float)
    hi = pd.to_numeric(pd.Series(hi), errors="coerce").to_numpy(dtype=float)
    return np.where(np.isnan(lo), -np.inf, lo - 0.5), np.where(np.isnan(hi), np.inf, hi + 0.5)


def bracket_probs(lo, hi, loc, scale, dist: str = "normal", df: float = 5.0, floor=None) -> np.ndarray:
    """Probability of each bracket row under a location-scale distribution for the high.

    lo, hi      bracket bounds (inclusive whole °F, NaN = open)
    loc, scale  per-row predicted mean and spread of the high (arrays or scalars)
    dist        "normal" or "t" (Student-t with `df` degrees of freedom: heavier tails)
    floor       optional per-row lower bound already observed: the distribution is truncated
                below it and renormalised (used by the proposed model)
    """
    a, b = edges(lo, hi)
    loc = np.broadcast_to(np.asarray(loc, dtype=float), a.shape)
    scale = np.broadcast_to(np.asarray(scale, dtype=float), a.shape)
    cdf = stats.norm.cdf if dist == "normal" else (lambda x: stats.t.cdf(x, df))
    Fa, Fb = cdf((a - loc) / scale), cdf((b - loc) / scale)
    if floor is not None:
        f = np.broadcast_to(np.asarray(floor, dtype=float), a.shape)
        F0 = np.where(np.isnan(f), 0.0, cdf((f - 0.5 - loc) / scale))
        Fa, Fb = np.maximum(Fa, F0), np.maximum(Fb, F0)
        return (Fb - Fa) / np.clip(1 - F0, 1e-12, None)
    return Fb - Fa


def normalise_by_event(p: np.ndarray, groups) -> np.ndarray:
    """Rescale probabilities to sum to 1 within each group (event and snapshot)."""
    s = pd.Series(p).groupby(np.asarray(groups)).transform("sum").to_numpy()
    return p / np.clip(s, 1e-12, None)

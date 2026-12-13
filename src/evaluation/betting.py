"""Betting simulation at the snapshot prices.

For each bracket, one contract, taker prices from the last candle before the snapshot:
  buy YES at the ask     if  p - ask - fee(ask) > tau
  buy NO  at 1 - bid     if  (1 - p) - (1 - bid) - fee(1 - bid) > tau
At most one side per bracket (both cannot hold when ask >= bid). Settles at $1 if the side wins.

Kalshi taker fee (fee schedule PDF, checked Dec 2026): roundup(0.07 x C x P x (1 - P)), rounded up
to a centicent ($0.0001); multiplier 1 for these series, no maker fee. Pass round_to=0.01 for the
older round-up-to-the-cent rule.
"""

import numpy as np
import pandas as pd

from ..columns import EVENT_KEY


def taker_fee(price, contracts: int = 1, rate: float = 0.07, round_to: float = 0.0001) -> np.ndarray:
    p = np.asarray(price, dtype=float)
    raw = rate * contracts * p * (1 - p)
    return np.ceil(raw / round_to - 1e-9) * round_to


def tradable(br: pd.DataFrame) -> pd.Series:
    """Quotes you can actually hit: an ask below $1 for YES, a bid above $0 for NO."""
    return br["ask"].between(0.01, 0.99), br["bid"].between(0.01, 0.99)


def simulate(br: pd.DataFrame, p: str, tau: float, round_to: float = 0.0001) -> pd.DataFrame:
    """One row per bet: side, price, fee, expected edge, profit."""
    yes_ok, no_ok = tradable(br)
    ask, bid, q = br["ask"].to_numpy(), br["bid"].to_numpy(), br[p].to_numpy()
    no_price = 1 - bid
    edge_yes = q - ask - taker_fee(ask, round_to=round_to)
    edge_no = (1 - q) - no_price - taker_fee(no_price, round_to=round_to)
    buy_yes = yes_ok.to_numpy() & (edge_yes > tau)
    buy_no = no_ok.to_numpy() & (edge_no > tau) & ~buy_yes
    out = []
    for mask, side, price, edge in [(buy_yes, "YES", ask, edge_yes), (buy_no, "NO", no_price, edge_no)]:
        b = br.loc[mask, ["city", "date", "snapshot", "ticker", "y"]].copy()
        b["side"], b["price"], b["edge"] = side, price[mask], edge[mask]
        b["fee"] = taker_fee(b["price"], round_to=round_to)
        win = b["y"] == 1 if side == "YES" else b["y"] == 0
        b["won"] = win.astype(int)
        b["profit"] = b["won"] - b["price"] - b["fee"]
        out.append(b)
    return pd.concat(out, ignore_index=True)


def favourite_bets(br: pd.DataFrame, round_to: float = 0.0001) -> pd.DataFrame:
    """Sanity strategy: buy YES on the market favourite of every event at its ask."""
    yes_ok, _ = tradable(br)
    b = br[yes_ok]
    fav = b.loc[b.groupby(EVENT_KEY)["market_prob"].idxmax()]
    out = fav[["city", "date", "snapshot", "ticker", "y"]].copy()
    out["side"], out["price"], out["edge"] = "YES", fav["ask"].to_numpy(), np.nan
    out["fee"] = taker_fee(out["price"], round_to=round_to)
    out["won"] = out["y"].astype(int)
    out["profit"] = out["won"] - out["price"] - out["fee"]
    return out.reset_index(drop=True)


def summarise(bets: pd.DataFrame, n_boot: int = 5000, seed: int = 441) -> dict:
    """Total and per-bet P&L with a market-day cluster-bootstrap CI for the total."""
    from .bootstrap import cluster_sums
    if bets.empty:
        return {"n_bets": 0, "pnl": 0.0, "pnl_per_bet": np.nan, "hit_rate": np.nan,
                "pnl_ci_low": np.nan, "pnl_ci_high": np.nan, "cost": 0.0, "roi_pct": np.nan}
    sums, _ = cluster_sums(bets, ["profit"], ["city", "date"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    tot = sums[idx, 0].sum(axis=1)
    cost = float((bets["price"] + bets["fee"]).sum())
    return {"n_bets": len(bets), "pnl": float(bets["profit"].sum()), "pnl_per_bet": float(bets["profit"].mean()),
            "hit_rate": float(bets["won"].mean()), "pnl_ci_low": float(np.quantile(tot, 0.025)),
            "pnl_ci_high": float(np.quantile(tot, 0.975)), "cost": cost,
            "roi_pct": 100 * float(bets["profit"].sum()) / cost}


def longshot_no_bets(br: pd.DataFrame, max_prob: float = 0.05, round_to: float = 0.0001) -> pd.DataFrame:
    """Market-bias strategy (from the favourite-longshot pattern in the market's validation calibration): buy NO at 1 - bid on every
    bracket the market prices below `max_prob`. Uses no model at all."""
    _, no_ok = tradable(br)
    b = br[no_ok & (br["market_prob"] < max_prob)]
    out = b[["city", "date", "snapshot", "ticker", "y"]].copy()
    out["side"], out["price"], out["edge"] = "NO", 1 - b["bid"].to_numpy(), np.nan
    out["fee"] = taker_fee(out["price"], round_to=round_to)
    out["won"] = (out["y"] == 0).astype(int)
    out["profit"] = out["won"] - out["price"] - out["fee"]
    return out.reset_index(drop=True)

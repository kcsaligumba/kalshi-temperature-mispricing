"""Ground-truth labels.

Two kinds of label:
  * bracket labels (for scoring and P&L) come from Kalshi's own `result`: that is what pays out.
    They are already in brackets.parquet from the catalogue.
  * the temperature label `high` (the regression target for the error model) is the NWS CLI high
    for the settlement station, from IEM.

When the CLI high falls outside the bracket Kalshi settled YES on (a CLI correction issued after
settlement, or a Weather Company value that differs), the model should learn what
Kalshi actually settles on, so `high` takes Kalshi's numeric settled value instead. If Kalshi gave
no number, the day can't be labelled consistently and is marked unusable.
"""

from datetime import datetime, timezone

import pandas as pd

from .catalogue import in_bracket


def parse_cli(records: list[dict], city: str) -> pd.DataFrame:
    """One row per day: the CLI high (None if missing, 'M') and when the report was issued."""
    rows = []
    for r in records:
        high = r.get("high")
        product = r.get("product") or ""
        issued = None
        if len(product) >= 12 and product[:12].isdigit():  # "202601051718-KLOT-CDUS43-CLIMDW"
            issued = datetime.strptime(product[:12], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
        rows.append({
            "city": city,
            "date": datetime.strptime(r["valid"], "%Y-%m-%d").date(),
            "cli_station": r.get("station"),
            "cli_high": high if isinstance(high, (int, float)) else None,
            "cli_issued_utc": issued,
            "cli_product": product,
        })
    df = pd.DataFrame(rows)
    df["cli_high"] = df["cli_high"].astype("Float64")
    return df


def _opt(x):
    return None if pd.isna(x) else x


def build_labels(events: pd.DataFrame, cli: pd.DataFrame) -> pd.DataFrame:
    """Join the CLI highs onto the catalogue's events and choose the final temperature label."""
    df = events.merge(cli, on=["city", "date"], how="left")

    agree, high, source = [], [], []
    for cli_high, settled, lo, hi, clean in zip(df["cli_high"], df["settled_high"],
                                                df["yes_lo"], df["yes_hi"], df["clean"]):
        cli_high, settled, lo, hi = _opt(cli_high), _opt(settled), _opt(lo), _opt(hi)
        ok = cli_high is not None and clean and in_bracket(cli_high, lo, hi)
        agree.append(ok if (cli_high is not None and clean) else None)
        if not clean:
            high.append(None); source.append("excluded")
        elif ok:
            high.append(cli_high); source.append("cli")
        elif settled is not None and in_bracket(settled, lo, hi):
            high.append(settled); source.append("kalshi")  # CLI missing or disagrees
        else:
            high.append(None); source.append("unusable")

    df["cli_agrees"] = pd.array(agree, dtype="boolean")  # CLI high inside Kalshi's YES bracket?
    df["high"] = pd.array(high, dtype="Float64")
    df["label_source"] = source
    df["usable"] = df["high"].notna()

    # Hours from the start of the CLI date (00 UTC) to the issue time of the report IEM kept.
    # The routine report comes out early the next morning (about 30-33 h); anything after
    # noon UTC the next day (> 36 h) is a later update or correction.
    issued = pd.to_datetime(df["cli_issued_utc"]).dt.tz_convert(None)
    df["cli_issue_lag_hours"] = (issued - pd.to_datetime(df["date"])).dt.total_seconds() / 3600
    df["cli_late"] = df["cli_issue_lag_hours"] > 36
    return df

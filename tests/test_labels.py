"""Label tests.

    python -m pytest tests/test_labels.py -v
"""

from datetime import date

import pandas as pd
import pytest

from src.config import path
from src.features.labels import build_labels, parse_cli

# ---------------------------------------------------------------- unit tests


def _events(rows):
    df = pd.DataFrame(rows, columns=["city", "date", "settled_high", "yes_lo", "yes_hi", "clean"])
    df["yes_lo"] = df["yes_lo"].astype("Int64")
    df["yes_hi"] = df["yes_hi"].astype("Int64")
    return df


def test_parse_cli_handles_missing_and_issue_time():
    cli = parse_cli([
        {"station": "KMDW", "valid": "2026-01-04", "high": 34, "product": "202601051718-KLOT-CDUS43-CLIMDW"},
        {"station": "KMIA", "valid": "2026-04-11", "high": "M", "product": "202604120800-KMFL-CDUS42-CLIMIA"},
    ], "X")
    assert cli["cli_high"].iloc[0] == 34
    assert pd.isna(cli["cli_high"].iloc[1])
    assert cli["cli_issued_utc"].iloc[0].hour == 17


def test_label_rules():
    d = date(2026, 1, 4)
    events = _events([
        ["A", d, None, 45, 46, True],    # CLI agrees            -> cli
        ["B", d, 33.0, 33, 34, True],    # CLI agrees (34 in 33-34)
        ["C", d, 90.0, 90, 91, True],    # CLI 85 disagrees      -> kalshi's 90
        ["D", d, None, 90, 91, True],    # disagrees, no number  -> unusable
        ["E", d, 50.0, 49, 50, True],    # CLI missing           -> kalshi's 50
        ["F", d, None, 49, 50, False],   # excluded in the catalogue
    ])
    cli = pd.DataFrame({"city": list("ABCDEF"), "date": [d] * 6,
                        "cli_high": pd.array([46, 34, 85, 85, None, 50], dtype="Float64"),
                        "cli_issued_utc": [pd.Timestamp("2026-01-05T06:30Z")] * 6})
    out = build_labels(events, cli).set_index("city")
    assert list(out["label_source"]) == ["cli", "cli", "kalshi", "unusable", "kalshi", "excluded"]
    assert out.loc["C", "high"] == 90 and out.loc["E", "high"] == 50
    assert not out.loc["D", "usable"] and not out.loc["F", "usable"]
    assert out.loc["A", "cli_issue_lag_hours"] == 30.5 and not out.loc["A", "cli_late"]


# ---------------------------------------------------------------- data tests

LABELS = path("processed") / "labels.parquet"
needs_data = pytest.mark.skipif(not LABELS.exists(), reason="run scripts/build_labels.py first")


@pytest.fixture(scope="module")
def labels():
    return pd.read_parquet(LABELS)


@needs_data
def test_one_label_row_per_market_day(labels):
    events = pd.read_parquet(path("processed") / "events.parquet")
    assert len(labels) == len(events)
    assert not labels.duplicated(["city", "date"]).any()


@needs_data
def test_cli_agrees_with_kalshi(labels):
    """Right station + right day window => the CLI high lands in Kalshi's YES bracket ~always."""
    checked = labels["cli_agrees"].dropna()
    assert checked.mean() >= 0.99, labels.loc[labels["cli_agrees"] == False, ["city", "date"]]  # noqa: E712
    for city, g in labels.groupby("city"):
        assert g["cli_agrees"].dropna().mean() >= 0.98, f"{city}: check the station in config.yaml"


@needs_data
def test_cli_from_configured_station(labels):
    from src.config import load_config
    stations = {city: c["station"] for city, c in load_config()["cities"].items()}
    have = labels.dropna(subset=["cli_station"])
    assert (have["cli_station"] == have["city"].map(stations)).all()


@needs_data
def test_usable_labels_are_consistent(labels):
    u = labels[labels["usable"]]
    assert u["clean"].all()
    inside = [(pd.isna(lo) or h >= lo) and (pd.isna(hi) or h <= hi)
              for h, lo, hi in zip(u["high"], u["yes_lo"], u["yes_hi"])]
    assert all(inside)
    assert labels["usable"].mean() >= 0.99
    assert u["high"].between(-30, 125).all()

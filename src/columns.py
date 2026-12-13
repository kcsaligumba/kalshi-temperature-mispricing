"""Column names and keys shared across the pipeline, defined once.

PRIMARY_FC  the forecast every error is measured against (NBM, the NWS forecast proxy)
EVENT_KEY   one market event at one snapshot: its brackets' probabilities sum to 1
DAY_KEY     one row of the day table (city, date, snapshot)
"""

import pandas as pd

PRIMARY_FC = "fc_ncep_nbm_conus"
EVENT_KEY = ["event_ticker", "snapshot"]
DAY_KEY = ["city", "date", "snapshot"]


def event_groups(df: pd.DataFrame) -> pd.Series:
    """One label per (event, snapshot), for grouping or renormalising bracket rows."""
    return df["event_ticker"].astype(str) + "|" + df["snapshot"].astype(str)

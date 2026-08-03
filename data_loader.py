"""
common/data_loader.py
======================
One shared, cached Parquet loader for every page of the dashboard.

Before this refactor, the Spray/Zone page and the Hit-Probability page each
had their own private `load_years()` reading the same `statcast_raw_YYYY.parquet`
files with slightly different column subsets. That meant selecting the same
years on two pages loaded the same files from disk twice and cached them
twice. Now every page calls the same function, so Streamlit's cache is
shared: whichever page loads a given (years, columns) combination first,
the rest reuse it for free.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

# Repo root — one level up from this file (common/data_loader.py -> repo/)
DATA_DIR = Path(__file__).resolve().parent.parent
YEARS_AVAILABLE = list(range(2015, 2026))

# Union of every column any page currently needs. Add here once, not per-page.
# home_team / away_team / inning_topbot are only used by the Team View page
# (batter's team isn't a single column in Statcast — see derive_batter_team).
ALL_COLUMNS = [
    "plate_x", "plate_z",
    "spray_angle", "adj_spray_angle", "spray_bin_10deg",
    "launch_angle", "launch_speed",
    "pitch_type", "p_throws", "stand",
    "release_speed", "release_spin_rate",
    "pfx_x", "pfx_z", "bb_type", "events", "description", "is_hit",
    "estimated_ba_using_speedangle", "estimated_woba_using_speedangle",
    "player_name", "game_date", "balls", "strikes", "zone",
    "home_team", "away_team", "inning_topbot",
]


def _coerce_is_hit(df: pd.DataFrame) -> pd.DataFrame:
    """is_hit can arrive as bool / float / int / string / nullable Int64
    with pd.NA. Normalise to plain float (0.0 / 1.0 / NaN)."""
    if "is_hit" not in df.columns:
        return df
    df = df.copy()
    df["is_hit"] = pd.to_numeric(df["is_hit"].astype(object), errors="coerce").astype(float)
    return df


@st.cache_data(show_spinner=False, ttl=3600)
def load_years(years: tuple, columns: tuple | None = None):
    """
    Load & concatenate statcast_raw_<year>.parquet for the given years.

    `columns=None` reads the full shared column set (ALL_COLUMNS); pass a
    narrower tuple if a page only needs a few and wants to save memory.
    Returns (DataFrame, missing_years_list).
    """
    import pyarrow.parquet as pq

    want = list(columns) if columns else ALL_COLUMNS
    dfs, missing = [], []
    for yr in years:
        fpath = DATA_DIR / f"statcast_raw_{yr}.parquet"
        if not fpath.exists():
            missing.append(yr)
            continue
        avail = set(pq.read_schema(fpath).names)
        read_cols = [c for c in want if c in avail]
        df = pd.read_parquet(fpath, columns=read_cols)
        df["year"] = yr
        dfs.append(df)

    if not dfs:
        return pd.DataFrame(), missing

    out = pd.concat(dfs, ignore_index=True)
    nullable = {
        "Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64",
        "Float32", "Float64", "boolean",
    }
    for c in out.columns:
        if out[c].dtype.name in nullable:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    out = _coerce_is_hit(out)
    return out, missing


def discover_available_years() -> list:
    """
    Scan DATA_DIR for statcast_raw_<year>.parquet files that actually
    exist, rather than assuming every year in YEARS_AVAILABLE is present.
    Used to populate the "held-out test year" selector with only real
    options, and to build the leave-one-out training set correctly.
    """
    years = []
    for p in DATA_DIR.glob("statcast_raw_*.parquet"):
        try:
            years.append(int(p.stem.rsplit("_", 1)[-1]))
        except ValueError:
            continue
    return sorted(years)


def derive_batter_team(df: pd.DataFrame) -> pd.DataFrame:
    """
    Statcast doesn't ship a single 'batting team' column. Derive it from
    home_team / away_team + inning_topbot: the away team bats in the top
    of the inning, the home team bats in the bottom.
    Adds a `batter_team` column; no-op (returns df unchanged) if the
    source columns aren't present in these parquet files.
    """
    needed = {"home_team", "away_team", "inning_topbot"}
    if not needed.issubset(df.columns):
        return df
    df = df.copy()
    is_top = df["inning_topbot"].astype(str).str.lower().eq("top")
    df["batter_team"] = df["away_team"].where(is_top, df["home_team"])
    return df

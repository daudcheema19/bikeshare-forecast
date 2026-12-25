"""Map raw trip-history station IDs onto today's GBFS stations.

Divvy changed its station-ID scheme (old: `13137`, `TA1308000006`; new: `CHI00959`), so the
same dock appears under two IDs across the history. Each raw (id, name) pair seen in the
trip files is resolved to a canonical station, trying in order:

  1. short_name  the raw ID equals the GBFS short_name (new-scheme IDs)
  2. name        the raw name equals a GBFS station name (names survived the ID switch)
  3. nearest     the closest GBFS station within MAX_MATCH_M, using the pair's mean
                 classic-bike coordinates (classic bikes report the dock's exact location)
  4. retired     no match: the pair keeps its own key so its history isn't lost

A match more than MAX_SAME_SITE_M from its dock (median classic-bike location) is marked
`moved` and kept separate: the ID or name was reused for a dock somewhere else.

Canonical keys are the GBFS station_id for live stations and `retired:<raw id>` otherwise.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

MAX_MATCH_M = 75.0  # nearest-station matching radius
MAX_SAME_SITE_M = 300.0  # an ID or name match farther than this is a dock that moved
EARTH_M = 6_371_000.0


def norm_name(s: pd.Series) -> pd.Series:
    return s.astype("string").str.lower().str.replace(r"\s+", " ", regex=True).str.strip()


def raw_station_pairs(trips: pd.DataFrame) -> pd.DataFrame:
    """Per (raw id, name): trip count, coordinate sums for the mean, and first/last month seen.

    Run on each month and concatenate; `combine_pairs` merges the monthly aggregates.
    """
    parts = []
    for end in ("start", "end"):
        df = trips[[f"{end}_station_id", f"{end}_station_name", f"{end}_lat", f"{end}_lng", "rideable_type", "started_at"]]
        df = df.dropna(subset=[f"{end}_station_id"])
        df.columns = ["raw_id", "raw_name", "lat", "lng", "rideable_type", "t"]
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df["raw_name"] = df["raw_name"].fillna("")
    classic = df["rideable_type"].astype(str).isin(["classic_bike", "docked_bike"])
    df["c_lat"] = df["lat"].where(classic)
    df["c_lng"] = df["lng"].where(classic)
    df["c_n"] = classic.astype(int)
    g = df.groupby(["raw_id", "raw_name"], observed=True)
    # Medians, not means: a few trips per month carry badly wrong coordinates.
    out = g.agg(
        trips=("lat", "size"),
        lat=("lat", "median"),
        lng=("lng", "median"),
        c_lat=("c_lat", "median"),
        c_lng=("c_lng", "median"),
        c_n=("c_n", "sum"),
        first_seen=("t", "min"),
        last_seen=("t", "max"),
    )
    return out.reset_index()


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    ok = ~np.isnan(values) & (weights > 0)
    if not ok.any():
        return np.nan
    v, w = values[ok], weights[ok]
    order = np.argsort(v)
    cw = np.cumsum(w[order])
    return float(v[order][np.searchsorted(cw, cw[-1] / 2)])


def combine_pairs(monthly: list[pd.DataFrame]) -> pd.DataFrame:
    """Merge monthly aggregates: counts add up, locations are trip-weighted medians of monthly medians."""
    df = pd.concat(monthly, ignore_index=True)
    rows = []
    for (raw_id, raw_name), g in df.groupby(["raw_id", "raw_name"], observed=True, sort=False):
        use_classic = g["c_n"].sum() > 0
        lat_col, lng_col, w = ("c_lat", "c_lng", g["c_n"]) if use_classic else ("lat", "lng", g["trips"])
        rows.append(
            {
                "raw_id": raw_id,
                "raw_name": raw_name,
                "trips": int(g["trips"].sum()),
                "first_seen": g["first_seen"].min(),
                "last_seen": g["last_seen"].max(),
                "lat": weighted_median(g[lat_col].to_numpy(float), w.to_numpy(float)),
                "lng": weighted_median(g[lng_col].to_numpy(float), w.to_numpy(float)),
                "coord_source": "classic" if use_classic else "any",
            }
        )
    return pd.DataFrame(rows)


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_M * np.arcsin(np.sqrt(a))


def resolve(pairs: pd.DataFrame, gbfs_stations: pd.DataFrame) -> pd.DataFrame:
    """Add `station_key`, `method` and `match_m` (distance to the matched dock) to each pair."""
    gs = gbfs_stations.copy()
    gs["station_id"] = gs["station_id"].astype(str)
    gs["lat"] = gs["lat"].astype(float)
    gs["lon"] = gs["lon"].astype(float)

    out = pairs.copy()
    out["station_key"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out["method"] = "retired"

    by_short = gs.dropna(subset=["short_name"]).drop_duplicates("short_name").set_index("short_name")["station_id"]
    hit = out["raw_id"].map(by_short)
    m = hit.notna()
    out.loc[m, "station_key"] = hit[m]
    out.loc[m, "method"] = "short_name"

    # Names are unique for nearly all docks; drop the few ambiguous ones rather than guess.
    gname = norm_name(gs["name"])
    unique_names = gname[~gname.duplicated(keep=False)]
    by_name = pd.Series(gs.loc[unique_names.index, "station_id"].values, index=unique_names.values)
    todo = out["station_key"].isna()
    hit = norm_name(out.loc[todo, "raw_name"]).map(by_name)
    idx = hit[hit.notna()].index
    out.loc[idx, "station_key"] = hit[idx].values
    out.loc[idx, "method"] = "name"

    todo = out["station_key"].isna() & out["lat"].notna()
    if todo.any():
        q = out.loc[todo]
        d = haversine_m(q["lat"].values[:, None], q["lng"].values[:, None], gs["lat"].values[None, :], gs["lon"].values[None, :])
        j = d.argmin(axis=1)
        dist = d[np.arange(len(j)), j]
        near = dist <= MAX_MATCH_M
        idx = q.index[near]
        out.loc[idx, "station_key"] = gs["station_id"].values[j[near]]
        out.loc[idx, "method"] = "nearest"

    # Distance from each pair to the dock it was matched to. Divvy sometimes reuses an ID or
    # name for a dock moved elsewhere; demand there is a different thing, so split it off.
    loc = gs.set_index("station_id")[["lat", "lon"]]
    out["match_m"] = haversine_m(out["lat"], out["lng"], out["station_key"].map(loc["lat"]), out["station_key"].map(loc["lon"]))
    moved = out["match_m"] > MAX_SAME_SITE_M
    out.loc[moved, "station_key"] = pd.NA
    out.loc[moved, "method"] = "moved"

    retired = out["station_key"].isna()
    out.loc[retired, "station_key"] = "retired:" + out.loc[retired, "raw_id"].astype(str) + ":" + out.loc[retired, "raw_name"].astype(str)
    return out


def station_table(resolved: pd.DataFrame, gbfs_stations: pd.DataFrame) -> pd.DataFrame:
    """One row per canonical station, with GBFS attributes for live ones."""
    gs = gbfs_stations.copy()
    gs["station_id"] = gs["station_id"].astype(str)
    g = resolved.groupby("station_key")
    st = pd.DataFrame(
        {
            "trips": g["trips"].sum(),
            "first_seen": g["first_seen"].min(),
            "last_seen": g["last_seen"].max(),
            "raw_ids": g["raw_id"].agg(lambda s: ",".join(sorted(set(map(str, s))))),
        }
    )
    st["trip_lat"] = g.apply(lambda x: weighted_median(x["lat"].to_numpy(float), x["trips"].to_numpy(float)))
    st["trip_lng"] = g.apply(lambda x: weighted_median(x["lng"].to_numpy(float), x["trips"].to_numpy(float)))
    st = st.join(gs.set_index("station_id")[["short_name", "name", "lat", "lon", "capacity"]], how="left")
    st["live"] = st["name"].notna()
    # GBFS lists public racks (lock-up spots with no docks) without a short_name.
    st["kind"] = np.select(
        [~st["live"], st["short_name"].isna() | st["name"].str.contains("public rack", case=False, na=False)],
        ["retired", "public_rack"],
        "dock",
    )
    st["name"] = st["name"].fillna(g["raw_name"].agg(lambda s: s.mode().iat[0]))
    st["lat"] = st["lat"].astype(float).fillna(st["trip_lat"])
    st["lon"] = st["lon"].astype(float).fillna(st["trip_lng"])
    return st.drop(columns=["trip_lat", "trip_lng"]).reset_index().rename(columns={"index": "station_key"})

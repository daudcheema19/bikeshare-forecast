"""Turn trips into departures and arrivals per station per 15-minute bin.

Times stay in the operator's local wall-clock time (how the trip files publish them),
which is also what riders and the calendar features care about.

Output is sparse: only (station, bin) pairs with at least one trip. `densify` fills
in zeros for a chosen set of stations and dates.
"""

from __future__ import annotations

import pandas as pd

BIN = "15min"
ELECTRIC = {"electric_bike", "electric_scooter"}


def clean_trips(trips: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    dur = trips["ended_at"] - trips["started_at"]
    bad_dur = (dur < pd.Timedelta(0)) | (dur > pd.Timedelta(days=1))
    out = trips[~bad_dur]
    return out, {"trips": len(trips), "dropped_bad_duration": int(bad_dur.sum())}


def month_flows(trips: pd.DataFrame, key_map: pd.Series) -> pd.DataFrame:
    """key_map: MultiIndex (raw_id, raw_name) -> station_key."""
    electric = trips["rideable_type"].astype(str).isin(ELECTRIC)
    parts = []
    for end, time_col, kind in (("start", "started_at", "dep"), ("end", "ended_at", "arr")):
        df = pd.DataFrame(
            {
                "raw_id": trips[f"{end}_station_id"],
                "raw_name": trips[f"{end}_station_name"].fillna(""),
                "bin": trips[time_col].dt.floor(BIN),
                "e": electric.astype("int32"),
            }
        ).dropna(subset=["raw_id"])
        idx = pd.MultiIndex.from_arrays([df["raw_id"], df["raw_name"]])
        df["station_key"] = key_map.reindex(idx).values
        if df["station_key"].isna().any():
            raise ValueError(f"{df['station_key'].isna().sum()} {end} stations missing from key_map")
        g = df.groupby(["station_key", "bin"], observed=True)["e"].agg(["size", "sum"])
        g.columns = [kind, f"{kind}_e"]
        parts.append(g)
    flows = pd.concat(parts, axis=1).fillna(0).astype("int16").reset_index()
    return flows


def combine(monthly: list[pd.DataFrame]) -> pd.DataFrame:
    # A trip that starts in one month's file can end in the next month's bin, so sum overlaps.
    df = pd.concat(monthly, ignore_index=True)
    return df.groupby(["station_key", "bin"], observed=True).sum().astype("int16").reset_index()


def densify(flows: pd.DataFrame, station_keys, start, end) -> pd.DataFrame:
    """Every (station, bin) for the given stations in [start, end), zero-filled."""
    bins = pd.date_range(start, end, freq=BIN, inclusive="left")
    idx = pd.MultiIndex.from_product([pd.Index(station_keys, name="station_key"), pd.Index(bins, name="bin")])
    f = flows[flows["station_key"].isin(station_keys) & (flows["bin"] >= bins[0]) & (flows["bin"] <= bins[-1])]
    # Fall-back DST night repeats an hour of wall-clock time; its trips land in the same bins.
    f = f.groupby(["station_key", "bin"], observed=True).sum()
    return f.reindex(idx, fill_value=0).astype("int16").reset_index()

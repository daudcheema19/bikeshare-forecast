"""Build the model-ready training table from 15-minute station flows.

Each row is a forecast issued at the start of bin t for one station. Targets are the
departures and arrivals in the next h bins (h = 1, 2, 4: 15, 30, 60 minutes).

Features fall into two groups, because the live system only sees GBFS snapshots
(bike counts every few minutes), not individual trips:

  LIVE_FEATURES  computable in production from GBFS, the calendar and a weather forecast.
                 `net_*` are arrivals minus departures, which a live system approximates
                 from changes in the bike count (rebalancing trucks add noise there).
  TRIP_FEATURES  recent gross departures and arrivals. Only known from trip files, so they
                 are kept for analysis (how much would trip-level data help?) and not for
                 the deployed model.

`profile_*` is the station's mean flow for that day type and time of day, computed on the
training split only so validation and test rows never see their own targets. Train rows get
a leave-one-out mean (their own day removed) for the same reason.

Work is done on (stations x bins) NumPy arrays, a batch of stations at a time, which keeps
memory bounded and avoids slow per-station pandas shifts.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import holidays as holidays_lib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import coldstart
from .flows import BIN

BINS_PER_DAY = 96
HORIZONS = (1, 2, 4)
CLOSED_RUN_DAYS = 7  # this many consecutive days with no trips means the station was out

WEATHER_COLS = ["temperature_2m", "apparent_temperature", "precipitation", "rain", "snowfall", "wind_speed_10m", "cloud_cover"]
CALENDAR_FEATURES = ["bin_of_day", "hour", "dow", "is_weekend", "is_holiday", "month", "day_of_year"]
STATION_FEATURES = ["lat", "lon", "capacity"]
PROFILE_FEATURES = [f"profile_{k}_h{h}" for k in ("dep", "arr") for h in HORIZONS]
NBR_FEATURES = [f"nbr_{c}" for c in PROFILE_FEATURES]
CONTEXT_FEATURES = coldstart.CONTEXT_FEATURES
LIVE_FEATURES = (
    CALENDAR_FEATURES
    + STATION_FEATURES
    + PROFILE_FEATURES
    + NBR_FEATURES
    + CONTEXT_FEATURES
    + WEATHER_COLS
    + ["precip_prev_3h", "net_15m", "net_1h", "net_3h"]
)
TRIP_FEATURES = ["dep_15m", "arr_15m", "dep_1h", "arr_1h"]
TARGETS = [f"{k}_h{h}" for k in ("dep", "arr") for h in HORIZONS]


@dataclass(frozen=True)
class Split:
    val_start: str
    test_start: str

    def label(self, t: pd.DatetimeIndex) -> np.ndarray:
        return np.select([t < pd.Timestamp(self.val_start), t < pd.Timestamp(self.test_start)], ["train", "val"], "test")


@dataclass(frozen=True)
class Holdout:
    """Test is [test_start, test_end); every other day is train. For a system whose only
    trustworthy 15-minute month sits in the middle of its history."""

    test_start: str
    test_end: str

    def label(self, t: pd.DatetimeIndex) -> np.ndarray:
        test = (t >= pd.Timestamp(self.test_start)) & (t < pd.Timestamp(self.test_end))
        return np.where(test, "test", "train")


def smooth_hourly(x: np.ndarray) -> np.ndarray:
    """What a trip file with times rounded to the nearest hour shows: each hour's flow
    (the four bins from :30 before to :30 after) spread evenly over those four bins.
    Blocks are bins [4k-2, 4k+2); idempotent, so already-rounded data passes through."""
    s, t = x.shape
    padded = np.zeros((s, t + 4), dtype=np.float64)
    padded[:, 2 : t + 2] = x
    blocks = padded.reshape(s, -1, 4).sum(axis=2) / 4  # block k covers original bins 4k-2 .. 4k+1
    return np.repeat(blocks, 4, axis=1)[:, 2 : t + 2].astype(np.float32)


def window_sum(x: np.ndarray, start: int, length: int) -> np.ndarray:
    """out[:, t] = sum of x[:, t+start : t+start+length], NaN where the window leaves the array."""
    s, t = x.shape
    c = np.zeros((s, t + 1), dtype=np.float64)
    np.cumsum(x, axis=1, out=c[:, 1:])
    out = np.full((s, t), np.nan, dtype=np.float32)
    lo = np.arange(t) + start
    hi = lo + length
    ok = (lo >= 0) & (hi <= t)
    out[:, ok] = (c[:, hi[ok]] - c[:, lo[ok]]).astype(np.float32)
    return out


def active_mask(dep: np.ndarray, arr: np.ndarray, n_days: int) -> np.ndarray:
    """(stations, bins) bool: between first and last trip, outside closures of CLOSED_RUN_DAYS+."""
    daily = (dep + arr).reshape(dep.shape[0], n_days, BINS_PER_DAY).sum(axis=2) > 0
    active_day = np.zeros_like(daily)
    for i, row in enumerate(daily):
        days = np.flatnonzero(row)
        if len(days) == 0:
            continue
        a = np.zeros(n_days, dtype=bool)
        a[days[0] : days[-1] + 1] = True
        # knock out long zero runs inside the active span
        run_start = None
        for d in range(days[0], days[-1] + 2):
            zero = d <= days[-1] and not row[d]
            if zero and run_start is None:
                run_start = d
            elif not zero and run_start is not None:
                if d - run_start >= CLOSED_RUN_DAYS:
                    a[run_start:d] = False
                run_start = None
        active_day[i] = a
    return np.repeat(active_day, BINS_PER_DAY, axis=1)


def calendar(bins: pd.DatetimeIndex, country: str = "US", subdiv: str | None = None) -> pd.DataFrame:
    years = range(bins[0].year, bins[-1].year + 1)
    hol = holidays_lib.country_holidays(country, subdiv=subdiv, years=years)
    is_hol = np.array([d in hol for d in bins.date])
    dow = bins.day_of_week.values
    return pd.DataFrame(
        {
            "bin_of_day": ((bins.hour * 60 + bins.minute) // 15).values.astype(np.int16),
            "hour": bins.hour.values.astype(np.int16),
            "dow": dow.astype(np.int16),
            "is_weekend": (dow >= 5).astype(np.int8),
            "is_holiday": is_hol.astype(np.int8),
            "month": bins.month.values.astype(np.int16),
            "day_of_year": bins.day_of_year.values.astype(np.int16),
        }
    )


def weather_per_bin(weather: pd.DataFrame, bins: pd.DatetimeIndex) -> pd.DataFrame:
    w = weather.set_index("hour").sort_index()
    full = w.reindex(pd.date_range(bins[0].floor("h") - pd.Timedelta(hours=3), bins[-1].ceil("h"), freq="h"))
    full = full.interpolate(limit=3)  # spring-forward night skips an hour
    prev3 = full["precipitation"].rolling(3).sum().shift(1)
    hours = bins.floor("h")
    out = full.reindex(hours)[WEATHER_COLS].reset_index(drop=True).astype(np.float32)
    out["precip_prev_3h"] = prev3.reindex(hours).values.astype(np.float32)
    return out


def batch_flows(bkeys, groups, pos, n_t) -> dict[str, np.ndarray]:
    arrays = {k: np.zeros((len(bkeys), n_t), dtype=np.float32) for k in ("dep", "arr", "dep_e", "arr_e")}
    for i, key in enumerate(bkeys):
        g = groups.get(key)
        if g is None:
            continue
        ti = pos.reindex(g["bin"]).values
        for k in arrays:
            arrays[k][i, ti] = g[k].values
    return arrays


def profile_sums(y: np.ndarray, a: np.ndarray, daytype: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """y, a: (stations, days, bins). Sum and count of y over active days, per day type."""
    tot = np.zeros((y.shape[0], 2, BINS_PER_DAY), dtype=np.float64)
    cnt = np.zeros_like(tot)
    for dt in (0, 1):
        sel = a & (daytype == dt)[None, :, None] & ~np.isnan(y)
        tot[:, dt, :] = np.where(sel, y, 0).sum(axis=1)
        cnt[:, dt, :] = sel.sum(axis=1)
    return tot, cnt


def station_profiles(keys, groups, pos, n_t, n_days, is_train_day, daytype, batch, hourly=False):
    """Training-period mean profile per station: name -> (stations, 2, 96), and each
    station's number of active training days. hourly: build it from hour-rounded flows."""
    profiles = {c: np.full((len(keys), 2, BINS_PER_DAY), np.nan, dtype=np.float32) for c in PROFILE_FEATURES}
    train_days = np.zeros(len(keys), dtype=int)
    for b0 in range(0, len(keys), batch):
        bkeys = keys[b0 : b0 + batch]
        arrays = batch_flows(bkeys, groups, pos, n_t)
        active = active_mask(arrays["dep"], arrays["arr"], n_days)
        a = active.reshape(len(bkeys), n_days, BINS_PER_DAY) & is_train_day[None, :, None]
        train_days[b0 : b0 + len(bkeys)] = a[:, :, 0].sum(axis=1)
        for h in HORIZONS:
            for k in ("dep", "arr"):
                x = smooth_hourly(arrays[k]) if hourly else arrays[k]
                y = window_sum(x, 0, h).reshape(len(bkeys), n_days, BINS_PER_DAY)
                tot, cnt = profile_sums(y, a, daytype)
                profiles[f"profile_{k}_h{h}"][b0 : b0 + len(bkeys)] = np.divide(
                    tot, cnt, out=np.full_like(tot, np.nan), where=cnt > 0
                )
    return profiles, train_days


def build(
    flows: pd.DataFrame,
    stations: pd.DataFrame,
    weather: pd.DataFrame,
    start: str,
    end: str,
    split: Split,
    out_dir: Path,
    batch: int = 25,
    stride: int = 1,
    all_docks: pd.DataFrame | None = None,
    profile_hourly: bool = False,
    holidays: tuple[str, str | None] = ("US", None),
) -> dict:
    """Write one Parquet file per split under out_dir. Returns row counts.

    stride: keep every `stride`-th issue time (1 = every 15 minutes).
    all_docks: every live dock (lat, lon, capacity), for network-density context; defaults
    to `stations`.
    profile_hourly: build profiles from flows rounded to the hour, as a system that only
    publishes hour-rounded trips would have to. Targets stay at 15-minute resolution.
    holidays: (country, subdivision) for the holiday flag.
    """
    bins = pd.date_range(start, end, freq=BIN, inclusive="left")
    n_t, n_days = len(bins), len(bins) // BINS_PER_DAY
    assert n_t == n_days * BINS_PER_DAY, "start and end must be midnights"

    cal = calendar(bins, *holidays)
    wx = weather_per_bin(weather, bins)
    split_label = split.label(bins)
    is_train_day = (split_label == "train").reshape(n_days, BINS_PER_DAY)[:, 0]
    daytype = ((cal["is_weekend"] | cal["is_holiday"]).values.reshape(n_days, BINS_PER_DAY)[:, 0]).astype(int)
    keep_t = np.zeros(n_t, dtype=bool)
    keep_t[::stride] = True

    st = stations.set_index("station_key")
    keys = list(st.index)
    pos = pd.Series(np.arange(n_t), index=bins)
    f = flows[flows["station_key"].isin(keys) & (flows["bin"] >= bins[0]) & (flows["bin"] <= bins[-1])]
    f = f.groupby(["station_key", "bin"], observed=True).sum().reset_index()
    groups = dict(tuple(f.groupby("station_key", observed=True)))

    # Cold-start priors: neighbours' training-period profiles and location context.
    profiles, train_days = station_profiles(keys, groups, pos, n_t, n_days, is_train_day, daytype, batch, profile_hourly)
    nbr_idx, nbr_dist = coldstart.neighbour_index(st["lat"].values, st["lon"].values, train_days)
    nbr = coldstart.neighbour_profiles(profiles, nbr_idx, nbr_dist)
    ctx = coldstart.context(st, st if all_docks is None else all_docks, nbr_dist)

    out_dir.mkdir(parents=True, exist_ok=True)
    writers: dict[str, pq.ParquetWriter] = {}
    counts = {"train": 0, "val": 0, "test": 0}
    try:
        for b0 in range(0, len(keys), batch):
            bkeys = keys[b0 : b0 + batch]
            arrays = batch_flows(bkeys, groups, pos, n_t)
            dep, arr = arrays["dep"], arrays["arr"]
            net = arr - dep

            cols: dict[str, np.ndarray] = {}
            for h in HORIZONS:
                cols[f"dep_h{h}"] = window_sum(dep, 0, h)
                cols[f"arr_h{h}"] = window_sum(arr, 0, h)
            cols["net_15m"] = window_sum(net, -1, 1)
            cols["net_1h"] = window_sum(net, -4, 4)
            cols["net_3h"] = window_sum(net, -12, 12)
            cols["dep_15m"] = window_sum(dep, -1, 1)
            cols["arr_15m"] = window_sum(arr, -1, 1)
            cols["dep_1h"] = window_sum(dep, -4, 4)
            cols["arr_1h"] = window_sum(arr, -4, 4)

            active = active_mask(dep, arr, n_days)
            src = {"dep": smooth_hourly(dep), "arr": smooth_hourly(arr)} if profile_hourly else {"dep": dep, "arr": arr}
            # profile: mean target per (station, daytype, bin of day) over active train days
            for h in HORIZONS:
                for k in ("dep", "arr"):
                    y = window_sum(src[k], 0, h).reshape(len(bkeys), n_days, BINS_PER_DAY)
                    a = active.reshape(len(bkeys), n_days, BINS_PER_DAY) & is_train_day[None, :, None]
                    tot, cnt = profile_sums(y, a, daytype)
                    tot_t, cnt_t = tot[:, daytype, :], cnt[:, daytype, :]  # (stations, days, bins)
                    # Leave-one-out on train rows, so a row never sees its own target.
                    own = a & ~np.isnan(y)
                    tot_t = tot_t - np.where(own, y, 0)
                    cnt_t = cnt_t - own
                    prof = np.divide(tot_t, cnt_t, out=np.full_like(tot_t, np.nan), where=cnt_t > 0)
                    cols[f"profile_{k}_h{h}"] = prof.astype(np.float32).reshape(len(bkeys), n_t)
                    # Neighbours' full training-period mean. On train rows it includes the
                    # neighbours' same-day flows, ~1/400 of each mean: negligible.
                    nb = nbr[f"profile_{k}_h{h}"][b0 : b0 + len(bkeys)]
                    cols[f"nbr_profile_{k}_h{h}"] = nb[:, daytype, :].reshape(len(bkeys), n_t)

            valid = active & keep_t[None, :] & ~np.isnan(cols[f"dep_h{max(HORIZONS)}"]) & ~np.isnan(cols["net_3h"])
            si, ti = np.nonzero(valid)
            frame = {
                "station_key": np.asarray(bkeys, dtype=object)[si],
                "bin": bins.values[ti],
                "split": split_label[ti],
            }
            for c in CALENDAR_FEATURES:
                frame[c] = cal[c].values[ti]
            for c in STATION_FEATURES:
                frame[c] = st.loc[bkeys, c].astype(np.float32).values[si]
            for c in CONTEXT_FEATURES:
                frame[c] = ctx.loc[bkeys, c].values[si]
            for c in list(wx.columns):
                frame[c] = wx[c].values[ti]
            int_cols = set(TARGETS) | set(TRIP_FEATURES) | {"net_15m", "net_1h", "net_3h"}
            for c, v in cols.items():
                frame[c] = v[si, ti].astype(np.int16) if c in int_cols else v[si, ti]
            df = pd.DataFrame(frame)
            for name, part in df.groupby("split"):
                table = pa.Table.from_pandas(part.drop(columns="split"), preserve_index=False)
                if name not in writers:
                    writers[name] = pq.ParquetWriter(out_dir / f"{name}.parquet", table.schema, compression="zstd")
                writers[name].write_table(table)
                counts[name] += len(part)
    finally:
        for w in writers.values():
            w.close()
    return counts

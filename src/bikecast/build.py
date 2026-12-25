"""Build the training data for one system from its trip history.

  python -m bikecast.build divvy --start 2023-01-01 --end 2026-12-01
  python -m bikecast.build divvy --profile-hourly --name divvy-hourly   # for transfer to Mobi

Steps, each cached under data/prep/<system>/ (pass --force to redo):
  1. stations   resolve every raw trip station onto today's GBFS stations
  2. flows      departures and arrivals per station per 15 minutes
  3. weather    hourly Open-Meteo history at the system's centre
  4. features   model-ready train / val / test Parquet files in data/features/<system>/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import features, flows, stations, weather
from .collect import collect
from .systems import SYSTEMS

# Chronological split: test covers the latest full summer, the season that matters most.
SPLIT = features.Split(val_start="2025-11-01", test_start="2026-05-01")
MIN_TRIPS_PER_DAY = 1.0  # docks quieter than this have too little signal to learn from


def months_between(start: str, end: str) -> list[str]:
    last = (pd.Timestamp(end) - pd.Timedelta(days=1)).strftime("%Y-%m")
    return [p.strftime("%Y%m") for p in pd.period_range(start[:7], last, freq="M")]


def load_month(root: Path, system: str, yyyymm: str) -> pd.DataFrame:
    df = pd.read_parquet(root / "trips" / system / f"{yyyymm}.parquet")
    df, _ = flows.clean_trips(df)
    return df


def latest_gbfs_stations(root: Path, system: str) -> pd.DataFrame:
    files = sorted((root / "stations" / system).glob("*.csv.gz"))
    if not files:
        collect(system, root)
        files = sorted((root / "stations" / system).glob("*.csv.gz"))
    return pd.read_csv(files[-1], dtype={"station_id": str, "short_name": str})


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("system", choices=[s for s, c in SYSTEMS.items() if c["trips"]])
    p.add_argument("--start", default="2023-01-01")
    p.add_argument("--end", default="2026-12-01", help="exclusive, a midnight")
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--stride", type=int, default=1, help="keep every n-th 15-minute issue time")
    p.add_argument("--force", action="store_true")
    p.add_argument("--profile-hourly", action="store_true", help="profiles from hour-rounded flows")
    p.add_argument("--name", help="output name under features/ (default: the system)")
    a = p.parse_args(argv)

    prep = a.root / "prep" / a.system
    prep.mkdir(parents=True, exist_ok=True)
    months = months_between(a.start, a.end)
    report: dict = {"system": a.system, "start": a.start, "end": a.end, "months": len(months)}

    # 1. stations
    gbfs = latest_gbfs_stations(a.root, a.system)
    pairs_path, st_path = prep / "station_pairs.parquet", prep / "stations.parquet"
    if a.force or not st_path.exists():
        monthly = []
        for m in months:
            monthly.append(stations.raw_station_pairs(load_month(a.root, a.system, m)))
            print(f"pairs {m}", flush=True)
        pairs = stations.resolve(stations.combine_pairs(monthly), gbfs)
        pairs.to_parquet(pairs_path, index=False)
        stations.station_table(pairs, gbfs).to_parquet(st_path, index=False)
    pairs = pd.read_parquet(pairs_path)
    st = pd.read_parquet(st_path)
    by_method = pairs.groupby("method")["trips"].sum()
    report["station_matching"] = {
        "trip_endpoints_by_method": (by_method / by_method.sum()).round(4).to_dict(),
        "raw_pairs_by_method": pairs["method"].value_counts().to_dict(),
        "match_distance_m_p95_by_method": pairs.groupby("method")["match_m"].quantile(0.95).round(1).to_dict(),
        "stations_by_kind": st["kind"].value_counts().to_dict(),
    }

    # 2. flows
    flows_path = prep / "flows_15min.parquet"
    if a.force or not flows_path.exists():
        key_map = pairs.set_index(["raw_id", "raw_name"])["station_key"]
        monthly, dropped, total = [], 0, 0
        for m in months:
            raw = pd.read_parquet(a.root / "trips" / a.system / f"{m}.parquet")
            clean, info = flows.clean_trips(raw)
            dropped += info["dropped_bad_duration"]
            total += info["trips"]
            monthly.append(flows.month_flows(clean, key_map))
            print(f"flows {m}", flush=True)
        fl = flows.combine(monthly)
        fl.to_parquet(flows_path, index=False)
        report["trips"] = {"total": int(total), "dropped_bad_duration": int(dropped)}
    fl = pd.read_parquet(flows_path)

    # 3. weather
    wx_path = prep / "weather_hourly.parquet"
    if a.force or not wx_path.exists():
        docks = st[st["kind"] == "dock"]
        last_day = (pd.Timestamp(a.end) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        wx = weather.hourly(docks["lat"].median(), docks["lon"].median(), a.start, last_day, SYSTEMS[a.system]["tz"])
        wx.to_parquet(wx_path, index=False)
    wx = pd.read_parquet(wx_path)

    # 4. features, for live docks with enough traffic
    days = (pd.Timestamp(a.end) - pd.Timestamp(a.start)).days
    model_st = st[(st["kind"] == "dock") & (st["trips"] / days >= MIN_TRIPS_PER_DAY)]
    report["model_stations"] = int(len(model_st))
    report["model_station_share_of_trip_endpoints"] = round(float(model_st["trips"].sum() / st["trips"].sum()), 4)
    out = a.root / "features" / (a.name or a.system)
    all_docks = st[st["kind"] == "dock"]
    report["profile_hourly"] = a.profile_hourly
    report["rows"] = features.build(
        fl, model_st, wx, a.start, a.end, SPLIT, out, stride=a.stride, all_docks=all_docks, profile_hourly=a.profile_hourly
    )
    report["split"] = {"val_start": SPLIT.val_start, "test_start": SPLIT.test_start}
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

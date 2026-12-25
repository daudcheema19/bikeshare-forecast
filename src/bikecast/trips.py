"""Download monthly trip histories and convert them to Parquet.

Divvy (from 2020-04) and Citi Bike (from 2024-01 as monthly files) share Lyft's
trip schema, so one reader handles both. A monthly zip may hold several CSVs.

Usage:
  python -m bikecast.trips divvy 2026-01 2026-11
  python -m bikecast.trips citibike 2026-11
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from .gbfs import USER_AGENT
from .systems import SYSTEMS

TRIP_COLUMNS = {
    "ride_id": "string",
    "rideable_type": "category",
    "started_at": "datetime64[ns]",
    "ended_at": "datetime64[ns]",
    "start_station_name": "string",
    "start_station_id": "string",
    "end_station_name": "string",
    "end_station_id": "string",
    "start_lat": "float64",
    "start_lng": "float64",
    "end_lat": "float64",
    "end_lng": "float64",
    "member_casual": "category",
}


def months(start: str, end: str) -> list[str]:
    return [p.strftime("%Y%m") for p in pd.period_range(start, end, freq="M")]


def download(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)
    return dest


def read_trip_zip(path: Path) -> pd.DataFrame:
    frames = []
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX")]
        if not names:
            raise ValueError(f"no CSV files in {path}")
        for name in sorted(names):
            with zf.open(name) as f:
                frames.append(
                    pd.read_csv(f, usecols=list(TRIP_COLUMNS), dtype=str, keep_default_na=True)
                )
    df = pd.concat(frames, ignore_index=True)
    for col, dtype in TRIP_COLUMNS.items():
        if dtype.startswith("datetime"):
            df[col] = pd.to_datetime(df[col], format="mixed")
        else:
            df[col] = df[col].astype(dtype)
    return df


def fetch_month(system: str, yyyymm: str, root: Path) -> Path:
    template = SYSTEMS[system]["trips"]
    if template is None:
        raise ValueError(f"{system} has no published trip history")
    out = root / "trips" / system / f"{yyyymm}.parquet"
    if out.exists():
        return out
    zip_path = download(template.format(yyyymm=yyyymm), root / "raw" / system / f"{yyyymm}.zip")
    df = read_trip_zip(zip_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return out


def main(argv: list[str] | None = None) -> int:
    with_trips = [s for s, cfg in SYSTEMS.items() if cfg["trips"]]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("system", choices=with_trips)
    parser.add_argument("start", help="first month, YYYY-MM")
    parser.add_argument("end", nargs="?", help="last month, YYYY-MM (default: start)")
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args(argv)

    for yyyymm in months(args.start, args.end or args.start):
        path = fetch_month(args.system, yyyymm, args.root)
        n = len(pd.read_parquet(path, columns=["ride_id"]))
        print(f"{args.system} {yyyymm}: {n:,} trips -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

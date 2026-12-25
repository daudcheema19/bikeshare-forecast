"""Poll GBFS feeds and write one immutable gzipped CSV per snapshot.

Layout:
  data/snapshots/<system>/<YYYY>/<MM>/<DD>/<HHMMSS>Z.csv.gz   station status
  data/stations/<system>/<YYYY-MM-DD>.csv.gz                  station info, once a day

One file per snapshot means a run never rewrites an earlier file, so a missed or
duplicated run can't corrupt history, and git stores each file once.

Usage:
  python -m bikecast.collect                 # all systems
  python -m bikecast.collect mobi divvy      # some systems
"""

from __future__ import annotations

import argparse
import csv
import gzip
import sys
from datetime import datetime, timezone
from pathlib import Path

from .gbfs import STATION_COLUMNS, STATUS_COLUMNS, snapshot
from .systems import SYSTEMS


def write_csv_gz(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def collect(system: str, root: Path) -> tuple[Path, int]:
    cfg = SYSTEMS[system]
    now = datetime.now(timezone.utc)
    stations_path = root / "stations" / system / f"{now:%Y-%m-%d}.csv.gz"
    snap = snapshot(system, cfg["gbfs"], with_stations=not stations_path.exists())

    status_path = root / "snapshots" / system / f"{now:%Y/%m/%d/%H%M%S}Z.csv.gz"
    write_csv_gz(status_path, STATUS_COLUMNS, snap.status)
    if snap.stations:
        write_csv_gz(stations_path, STATION_COLUMNS, snap.stations)
    return status_path, len(snap.status)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("systems", nargs="*", default=list(SYSTEMS), choices=list(SYSTEMS))
    parser.add_argument("--root", type=Path, default=Path("data"))
    args = parser.parse_args(argv)

    failed = 0
    for system in args.systems:
        try:
            path, n = collect(system, args.root)
            print(f"{system}: {n} stations -> {path}")
        except Exception as err:  # keep going so one bad feed doesn't block the others
            failed += 1
            print(f"{system}: FAILED: {err}", file=sys.stderr)
    return 1 if failed == len(args.systems) else 0


if __name__ == "__main__":
    sys.exit(main())

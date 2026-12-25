"""Does a model trained on Chicago forecast Vancouver?

  python -m bikecast.transfer build      # Mobi feature table from its trip history
  python -m bikecast.transfer evaluate   # score the Divvy models trained for transfer
  python -m bikecast.transfer scale      # Vancouver level correction from the latest month

Mobi's trip files round times to the hour, so they can't supply 15-minute targets, except
May 2025, which kept exact times. That month is the test set. Every other month (hour-rounded)
only feeds the station profiles, which is all the deployed model needs from history.

The models come from `bikecast.build divvy --profile-hourly --name divvy-hourly` and
`bikecast.model divvy-hourly --exclude lat,lon --live-only`: profiles built the way Mobi's
must be, and no coordinates, which mean nothing outside Chicago.

Level correction. The models under-forecast Vancouver in some months and over-forecast in
others (Chicago's seasons are not Vancouver's). Trip times are rounded to the nearest hour,
so the trips labelled hour H are exactly those in [H-30, H+30): the 60-minute target of a
forecast issued at H-30. That gives exact 60-minute targets in every month, not only May 2025.
The live forecasts multiply by 1 + SHRINK * (ratio - 1), where ratio is actual / forecast
trips in the latest published month. Chosen on 2026 (each month corrected with an earlier
month's ratio): half strength beat none and full strength at one- and two-month lags.

Nothing per station is written outside data/ (the trip data licence allows analyses, not
republishing): the report holds aggregate scores only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import features, mobi_trips, weather
from .build import MIN_TRIPS_PER_DAY, latest_gbfs_stations
from .features import HORIZONS, TARGETS
from .model import COVERAGES, PROFILE_FLOOR, Z, coverage_and_width, integer_band, scores
from .systems import SYSTEMS

START, END = "2025-01-01", "2026-12-01"
TEST = features.Holdout("2025-05-01", "2025-06-01")
HOLIDAYS = ("CA", "BC")
MODEL_NAME = "divvy-hourly"
SHRINK = 0.5


def mobi_flows(root: Path, gbfs: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    trips = mobi_trips.load(root)
    trips = trips[(trips["departed_at"] >= START) & (trips["departed_at"] < END)]
    trips, match = mobi_trips.fill_station_ids(trips, gbfs)
    trips, cleaned = mobi_trips.clean(trips)
    in_gbfs = {s: round(float(trips[f"{s}_id"].isin(gbfs["station_id"]).mean()), 4) for s in ("start", "end")}
    return mobi_trips.flows(trips, gbfs["station_id"]), {"name_matching": match, "cleaning": cleaned, "share_at_current_stations": in_gbfs}


def build(root: Path) -> dict:
    gbfs = latest_gbfs_stations(root, "mobi")
    st = gbfs.rename(columns={"station_id": "station_key"})[["station_key", "name", "lat", "lon", "capacity"]]
    prep = root / "prep" / "mobi"
    prep.mkdir(parents=True, exist_ok=True)
    fl, report = mobi_flows(root, gbfs)
    fl.to_parquet(prep / "flows_15min.parquet", index=False)

    wx_path = prep / "weather_hourly.parquet"
    if not wx_path.exists():
        last_day = (pd.Timestamp(END) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        weather.hourly(st["lat"].median(), st["lon"].median(), START, last_day, SYSTEMS["mobi"]["tz"]).to_parquet(wx_path, index=False)
    wx = pd.read_parquet(wx_path)

    days = (pd.Timestamp(END) - pd.Timestamp(START)).days
    trips_per_station = fl.groupby("station_key")[["dep", "arr"]].sum().sum(axis=1)
    busy = trips_per_station[trips_per_station / days >= MIN_TRIPS_PER_DAY].index
    model_st = st[st["station_key"].isin(busy)]
    report["model_stations"] = int(len(model_st))
    out = root / "features" / "mobi"
    report["rows"] = features.build(
        fl, model_st, wx, START, END, TEST, out, all_docks=st, profile_hourly=True, holidays=HOLIDAYS
    )
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def load_models(root: Path) -> dict[str, lgb.Booster]:
    return {t: lgb.Booster(model_file=str(root / "models" / MODEL_NAME / f"{t}__live.txt")) for t in TARGETS}


def month_ratio(root: Path, month: str, models: dict[str, lgb.Booster]) -> dict:
    """Actual / forecast trips over a month's forecasts issued at :30 (exact 60-minute targets)."""
    lo = pd.Timestamp(month)
    hi = lo + pd.offsets.MonthBegin(1)
    rows = pq.read_table(root / "features" / "mobi" / "train.parquet", filters=[("bin", ">=", lo), ("bin", "<", hi)]).to_pandas()
    rows = rows[rows["bin"].dt.minute == 30]
    y = p = 0.0
    for k in ("dep", "arr"):
        m = models[f"{k}_h{max(HORIZONS)}"]
        y += float(rows[f"{k}_h{max(HORIZONS)}"].sum())
        p += float(m.predict(rows[m.feature_name()], num_threads=0).sum())
    ratio = y / p
    return {"month": month, "rows": len(rows), "ratio": round(ratio, 4), "scale": round(1 + SHRINK * (ratio - 1), 4)}


def scale(root: Path, reports: Path) -> dict:
    month = pd.Period(max(mobi_trips.DRIVE_IDS), freq="M").strftime("%Y-%m")
    res = month_ratio(root, month, load_models(root)) | {"shrink": SHRINK}
    out = reports / "mobi"
    out.mkdir(parents=True, exist_ok=True)
    (out / "scale.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def evaluate(root: Path, reports: Path) -> dict:
    test = pd.read_parquet(root / "features" / "mobi" / "test.parquet")
    models = load_models(root)
    preds = {t: m.predict(test[m.feature_name()], num_threads=0) for t, m in models.items()}
    # The correction live forecasts would have used in May 2025: April's ratio.
    corr = month_ratio(root, "2025-04", models)
    res: dict = {"test": f"{TEST.test_start} to {TEST.test_end} (exact trip times)", "rows": len(test), "stations": int(test["station_key"].nunique()), "targets": {}}
    for t in TARGETS:
        y, pred, prof = test[t].values, preds[t], test[f"profile_{t}"].values
        has = ~np.isnan(prof)
        res["targets"][t] = {
            "mean_actual": round(float(y.mean()), 4),
            "mean_forecast": round(float(pred.mean()), 4),
            "model": scores(y, pred),
            "model_corrected": scores(y, pred * corr["scale"]),
            "zero": scores(y, np.zeros(len(y)), deviance=False),
            "profile_rows": {
                "share": round(float(has.mean()), 4),
                "model": scores(y[has], pred[has]),
                "profile": scores(y[has], np.maximum(prof[has], PROFILE_FLOOR)),
            },
        }
        print(t, res["targets"][t], flush=True)
    res["correction"] = corr
    res["net_flow_intervals_poisson"] = {}
    for h in HORIZONS:
        la, ld = preds[f"arr_h{h}"] * corr["scale"], preds[f"dep_h{h}"] * corr["scale"]
        y_net = (test[f"arr_h{h}"].values - test[f"dep_h{h}"].values).astype(float)
        mean, sd = la - ld, np.sqrt(la + ld)
        res["net_flow_intervals_poisson"][f"{15 * h}min"] = {
            f"{int(c * 100)}%": coverage_and_width(y_net, *integer_band(mean, sd, Z[c])) for c in COVERAGES
        }
    out = reports / "mobi"
    out.mkdir(parents=True, exist_ok=True)
    (out / "transfer.json").write_text(json.dumps(res, indent=2))
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("step", choices=["build", "evaluate", "scale"])
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--reports", type=Path, default=Path("reports"))
    a = p.parse_args(argv)
    res = {"build": build, "evaluate": evaluate, "scale": scale}[a.step](*((a.root,) if a.step == "build" else (a.root, a.reports)))
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

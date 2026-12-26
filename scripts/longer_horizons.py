"""Can the forecast reach 3 and 6 hours? An experiment, separate from the live model.

  uv run python scripts/longer_horizons.py build-chicago | build-vancouver | train TARGET | evaluate

Same method as the live model (Chicago trips, transferred to Vancouver through each station's usual
pattern), with two changes: targets over the next 3 and 6 hours, and the weather for the hours ahead.

Vancouver test: May to November 2026. Trip times are rounded to the nearest hour, so forecasts issued at
half past have exact 3- and 6-hour totals. Profiles come only from the months before the test. The weather
ahead is taken from forecasts issued a day earlier, which is harsher than the few hours' notice a live run has.
"""

import json
import sys
import urllib.parse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from bikecast import features, model, transfer, weather
from bikecast.build import MIN_TRIPS_PER_DAY, SPLIT, latest_gbfs_stations
from bikecast.gbfs import fetch_json
from bikecast.model import PROFILE_FLOOR, Z, coverage_and_width, integer_band, poisson_deviance

ROOT = Path("data")
NEW = (12, 24)  # 15-minute bins: 3 and 6 hours
TEST = features.Holdout("2026-05-01", "2026-12-01")
AHEAD = {"temperature_2m": "mean", "apparent_temperature": "mean", "precipitation": "sum", "wind_speed_10m": "mean"}

# Point the shared feature builder at the longer horizons (60 minutes stays, as a feature and a check).
features.HORIZONS = (4, *NEW)
features.PROFILE_FEATURES = [f"profile_{k}_h{h}" for k in ("dep", "arr") for h in features.HORIZONS]
features.TARGETS = [f"{k}_h{h}" for k in ("dep", "arr") for h in features.HORIZONS]
model.PROFILE_FEATURES = features.PROFILE_FEATURES
NBR = [f"nbr_{c}" for c in features.PROFILE_FEATURES]
WX_AHEAD = [f"ahead_{c}_h{h}" for h in NEW for c in AHEAD]
LIVE = (features.CALENDAR_FEATURES + ["capacity"] + features.PROFILE_FEATURES + NBR + features.CONTEXT_FEATURES
        + features.WEATHER_COLS + ["precip_prev_3h", "net_15m", "net_1h", "net_3h"] + WX_AHEAD)
TARGETS = [f"{k}_h{h}" for h in NEW for k in ("dep", "arr")]


def ahead(wx: pd.DataFrame, bins: pd.DatetimeIndex) -> pd.DataFrame:
    """Weather from the current hour to the end of each horizon."""
    w = wx.set_index("hour").sort_index()
    hours = bins.floor("h")
    w = w.reindex(pd.date_range(hours[0], hours[-1] + pd.Timedelta(hours=8), freq="h")).interpolate(limit=8, limit_direction="both")
    out = {}
    for h in NEW:
        n = h // 4 + 1
        for c, how in AHEAD.items():
            r = w[c][::-1].rolling(n)
            out[f"ahead_{c}_h{h}"] = getattr(r, how)()[::-1].reindex(hours).values.astype(np.float32)
    return pd.DataFrame(out)


plain_weather = features.weather_per_bin
features.weather_per_bin = lambda wx, bins: pd.concat([plain_weather(wx, bins), ahead(wx, bins)], axis=1)


def build_chicago():
    prep = ROOT / "prep" / "divvy"
    fl, st, wx = (pd.read_parquet(prep / f"{n}.parquet") for n in ("flows_15min", "stations", "weather_hourly"))
    docks = st[st["kind"] == "dock"]
    days = (pd.Timestamp("2026-12-01") - pd.Timestamp("2023-01-01")).days
    busy = docks[docks["trips"] / days >= MIN_TRIPS_PER_DAY]
    # Every third 15-minute start still covers every time of day.
    print(features.build(fl, busy, wx, "2023-01-01", "2026-12-01", SPLIT, ROOT / "features" / "divvy-longer",
                         stride=3, all_docks=docks, profile_hourly=True))


def build_vancouver():
    gbfs = latest_gbfs_stations(ROOT, "mobi")
    st = gbfs.rename(columns={"station_id": "station_key"})[["station_key", "name", "lat", "lon", "capacity"]]
    fl, info = transfer.mobi_flows(ROOT, gbfs)
    lat, lon = st["lat"].median(), st["lon"].median()
    wx = weather.hourly(lat, lon, transfer.START, "2026-11-30", "America/Vancouver")
    before = fl[fl["bin"] < TEST.test_start]
    days = (pd.Timestamp(TEST.test_start) - pd.Timestamp(transfer.START)).days
    n = before.groupby("station_key")[["dep", "arr"]].sum().sum(axis=1)
    busy = st[st["station_key"].isin(n[n / days >= MIN_TRIPS_PER_DAY].index)]
    out = ROOT / "features" / "mobi-longer"
    print(info, len(busy), features.build(fl, busy, wx, transfer.START, transfer.END, TEST, out, stride=2,
                                          all_docks=st, profile_hourly=True, holidays=transfer.HOLIDAYS))
    # The weather ahead as it was forecast the day before.
    q = {"latitude": lat, "longitude": lon, "start_date": "2026-04-30", "end_date": "2026-12-02", "timezone": "America/Vancouver",
         "hourly": ",".join(f"{c}_previous_day1" for c in AHEAD)}
    d = pd.DataFrame(fetch_json("https://previous-runs-api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(q), timeout=120)["hourly"])
    d["hour"] = pd.to_datetime(d.pop("time"))
    d.columns = [c.replace("_previous_day1", "") for c in d.columns]
    print("forecast weather missing:", d.isna().mean().round(3).to_dict())
    d.groupby("hour", as_index=False).mean().to_parquet(ROOT / "prep" / "mobi-forecast-weather.parquet")


def train(target: str, rows=4e6):
    d = ROOT / "features" / "divvy-longer"
    keep = ["station_key", *LIVE, target]
    tr, va = model.read_sample(d / "train.parquet", keep, rows, 0), model.read_sample(d / "val.parquet", keep, 2e6, 1)
    tr = model.hide_profile(tr, model.station_subset(tr["station_key"], model.DROPOUT_SHARE, 10))
    model.PARAMS["num_threads"] = 8
    m = model.fit(tr, va, LIVE, target)
    out = ROOT / "models" / "divvy-longer"
    out.mkdir(parents=True, exist_ok=True)
    m.save_model(str(out / f"{target}.txt"))
    print("TRAINED", target, len(tr), "rows,", m.best_iteration, "rounds", flush=True)


def flow_scores(y, pred, usual):
    a, b = poisson_deviance(y, pred), poisson_deviance(y, usual)
    return {"model": round(a, 4), "usual": round(b, 4), "better_by_%": round(100 * (1 - a / b), 1)}


def evaluate():
    models = {t: lgb.Booster(model_file=str(ROOT / "models" / "divvy-longer" / f"{t}.txt")) for t in TARGETS}
    # Today's live 60-minute models, on the same rows, as a yardstick. They need the 15- and 30-minute profiles too,
    # which this table lacks, so 60 minutes is quoted from the published report instead.
    res = {}

    ch = model.read_sample(ROOT / "features" / "divvy-longer" / "test.parquet", ["station_key", *LIVE, *TARGETS], 2e6, 3)
    ch = ch[ch["profile_dep_h12"].notna()]
    res["chicago"] = {t: flow_scores(ch[t].values.astype(float), models[t].predict(ch[LIVE]), np.maximum(ch[f"profile_{t}"], PROFILE_FLOOR).values) for t in TARGETS}

    va = pd.read_parquet(ROOT / "features" / "mobi-longer" / "test.parquet")
    va = va[(va["bin"].dt.minute == 30) & va["profile_dep_h12"].notna()].reset_index(drop=True)
    fc = pd.read_parquet(ROOT / "prep" / "mobi-forecast-weather.parquet")
    bins = pd.DatetimeIndex(np.sort(va["bin"].unique()))
    f = ahead(fc, bins).set_index(bins)
    real = va.copy()
    real[WX_AHEAD] = f.loc[va["bin"]].values
    month = va["bin"].dt.to_period("M")
    res["vancouver"] = {"rows": len(va), "stations": int(va["station_key"].nunique()), "hours": {}}
    for h in NEW:
        out, P, U = {}, {}, {}
        for k in ("dep", "arr"):
            t = f"{k}_h{h}"
            y = va[t].values.astype(float)
            raw, seen = models[t].predict(real[LIVE]), models[t].predict(va[LIVE])
            usual = np.maximum(va[f"profile_{t}"].values, PROFILE_FLOOR)
            # As live: nudge the level by half the actual/forecast ratio of an earlier month (two months' lag). The
            # usual pattern gets the same help, in full or by half, whichever suits it better.
            by = pd.DataFrame({"m": month, "y": y, "p": raw, "u": usual}).groupby("m").sum()
            rp, ru = (by["y"] / by["p"]).shift(2), (by["y"] / by["u"]).shift(2)
            late = month.map(rp).notna().values
            P[k] = raw * (1 + 0.5 * (month.map(rp).astype(float).fillna(1).values - 1))
            u_half, u_full = (usual * (1 + s * (month.map(ru).astype(float).fillna(1).values - 1)) for s in (0.5, 1))
            U[k] = usual
            best_u = min(poisson_deviance(y[late], u_half[late]), poisson_deviance(y[late], u_full[late]), poisson_deviance(y[late], usual[late]))
            out[k] = {
                "average_actual": round(y.mean(), 3),
                "plain": flow_scores(y, raw, usual),
                "with_perfect_weather": flow_scores(y, seen, usual)["better_by_%"],
                "jul_nov_level_corrected_vs_best_usual": round(100 * (1 - poisson_deviance(y[late], P[k][late]) / best_u), 1),
                "by_month": {str(m): flow_scores(y[(month == m).values], raw[(month == m).values], usual[(month == m).values])["better_by_%"] for m in sorted(month.unique())},
            }
        # The bike count ahead is today's count plus this net change, so errors here are errors in bikes.
        net = (va[f"arr_h{h}"] - va[f"dep_h{h}"]).values.astype(float)
        mean, usual_net = P["arr"] - P["dep"], U["arr"] - U["dep"]
        sd = np.sqrt(P["arr"] + P["dep"])
        rmse = lambda e: round(float(np.sqrt(np.mean(e**2))), 3)
        day = va["bin"].dt.date.values
        gain = pd.DataFrame({"d": day, "m": (net - mean) ** 2, "u": (net - usual_net) ** 2, "z": net**2}).groupby("d").sum()
        rng = np.random.default_rng(0)
        boot = [gain.iloc[rng.integers(0, len(gain), len(gain))].sum() for _ in range(500)]
        ci = lambda c: [round(100 * float(np.quantile([1 - b["m"] / b[c] for b in boot], q)), 1) for q in (0.025, 0.975)]
        out["net_change_in_bikes"] = {
            "typical_error": {"model": rmse(net - mean), "usual": rmse(net - usual_net), "same_as_now": rmse(net)},
            "squared_error_better_than_usual_%_95ci": ci("u"), "squared_error_better_than_same_as_now_%_95ci": ci("z"),
            "80%_range": coverage_and_width(net, *integer_band(mean, sd, Z[0.8])),
            "moved_3_or_more_%": round(100 * float((np.abs(net) >= 3).mean()), 1),
        }
        res["vancouver"]["hours"][h // 4] = out
    Path("reports/mobi/longer.json").write_text(json.dumps(res, indent=2, default=float) + "\n")
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    step, *rest = sys.argv[1:]
    {"build-chicago": build_chicago, "build-vancouver": build_vancouver, "train": train, "evaluate": evaluate}[step](*rest)

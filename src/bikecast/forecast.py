"""Live forecasts: bikes at every Mobi station 15, 30 and 60 minutes from now.

  python -m bikecast.forecast priors                 # station profiles from the trip history
  python -m bikecast.forecast run --store store      # one forecast from the latest snapshots

`priors` turns the trip history into each station's typical departures and arrivals by day
type and time of day, its neighbours' and its location context. They stay under data/ (or
the CI cache): the trip data licence does not allow republishing them.

`run` combines the priors with what the live feed shows (bike counts over the last three
hours give recent net flow), the calendar, and the weather forecast, then predicts arrivals
and departures with the models trained on Chicago (see transfer.py). Arrivals and departures
are treated as independent Poisson counts, so the bike count in h minutes is
bikes + A - D, held between 0 and the docks at the station. From that come a likely range and
the chance the station is empty or full at that time. The last bike or dock is used less often
than the flows say, so for those two chances the flow towards the limit is scaled down by
reports/mobi/limits.json, fitted to the archive by scripts/score_live.py.

Each run writes mobi/latest.json for the map (to a directory that CI force-pushes as a
one-commit `live` branch, so it adds no history) and, every 15 minutes, a compact CSV of the
expected flows to forecasts/mobi/ in the data store, so forecasts can be scored later against
what the feed showed.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import coldstart, features, mobi_trips
from .features import BINS_PER_DAY, CONTEXT_FEATURES, HORIZONS, PROFILE_FEATURES, TARGETS, WEATHER_COLS
from .gbfs import fetch_json
from .model import Z, integer_band
from .systems import SYSTEMS
from .transfer import HOLIDAYS, MODEL_NAME, START, mobi_flows

SYSTEM = "mobi"
TZ = SYSTEMS[SYSTEM]["tz"]
FORECAST_API = "https://api.open-meteo.com/v1/forecast"
MAX_SNAPSHOT_AGE_S = 600  # a bike count older than this at the lookback time counts as missing
MAX_COUNT = 120  # Poisson pmfs are truncated here; far above any 60-minute station flow
BAND = 0.8


def latest_stations(root: Path) -> pd.DataFrame:
    files = sorted((root / "stations" / SYSTEM).glob("*.csv.gz"))
    if not files:
        raise FileNotFoundError(f"no station files under {root}/stations/{SYSTEM}")
    return pd.read_csv(files[-1], dtype={"station_id": str, "short_name": str})


# ---------------------------------------------------------------- priors


def priors(data: Path, stations_root: Path, out: Path) -> dict:
    gbfs = latest_stations(stations_root)
    st = gbfs.rename(columns={"station_id": "station_key"}).set_index("station_key")
    fl, _ = mobi_flows(data, gbfs)
    end = (pd.Period(max(mobi_trips.DRIVE_IDS), freq="M") + 1).start_time.strftime("%Y-%m-%d")
    bins = pd.date_range(START, end, freq=features.BIN, inclusive="left")
    n_t, n_days = len(bins), len(bins) // BINS_PER_DAY
    cal = features.calendar(bins, *HOLIDAYS)
    daytype = ((cal["is_weekend"] | cal["is_holiday"]).values.reshape(n_days, BINS_PER_DAY)[:, 0]).astype(int)
    keys = list(st.index)
    pos = pd.Series(np.arange(n_t), index=bins)
    fl = fl[(fl["bin"] >= bins[0]) & (fl["bin"] <= bins[-1])]
    groups = dict(tuple(fl.groupby("station_key", observed=True)))
    is_train_day = np.ones(n_days, dtype=bool)
    profiles, train_days = features.station_profiles(keys, groups, pos, n_t, n_days, is_train_day, daytype, 25, hourly=True)
    idx, dist = coldstart.neighbour_index(st["lat"].values, st["lon"].values, train_days)
    nbr = coldstart.neighbour_profiles(profiles, idx, dist)
    ctx = coldstart.context(st, st, dist)
    arrays = {f"own__{k}": v for k, v in profiles.items()} | {f"nbr__{k}": v for k, v in nbr.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, keys=np.array(keys), train_days=train_days, **arrays, **{f"ctx__{c}": ctx.loc[keys, c].values for c in CONTEXT_FEATURES})
    return {"stations": len(keys), "with_history": int((train_days >= coldstart.MIN_TRAIN_DAYS).sum()), "through": end}


# ---------------------------------------------------------------- live inputs


def recent_snapshots(store: Path, now: datetime, hours: float = 3.5) -> pd.DataFrame:
    since = now.timestamp() - hours * 3600
    days = {datetime.fromtimestamp(t, timezone.utc).strftime("%Y/%m/%d") for t in (since, now.timestamp())}
    files = []
    for d in sorted(days):
        for f in sorted((store / "snapshots" / SYSTEM / d).glob("*.csv.gz")):
            ts = datetime.strptime(d + f.name[:6], "%Y/%m/%d%H%M%S").replace(tzinfo=timezone.utc).timestamp()
            if since <= ts <= now.timestamp():
                files.append(f)
    if not files:
        raise FileNotFoundError("no recent snapshots")
    return pd.concat([pd.read_csv(f, dtype={"station_id": str}) for f in files], ignore_index=True)


def bikes_at(snaps: pd.DataFrame, t: float) -> pd.Series:
    """Each station's bike count in the last snapshot at or before t, if recent enough."""
    s = snaps[(snaps["snapshot_ts"] <= t) & (snaps["snapshot_ts"] >= t - MAX_SNAPSHOT_AGE_S)]
    if s.empty:
        return pd.Series(dtype=float)
    last = s[s["snapshot_ts"] == s["snapshot_ts"].max()]
    return last.set_index("station_id")["num_bikes_available"].astype(float)


def weather_now(lat: float, lon: float, hour: pd.Timestamp) -> dict:
    params = {"latitude": lat, "longitude": lon, "hourly": ",".join(WEATHER_COLS), "past_days": 1, "forecast_days": 1, "timezone": TZ}
    h = fetch_json(f"{FORECAST_API}?{urllib.parse.urlencode(params)}", timeout=30)["hourly"]
    df = pd.DataFrame(h).assign(time=lambda d: pd.to_datetime(d["time"])).set_index("time")
    row = df.loc[hour, WEATHER_COLS].astype(float).to_dict()
    prev = df.loc[hour - pd.Timedelta(hours=3) : hour - pd.Timedelta(hours=1), "precipitation"].sum()
    return row | {"precip_prev_3h": float(prev)}


# ---------------------------------------------------------------- forecast


def poisson_pmf(lam: np.ndarray, n: int = MAX_COUNT) -> np.ndarray:
    """(len(lam), n+1) Poisson probabilities by recursion, without scipy."""
    k = np.arange(1, n + 1)
    logp = -lam[:, None] + np.concatenate([np.zeros((len(lam), 1)), np.cumsum(np.log(lam[:, None] + 1e-300) - np.log(k)[None, :], axis=1)], axis=1)
    return np.exp(logp)


def empty_full_prob(bikes: np.ndarray, docks: np.ndarray, lam_arr: np.ndarray, lam_dep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P(bikes + A - D <= 0) and P(bikes + A - D >= bikes + docks) for independent Poissons."""
    pa, pd_ = poisson_pmf(lam_arr), poisson_pmf(lam_dep)
    p_empty, p_full = np.zeros(len(bikes)), np.zeros(len(bikes))
    n = MAX_COUNT
    for i in range(len(bikes)):
        net = np.convolve(pa[i], pd_[i][::-1])  # index j <-> net = j - n
        cum = np.cumsum(net)
        b, d = int(bikes[i]), int(docks[i])
        p_empty[i] = cum[min(max(-b + n, -1), 2 * n)] if -b + n >= 0 else 0.0
        p_full[i] = 1 - (cum[d + n - 1] if d + n - 1 <= 2 * n else 1.0)
    return np.clip(p_empty, 0, 1), np.clip(p_full, 0, 1)


def features_now(pri: dict, st: pd.DataFrame, snaps: pd.DataFrame, now: datetime, wx: dict) -> pd.DataFrame:
    local = pd.Timestamp(now).tz_convert(TZ).tz_localize(None)
    issue = local.floor(features.BIN)
    cal = features.calendar(pd.DatetimeIndex([issue]), *HOLIDAYS).iloc[0]
    daytype = int(cal["is_weekend"] or cal["is_holiday"])
    b = issue.hour * 4 + issue.minute // 15
    keys = list(pri["keys"])
    pos = pd.Series(np.arange(len(keys)), index=keys)
    df = pd.DataFrame(index=pd.Index(st["station_id"], name="station_key"))
    i = pos.reindex(df.index).values
    has = ~np.isnan(i.astype(float))
    ii = np.where(has, i, 0).astype(int)
    for c, v in cal.items():
        df[c] = v
    df["capacity"] = st["capacity"].astype(float).values
    for c in PROFILE_FEATURES:
        df[c] = np.where(has, pri[f"own__{c}"][ii, daytype, b], np.nan)
        df[f"nbr_{c}"] = np.where(has, pri[f"nbr__{c}"][ii, daytype, b], np.nan)
    for c in CONTEXT_FEATURES:
        df[c] = np.where(has, pri[f"ctx__{c}"][ii], np.nan)
    for c, v in wx.items():
        df[c] = v
    t = now.timestamp()
    b_now = bikes_at(snaps, t)
    for name, minutes in (("net_15m", 15), ("net_1h", 60), ("net_3h", 180)):
        df[name] = (b_now - bikes_at(snaps, t - minutes * 60)).reindex(df.index).values
    return df


def run(store: Path, priors_path: Path, models_dir: Path, scale_path: Path = Path("reports/mobi/scale.json"), limits_path: Path = Path("reports/mobi/limits.json"), now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    pri = dict(np.load(priors_path, allow_pickle=False))
    st = latest_stations(store)
    snaps = recent_snapshots(store, now)
    latest = snaps[snaps["snapshot_ts"] == snaps["snapshot_ts"].max()].set_index("station_id")
    st = st[st["station_id"].isin(latest.index)].reset_index(drop=True)
    local_hour = pd.Timestamp(now).tz_convert(TZ).tz_localize(None).floor("h")
    wx = weather_now(st["lat"].median(), st["lon"].median(), local_hour)
    X = features_now(pri, st, snaps, now, wx)
    models = {t: lgb.Booster(model_file=str(models_dir / f"{t}__live.txt")) for t in TARGETS}
    level = json.loads(scale_path.read_text()) if scale_path.exists() else {"scale": 1.0, "month": None}
    limits = json.loads(limits_path.read_text()) if limits_path.exists() else {"empty": 1.0, "full": 1.0}
    pred = {t: np.maximum(m.predict(X[m.feature_name()], num_threads=0) * level["scale"], 1e-6) for t, m in models.items()}

    cur = latest.reindex(st["station_id"])
    bikes = cur["num_bikes_available"].fillna(0).values.astype(int)
    docks = cur["num_docks_available"].fillna(0).values.astype(int)
    out_st = []
    per_h = {}
    for h in HORIZONS:
        la, ld = pred[f"arr_h{h}"], pred[f"dep_h{h}"]
        lo, hi = integer_band(la - ld, np.sqrt(la + ld), Z[BAND])
        pe = empty_full_prob(bikes, docks, la, ld * limits["empty"])[0]
        pf = empty_full_prob(bikes, docks, la * limits["full"], ld)[1]
        per_h[h] = (la, ld, np.clip(bikes + lo, 0, bikes + docks), np.clip(bikes + hi, 0, bikes + docks), pe, pf)
    for j, row in st.iterrows():
        f = []
        for h in HORIZONS:
            la, ld, lo, hi, pe, pf = per_h[h]
            f.append(
                {
                    "min": 15 * h,
                    "arr": round(float(la[j]), 2),
                    "dep": round(float(ld[j]), 2),
                    "bikes": round(float(np.clip(bikes[j] + la[j] - ld[j], 0, bikes[j] + docks[j])), 1),
                    "lo": int(lo[j]),
                    "hi": int(hi[j]),
                    "p_empty": round(float(pe[j]), 3),
                    "p_full": round(float(pf[j]), 3),
                }
            )
        out_st.append(
            {
                "id": row["station_id"],
                "name": row["name"],
                "lat": round(float(row["lat"]), 6),
                "lon": round(float(row["lon"]), 6),
                "bikes": int(bikes[j]),
                "ebikes": int(cur["num_ebikes_available"].fillna(0).iloc[j]),
                "docks": int(docks[j]),
                "renting": bool(cur["is_renting"].fillna(True).iloc[j]),
                "returning": bool(cur["is_returning"].fillna(True).iloc[j]),
                "history": bool(~np.isnan(X[PROFILE_FEATURES[0]].iloc[j])),
                "f": f,
            }
        )
    snap_ts = int(latest["snapshot_ts"].iloc[0])
    return {
        "issued_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "snapshot_at": datetime.fromtimestamp(snap_ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "timezone": TZ,
        "model": MODEL_NAME,
        "band": BAND,
        "level_correction": {"scale": level["scale"], "from_month": level["month"]},
        "limit_correction": {k: limits[k] for k in ("empty", "full")},
        "weather": {k: round(v, 2) for k, v in wx.items()},
        "net_history_minutes": int((snap_ts - snaps["snapshot_ts"].min()) // 60),
        "stations": out_st,
    }


def write(result: dict, live: Path, store: Path) -> Path | None:
    """latest.json for the map; every 15 minutes also an archive row set for scoring."""
    (live / SYSTEM).mkdir(parents=True, exist_ok=True)
    (live / SYSTEM / "latest.json").write_text(json.dumps(result, separators=(",", ":")))
    ts = datetime.strptime(result["issued_at"], "%Y-%m-%dT%H:%M:%SZ")
    if ts.minute % 15 >= 5:
        return None
    rows = []
    for s in result["stations"]:
        row = {"station_id": s["id"], "bikes": s["bikes"], "docks": s["docks"]}
        for f in s["f"]:
            h = f["min"] // 15
            row |= {f"arr_h{h}": f["arr"], f"dep_h{h}": f["dep"]}
        rows.append(row)
    path = store / "forecasts" / SYSTEM / f"{ts:%Y/%m/%d/%H%M}Z.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, compression="gzip")
    return path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("step", choices=["priors", "run"])
    p.add_argument("--data", type=Path, default=Path("data"), help="trip files (priors)")
    p.add_argument("--store", type=Path, default=Path("data"), help="snapshots and station files")
    p.add_argument("--priors", type=Path, default=Path("data/prep/mobi/live_priors.npz"))
    p.add_argument("--models", type=Path, default=Path("data/models") / MODEL_NAME)
    p.add_argument("--live", type=Path, default=Path("data/live"), help="where latest.json goes")
    a = p.parse_args(argv)
    t0 = time.time()
    if a.step == "priors":
        print(json.dumps(priors(a.data, a.store, a.priors)))
    else:
        res = run(a.store, a.priors, a.models)
        path = write(res, a.live, a.store)
        risky = sum(s["f"][-1]["p_empty"] > 0.5 for s in res["stations"])
        print(f"forecast {res['issued_at']}: {len(res['stations'])} stations, {risky} likely empty in 60 min ({time.time() - t0:.1f}s){f', archived {path}' if path else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

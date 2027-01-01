"""Score the live forecasts against what the feed showed, and fit the empty/full correction.

  git fetch origin data && mkdir -p /tmp/store && git archive origin/data snapshots forecasts | tar -x -C /tmp/store
  uv run python scripts/score_live.py /tmp/store         # writes reports/mobi/live.json
  uv run python scripts/score_live.py /tmp/store --fit   # also refits reports/mobi/limits.json

The last bike or dock is used less often than the forecast flows say, so stations reach empty and full less often
than two Poisson counts imply. The correction multiplies the flow towards the limit (departures for empty,
arrivals for full) by one number per side, for these chances only. The archive holds the uncorrected flows, so a
refit always starts from the same place. Reported gains are for days left out of the fit.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bikecast.forecast import empty_full_prob
from bikecast.model import Z, integer_band

OUT = Path("reports/mobi")
TZ = "America/Vancouver"
FACTORS = np.round(np.arange(0.3, 1.21, 0.05), 2)
MAX_ROOM = 10  # stations further than this from the limit practically never reach it within the hour
SIDES = {"empty": ("bikes", "dep", "arr", "act_bikes"), "full": ("docks", "arr", "dep", "act_docks")}


def load(store: Path) -> pd.DataFrame:
    """One row per station, forecast and horizon, with the counts seen at that time."""
    s = pd.concat([pd.read_csv(f, dtype={"station_id": str}) for f in sorted(store.glob("snapshots/mobi/**/*.csv.gz"))])
    s = s[s["snapshot_ts"] - s["feed_last_updated"] < 300]
    s["ok"] = (s["is_installed"] == 1) & (s["is_renting"] == 1) & (s["is_returning"] == 1)
    s = s.drop_duplicates(["snapshot_ts", "station_id"], keep="last").set_index(["snapshot_ts", "station_id"])
    bikes, docks = s["num_bikes_available"].unstack(), s["num_docks_available"].unstack()
    ok = s["ok"].unstack(fill_value=False).astype(bool)
    times = bikes.index.values
    rows = []
    for f in sorted(store.glob("forecasts/mobi/**/*.csv.gz")):
        issued = pd.to_datetime("/".join(f.parts[-4:])[:15], format="%Y/%m/%d/%H%M", utc=True).timestamp()
        before = times[times <= issued + 90]  # file names drop the seconds
        if not len(before):
            continue
        t0 = before[-1]
        fc = pd.read_csv(f, dtype={"station_id": str})
        ids = fc["station_id"]
        for h in (1, 2, 4):
            j = np.abs(times - (t0 + 900 * h)).argmin()
            if abs(times[j] - (t0 + 900 * h)) > 200:
                continue
            g = fc[["station_id", "bikes", "docks"]].assign(arr=fc[f"arr_h{h}"], dep=fc[f"dep_h{h}"], h=h, t=t0)
            g["act_bikes"], g["act_docks"] = bikes.iloc[j].reindex(ids).values, docks.iloc[j].reindex(ids).values
            g["ok"] = ok.loc[t0].reindex(ids, fill_value=False).values & ok.iloc[j].reindex(ids, fill_value=False).values
            rows.append(g)
    d = pd.concat(rows, ignore_index=True)
    d = d[d["ok"] & d["act_bikes"].notna()].reset_index(drop=True)
    d["day"] = pd.to_datetime(d["t"], unit="s", utc=True).dt.tz_convert(TZ).dt.strftime("%Y-%m-%d")
    return d


def counts(d: pd.DataFrame) -> dict:
    """The bike count forecast against assuming no change; the 95% range resamples whole days."""
    rng = np.random.default_rng(0)
    out = {}
    for h, x in d.groupby("h"):
        cap, net = x["bikes"] + x["docks"], x["arr"] - x["dep"]
        lo, hi = integer_band(net.values, np.sqrt((x["arr"] + x["dep"]).values), Z[0.8])
        change = x["act_bikes"] - x["bikes"]
        e = pd.DataFrame({"m": (x["act_bikes"] - np.clip(x["bikes"] + net, 0, cap)) ** 2, "n": change**2, "small": change.abs() < 5})
        gain = lambda v: 100 * (1 - v[..., 0] / v[..., 1])

        def better(e):
            g = e.groupby(x["day"])[["m", "n"]].sum().values
            boot = gain(g[rng.integers(0, len(g), (1000, len(g)))].sum(axis=1))
            return [round(float(v), 2) for v in (gain(g.sum(axis=0)), *np.quantile(boot, [0.025, 0.975]))]

        inside = (x["act_bikes"] >= np.clip(x["bikes"] + lo, 0, cap)) & (x["act_bikes"] <= np.clip(x["bikes"] + hi, 0, cap))
        out[f"{15 * h}min"] = {
            "rows": len(x), "count_changed": round(float((change != 0).mean()), 4), "80%_range_held": round(float(inside.mean()), 4),
            "better_than_no_change_%": better(e), "better_without_jumps_of_5_or_more_%": better(e[e["small"]]),
            "jumps_of_5_or_more": {"share_of_rows": round(float((~e["small"]).mean()), 4), "share_of_squared_change": round(float(e.loc[~e["small"], "n"].sum() / e["n"].sum()), 4)},
        }
    return out


def reach(room, towards, away):
    """P(towards - away >= room), as forecast.empty_full_prob but vectorized for the small flows here."""
    k = np.arange(41)
    logfact = np.concatenate([[0], np.cumsum(np.log(k[1:]))])
    pmf = lambda lam: np.exp(-lam[:, None] + k * np.log(np.maximum(lam, 1e-9))[:, None] - logfact)
    pt, pa = pmf(towards), pmf(away)
    at_least = np.concatenate([np.ones((len(room), 1)), 1 - np.cumsum(pt, axis=1)], axis=1)
    p = sum(pa[:, a] * at_least[np.arange(len(room)), np.minimum(room + a, 41)] for a in range(25))
    return np.clip(p, 0, 1)


def log_loss(p, hits, n):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return -(hits * np.log(p) + (n - hits) * np.log(1 - p))


def limits(d: pd.DataFrame) -> tuple[dict, dict]:
    """The factor per side fitted on every day, and how it does when each day is left out of the fit."""
    fitted, report = {}, {}
    for side, (room, towards, away, actual) in SIDES.items():
        x = d[d[room] <= MAX_ROOM]
        g = x.assign(hit=x[actual] == 0).groupby([room, towards, away, "h", "day"])["hit"].agg(["sum", "size"]).reset_index()
        r, to, aw = g[room].values, g[towards].values, g[away].values
        hits, n, h = g["sum"].values, g["size"].values, g["h"].values
        assert to.max() < 15 and aw.max() < 15, "flows too large for reach(); raise its limits"
        days = sorted(g["day"].unique())
        day = pd.Categorical(g["day"], days).codes
        check = np.arange(0, len(g), max(1, len(g) // 2000))  # the same numbers as the live code
        pe, pf = empty_full_prob(r[check], r[check], aw[check], to[check])
        assert np.allclose(pe, reach(r, to, aw)[check], atol=1e-6)
        ps = np.stack([reach(r, to * f, aw) for f in FACTORS])
        by_day = lambda v: np.bincount(day, v, len(days))
        loss = np.stack([by_day(log_loss(p, hits, n)) for p in ps], axis=1)
        picks = (loss.sum(axis=0) - loss).argmin(axis=1)
        raw, held = reach(r, to, aw), ps[picks[day], np.arange(len(g))]
        before, after = by_day(log_loss(raw, hits, n)), by_day(log_loss(held, hits, n))
        fitted[side] = float(FACTORS[loss.sum(axis=0).argmin()])
        res = {"factor": fitted[side], "factors_with_a_day_left_out": sorted({float(FACTORS[i]) for i in picks}),
               "log_loss_better_by_%": round(100 * (1 - after.sum() / before.sum()), 2), "days_better": int((after < before).sum()), "days": len(days)}
        for name, rows in (("not_there_yet", r > 0), ("already_there", r == 0)):
            res[name] = {}
            for hh in (1, 2, 4):
                m = rows & (h == hh)
                total = n[m].sum() if name == "already_there" else ((d["h"] == hh) & (d[room] > 0)).sum()
                res[name][f"{15 * hh}min"] = {"happened_%": round(100 * hits[m].sum() / total, 3), "uncorrected_%": round(100 * (raw * n)[m].sum() / total, 3), "corrected_%": round(100 * (held * n)[m].sum() / total, 3)}
        report[side] = res
    return fitted, report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("store", type=Path)
    p.add_argument("--fit", action="store_true", help="write the correction the live forecast uses")
    a = p.parse_args()
    d = load(a.store)
    fitted, report = limits(d)
    span = {"from": d["day"].min(), "to": d["day"].max(), "forecasts": int(d["t"].nunique()), "stations": int(d["station_id"].nunique())}
    res = span | {"bike_count": counts(d), "empty_and_full": report}
    (OUT / "live.json").write_text(json.dumps(res, indent=2) + "\n")
    if a.fit:
        (OUT / "limits.json").write_text(json.dumps(fitted | {"fitted_from": span["from"], "fitted_to": span["to"]}, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

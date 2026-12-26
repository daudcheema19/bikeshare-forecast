"""Do the forecasts get the bike count right, not just the trips? An experiment, separate from the live model.

  uv run python scripts/net_change.py live          # score the live 15, 30 and 60 minute forecasts
  uv run python scripts/net_change.py train FORM    # 3-hour net change from Chicago; FORM is direct or adjust
  uv run python scripts/net_change.py test          # choose the form on Vancouver before May 2026, test May to November

The bike count ahead is today's count plus arrivals minus departures, so an error in that net change is an
error in bikes. Three rivals: the forecast, the station's usual net change, and no change at all.

direct predicts the net change; adjust predicts how far it will be from usual. How much of either to use is one
number fitted before May 2026, and the usual pattern gets the same help. SMOKE=1 makes a tiny run in data/smoke.
"""

import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path("data")
SMOKE = bool(os.environ.get("SMOKE"))
OUT = ROOT / ("smoke" if SMOKE else "net-change")
OUT.mkdir(parents=True, exist_ok=True)
rmse = lambda e: float(np.sqrt(np.mean(np.asarray(e, float) ** 2)))


def compare(day, net, **preds):
    """Typical miss of each forecast in bikes, and how much smaller the model's squared error is (95% range over days)."""
    preds["no_change"] = np.zeros(len(net))
    out = {"rows": len(net), "typical_miss": {k: round(rmse(net - p), 4) for k, p in preds.items()}}
    g = pd.DataFrame({k: (net - p) ** 2 for k, p in preds.items()}).groupby(np.asarray(day)).sum().values
    rng = np.random.default_rng(0)
    boot = np.array([g[rng.integers(0, len(g), len(g))].sum(axis=0) for _ in range(1000)])
    names = list(preds)
    for k in names[1:]:
        gain = 100 * (1 - boot[:, 0] / boot[:, names.index(k)])
        point = 100 * (1 - g[:, 0].sum() / g[:, names.index(k)].sum())
        out[f"model_better_than_{k}_%"] = [round(float(x), 2) for x in (point, *np.quantile(gain, [0.025, 0.975]))]
    return out


def live():
    from bikecast import features, transfer, weather
    from bikecast.build import MIN_TRIPS_PER_DAY, latest_gbfs_stations
    from bikecast.model import poisson_deviance

    models = transfer.load_models(ROOT)
    predict = lambda df: {t: m.predict(df[m.feature_name()], num_threads=0) for t, m in models.items()}
    res = {}

    # May 2025 kept exact trip times, so all three horizons can be tested there.
    transfer.build(ROOT)
    te = pd.read_parquet(ROOT / "features" / "mobi" / "test.parquet")
    if SMOKE:
        te = te.sample(50_000, random_state=0)
    p = predict(te)
    published = json.loads(Path("reports/mobi/transfer.json").read_text())
    scale = published["correction"]["scale"]
    res["check_dep_h4_deviance_vs_published"] = [round(poisson_deviance(te["dep_h4"].values.astype(float), p["dep_h4"]), 4),
                                                 published["targets"]["dep_h4"]["model"]["poisson_dev"]]
    res["may_2025"] = {}
    for h in features.HORIZONS:
        net = (te[f"arr_h{h}"] - te[f"dep_h{h}"]).values.astype(float)
        res["may_2025"][f"{15 * h}min"] = compare(te["bin"].dt.date, net, model=scale * (p[f"arr_h{h}"] - p[f"dep_h{h}"]),
                                                  usual=(te[f"profile_arr_h{h}"] - te[f"profile_dep_h{h}"]).values)

    # May to November 2026: only the 60-minute totals are exact, for forecasts issued at half past.
    gbfs = latest_gbfs_stations(ROOT, "mobi")
    st = gbfs.rename(columns={"station_id": "station_key"})[["station_key", "name", "lat", "lon", "capacity"]]
    fl, _ = transfer.mobi_flows(ROOT, gbfs)
    split = features.Holdout("2026-05-01", "2026-12-01")
    n = fl[fl["bin"] < split.test_start].groupby("station_key")[["dep", "arr"]].sum().sum(axis=1)
    days = (pd.Timestamp(split.test_start) - pd.Timestamp(transfer.START)).days
    busy = st[st["station_key"].isin(n[n / days >= MIN_TRIPS_PER_DAY].index)]
    wx = pd.read_parquet(ROOT / "prep" / "mobi" / "weather_hourly.parquet")
    d = OUT / "mobi-live"
    features.build(fl, busy, wx, transfer.START, transfer.END, split, d, stride=2, all_docks=st, profile_hourly=True, holidays=transfer.HOLIDAYS)
    before = pd.read_parquet(d / "train.parquet", filters=[("bin", ">=", pd.Timestamp("2026-03-01"))])
    df = pd.concat([before, pd.read_parquet(d / "test.parquet")], ignore_index=True)
    df = df[(df["bin"].dt.minute == 30) & df["profile_dep_h4"].notna()].reset_index(drop=True)
    if SMOKE:
        df = df.sample(50_000, random_state=0).reset_index(drop=True)
    p = predict(df)
    # The live level correction: half the gap between actual and forecast trips two months earlier.
    month = df["bin"].dt.to_period("M")
    tot = pd.DataFrame({"m": month, "y": df["dep_h4"] + df["arr_h4"], "p": p["dep_h4"] + p["arr_h4"]}).groupby("m").sum()
    level = 1 + transfer.SHRINK * (month.map((tot["y"] / tot["p"]).shift(2)).astype(float) - 1)
    keep = (month >= pd.Period("2026-05")).values
    net = (df["arr_h4"] - df["dep_h4"]).values.astype(float)[keep]
    model = (level.values * (p["arr_h4"] - p["dep_h4"]))[keep]
    usual = (df["profile_arr_h4"] - df["profile_dep_h4"]).values[keep]
    res["may_to_nov_2026_60min"] = compare(df["bin"].dt.date[keep], net, model=model, usual=usual)
    res["may_to_nov_2026_60min"]["by_month"] = {
        str(m): {k: round(rmse((net - q)[(month[keep] == m).values]), 3) for k, q in (("model", model), ("usual", usual))} for m in sorted(month[keep].unique())}
    (OUT / "live.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


def add_net(df):
    for a in ("profile", "nbr_profile"):
        for h in (4, 12):
            df[f"{a}_net_h{h}"] = df[f"{a}_arr_h{h}"] - df[f"{a}_dep_h{h}"]
    return df


def columns():
    import longer_horizons as lh
    # net_15m is left out: Vancouver's hour-rounded times can't show it. Neither can the 6-hour columns help here.
    base = [c for c in lh.LIVE if c != "net_15m" and not c.endswith("_h24")]
    return base, base + [f"{a}_net_h{h}" for a in ("profile", "nbr_profile") for h in (4, 12)]


def train(form):
    from bikecast import model

    base, cols = columns()
    d = ROOT / "features" / "divvy-longer"

    def load(name, rows, seed):
        x = model.read_sample(d / f"{name}.parquet", [*base, "arr_h12", "dep_h12"], 1e5 if SMOKE else rows, seed)
        x = add_net(x[x["profile_dep_h12"].notna()].reset_index(drop=True))
        y = (x["arr_h12"] - x["dep_h12"]).values.astype(float)
        return x[cols], y - x["profile_net_h12"].values if form == "adjust" else y

    (X, y), (Xv, yv) = load("train", 4e6, 0), load("val", 2e6, 1)
    params = model.PARAMS | {"objective": "regression", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 2000, "num_threads": 7}
    tr = lgb.Dataset(X, y)
    m = lgb.train(params, tr, 20 if SMOKE else 3000, valid_sets=[lgb.Dataset(Xv, yv, reference=tr)], callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(100)])
    m.save_model(str(OUT / f"net_h12_{form}.txt"), num_iteration=m.best_iteration)
    print("TRAINED", form, len(X), "rows,", m.best_iteration, "rounds", flush=True)


def test():
    import longer_horizons as lh
    from bikecast.model import calibrate_scale, coverage_and_width, integer_band

    _, cols = columns()
    models = {f: lgb.Booster(model_file=str(OUT / f"net_h12_{f}.txt")) for f in ("direct", "adjust")}

    def load(name):
        x = pd.read_parquet(ROOT / "features" / "mobi-longer" / f"{name}.parquet")
        x = x[(x["bin"].dt.minute == 30) & x["profile_dep_h12"].notna() & x["dep_h12"].notna() & x["arr_h12"].notna()]
        return add_net((x.sample(50_000, random_state=0) if SMOKE else x).reset_index(drop=True))

    def parts(x):
        usual = x["profile_net_h12"].values.astype(float)
        extra = {f: m.predict(x[cols]) for f, m in models.items()}
        extra["direct"] = extra["direct"] - usual  # so both are a correction to the usual pattern
        return (x["arr_h12"] - x["dep_h12"]).values.astype(float), usual, extra

    # Everything is chosen here, before the test months.
    old = load("train")
    y, usual, extra = parts(old)
    fit = lambda a, b: float((a * b).sum() / (a * a).sum())
    share = {f: float(np.clip(fit(e, y - usual), 0, 1)) for f, e in extra.items()}
    usual_share = fit(usual, y)
    miss = {f: rmse(y - usual - share[f] * e) for f, e in extra.items()}
    form = min(miss, key=miss.get)
    sd = lambda x: np.sqrt(np.maximum(x["profile_arr_h12"] + x["profile_dep_h12"], 0.02)).values.astype(float)
    band = calibrate_scale(y, usual + share[form] * extra[form], sd(old), 0.8)
    res = {"chosen_before_may_2026": {"form": form, "share_used": share, "usual_share": usual_share, "band": band,
                                      "typical_miss": miss | {"usual": rmse(y - usual), "usual_scaled": rmse(y - usual_share * usual)}}}

    te = load("test")
    fc = pd.read_parquet(ROOT / "prep" / "mobi-forecast-weather.parquet")
    bins = pd.DatetimeIndex(np.sort(te["bin"].unique()))
    te[lh.WX_AHEAD] = lh.ahead(fc, bins).set_index(bins).loc[te["bin"], lh.WX_AHEAD].values
    y, usual, extra = parts(te)
    pred = usual + share[form] * extra[form]
    res["test_may_to_nov_2026"] = compare(te["bin"].dt.date, y, model=pred, usual=usual, usual_scaled=usual_share * usual)
    res["test_may_to_nov_2026"]["other_form_typical_miss"] = {f: round(rmse(y - usual - share[f] * e), 4) for f, e in extra.items() if f != form}
    res["test_may_to_nov_2026"]["80%_range"] = coverage_and_width(y, *integer_band(pred, sd(te), band))
    month = te["bin"].dt.to_period("M")
    res["test_may_to_nov_2026"]["by_month"] = {str(m): {k: round(rmse((y - q)[(month == m).values]), 3) for k, q in (("model", pred), ("usual", usual))} for m in sorted(month.unique())}
    t = res["test_may_to_nov_2026"]
    res["beats_usual"] = min(t["model_better_than_usual_%"][1], t["model_better_than_usual_scaled_%"][1]) > 0
    (OUT / "three_hours.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    step, *rest = sys.argv[1:]
    {"live": live, "train": train, "test": test}[step](*rest)

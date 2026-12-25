"""Train and evaluate flow forecasters, then calibrate uncertainty on net flow.

  python -m bikecast.model divvy                 # train, evaluate, write reports/divvy/
  python -m bikecast.model divvy --train-rows 2e6   # quicker run
  python -m bikecast.model divvy --reuse-models     # rescore saved models

Models: one LightGBM regressor with a Poisson objective per target (departures and
arrivals over the next 15, 30, 60 minutes), on LIVE_FEATURES only, which a deployed system
can compute. The 60-minute targets are also trained with TRIP_FEATURES added, to measure
what trip-level data would buy.

Uncertainty: what the availability forecast adds to the live bike count is the net flow
N = arrivals − departures. If both were independent Poisson, N would have mean λa − λd and
variance λa + λd. Real flows are overdispersed and correlated (busy moments are busy both
ways), so the band mean ± z·sd that Poisson implies is only a starting point: we calibrate
its width with split conformal prediction on the validation set and report coverage on
test. N is a small integer, so the band is calibrated after rounding to integers.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .features import HORIZONS, LIVE_FEATURES, NBR_FEATURES, PROFILE_FEATURES, TARGETS, TRIP_FEATURES

PARAMS = {
    "objective": "poisson",
    "learning_rate": 0.08,
    "num_leaves": 127,
    "min_data_in_leaf": 500,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "num_threads": 0,
}
MAX_ROUNDS = 2000
EARLY_STOP = 200  # validation gains get small after ~100 rounds but keep coming; 50 stopped arrivals at ~100
COVERAGES = (0.8, 0.9)
# Profile dropout: hide the profile for this share of training stations (all their rows), so
# the model learns to lean on neighbours and context when a station has no history.
DROPOUT_SHARE = 0.15
# Simulated cold start on test: hide the profile for this share of established stations.
SIM_COLD_SHARE = 0.15


def read_sample(path: Path, columns: list[str], n_rows: float | None, seed: int) -> pd.DataFrame:
    """Uniform random sample of about n_rows, read batch by batch to keep memory low."""
    pf = pq.ParquetFile(path)
    total = pf.metadata.num_rows
    frac = 1.0 if n_rows is None else min(1.0, n_rows / total)
    rng = np.random.default_rng(seed)
    parts = []
    for batch in pf.iter_batches(columns=columns, batch_size=1_000_000):
        df = batch.to_pandas()
        if frac < 1.0:
            df = df[rng.random(len(df)) < frac]
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    mu = np.clip(mu, 1e-9, None)
    term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return float(np.mean(2 * (term - (y - mu))))


PROFILE_FLOOR = 0.01  # a profile of exactly 0 would make Poisson deviance infinite


def scores(y: np.ndarray, pred: np.ndarray, deviance: bool = True) -> dict:
    """MAE, RMSE and mean Poisson deviance. Deviance is the right score for a forecast of a
    count's mean; MAE rewards predicting the median, which for sparse counts is often 0.
    Deviance is left out for forecasts that can be exactly 0, where it is infinite."""
    y = y.astype(np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    out = {
        "mae": round(float(np.mean(np.abs(y - pred))), 4),
        "rmse": round(float(np.sqrt(np.mean((y - pred) ** 2))), 4),
    }
    if deviance:
        out["poisson_dev"] = round(poisson_deviance(y, pred), 4)
    return out


def station_subset(keys: pd.Series, share: float, seed: int) -> np.ndarray:
    """Boolean mask over rows: True for rows whose station falls in a seeded random share."""
    uniq = np.sort(keys.unique())
    rng = np.random.default_rng(seed)
    chosen = set(uniq[rng.random(len(uniq)) < share])
    return keys.isin(chosen).values


def hide_profile(df: pd.DataFrame, mask: np.ndarray) -> pd.DataFrame:
    out = df.copy()
    out.loc[mask, PROFILE_FEATURES] = np.nan
    return out


def fit(train: pd.DataFrame, val: pd.DataFrame, features: list[str], target: str) -> lgb.Booster:
    dtrain = lgb.Dataset(train[features], train[target], free_raw_data=False)
    dval = lgb.Dataset(val[features], val[target], reference=dtrain)
    return lgb.train(
        PARAMS,
        dtrain,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)],
    )


Z = {0.8: 1.2816, 0.9: 1.6449}  # central normal quantiles: the band a Poisson model implies
SCALE_GRID = np.round(np.arange(0.0, 6.0001, 0.01), 2)


def integer_band(mean: np.ndarray, sd: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """Integers inside [mean - q*sd, mean + q*sd]; always at least the integer nearest the mean."""
    lo, hi = np.ceil(mean - q * sd), np.floor(mean + q * sd)
    mid = np.round(mean)
    empty = lo > hi
    return np.where(empty, mid, lo), np.where(empty, mid, hi)


def calibrate_scale(y: np.ndarray, mean: np.ndarray, sd: np.ndarray, coverage: float) -> float:
    """Split conformal on the rounded band: smallest grid scale whose calibration coverage,
    with the finite-sample correction, reaches the target. Coverage only grows with scale."""
    n = len(y)
    target = min(1.0, np.ceil((n + 1) * coverage) / n)
    for q in SCALE_GRID:
        lo, hi = integer_band(mean, sd, q)
        if np.mean((y >= lo) & (y <= hi)) >= target:
            return float(q)
    return float(SCALE_GRID[-1])


MIN_GROUP_ROWS = 2000


def group_edges(sd: np.ndarray, min_rows: int = MIN_GROUP_ROWS) -> np.ndarray:
    """sd quantiles at 1/2, 3/4, 7/8, ...: fine resolution in the busy tail, where scales
    differ most, while each group keeps at least min_rows calibration rows."""
    levels, k = [], 1
    while (1 - (1 - 0.5**k)) * len(sd) >= 2 * min_rows:
        levels.append(1 - 0.5**k)
        k += 1
    return np.unique(np.quantile(sd, levels)) if levels else np.array([])


def calibrate_by_group(y, mean, sd, coverage):
    """Mondrian conformal: a separate scale per band of predicted sd (how busy the forecast is).

    A single global scale is dominated by quiet rows; if calibration and test differ in how
    many busy rows they hold (winter val, summer test), a global scale under-covers. Grouping
    by predicted sd makes the scale for a busy row come from busy rows. Returns (edges, scales).
    """
    edges = group_edges(sd)
    g = np.searchsorted(edges, sd, side="right")
    scales = np.array([calibrate_scale(y[g == i], mean[g == i], sd[g == i], coverage) for i in range(len(edges) + 1)])
    return edges, scales


def apply_by_group(mean, sd, edges, scales):
    q = scales[np.searchsorted(edges, sd, side="right")]
    return integer_band(mean, sd, q)


def coverage_and_width(y, lo, hi) -> dict:
    return {
        "coverage": round(float(np.mean((y >= lo) & (y <= hi))), 4),
        "mean_values_in_band": round(float(np.mean(hi - lo + 1)), 3),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("system")
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--reports", type=Path, default=Path("reports"))
    p.add_argument("--train-rows", type=float, default=4e6)
    p.add_argument("--val-rows", type=float, default=2e6)
    p.add_argument("--test-rows", type=float, default=None, help="default: all of test")
    p.add_argument("--reuse-models", action="store_true", help="load saved models instead of training")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exclude", default="", help="comma-separated live features to leave out, e.g. lat,lon")
    p.add_argument("--live-only", action="store_true", help="skip the live+trip ablation models")
    a = p.parse_args(argv)
    excluded = {c for c in a.exclude.split(",") if c}
    live = [c for c in LIVE_FEATURES if c not in excluded]

    feat_dir = a.root / "features" / a.system
    model_dir = a.root / "models" / a.system
    report_dir = a.reports / a.system
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    keep = ["station_key", "bin"] + LIVE_FEATURES + TRIP_FEATURES + TARGETS
    t0 = time.time()
    train = read_sample(feat_dir / "train.parquet", keep, a.train_rows, a.seed)
    val = read_sample(feat_dir / "val.parquet", keep, a.val_rows, a.seed + 1)
    test = read_sample(feat_dir / "test.parquet", keep, a.test_rows, a.seed + 2)
    print(f"loaded train {len(train):,} val {len(val):,} test {len(test):,} in {time.time() - t0:.0f}s", flush=True)

    train = hide_profile(train, station_subset(train["station_key"], DROPOUT_SHARE, a.seed + 10))
    results_dropout = {"train_stations_profile_hidden_share": DROPOUT_SHARE}
    runs = [(t, "live", live) for t in TARGETS]
    if not a.live_only:
        runs += [(f"{k}_h{max(HORIZONS)}", "live+trip", live + TRIP_FEATURES) for k in ("dep", "arr")]

    results: dict = {"rows": {"train": len(train), "val": len(val), "test": len(test)}, "params": PARAMS, "targets": {}}
    results["excluded_features"] = sorted(excluded)
    preds: dict[tuple[str, str], np.ndarray] = {}
    models: dict[tuple[str, str], tuple[lgb.Booster, list[str]]] = {}
    results["profile_dropout"] = results_dropout
    for target, fset, features in runs:
        t0 = time.time()
        path = model_dir / f"{target}__{fset}.txt"
        if a.reuse_models and path.exists():
            booster = lgb.Booster(model_file=str(path))
            booster.best_iteration = booster.current_iteration()
            features = booster.feature_name()  # older models may predate newer features
        else:
            booster = fit(train, val, features, target)
            booster.save_model(str(path))
        models[(target, fset)] = (booster, features)
        pred = booster.predict(test[features], num_threads=0)
        preds[(target, fset)] = pred
        val_pred = booster.predict(val[features], num_threads=0)
        preds[(target, fset, "val")] = val_pred
        entry = results["targets"].setdefault(target, {})
        entry[fset] = scores(test[target].values, pred) | {"rounds": booster.best_iteration}
        if fset == "live":
            gain = pd.Series(booster.feature_importance("gain"), index=features)
            entry["top_features"] = (gain / gain.sum()).sort_values(ascending=False).head(8).round(4).to_dict()
            y = test[target].values
            entry["baselines"] = {"zero": scores(y, np.zeros(len(test)), deviance=False)}
            if target.endswith("_h1"):
                entry["baselines"]["last_15m"] = scores(y, test[f"{target[:3]}_15m"].values, deviance=False)
            if target.endswith(f"_h{max(HORIZONS)}"):
                entry["baselines"]["last_1h"] = scores(y, test[f"{target[:3]}_1h"].values, deviance=False)
            # The profile exists only for stations with training history: compare on those rows.
            prof = test[f"profile_{target}"].values
            has = ~np.isnan(prof)
            entry["profile_rows"] = {
                "share_of_test": round(float(has.mean()), 4),
                "model": scores(y[has], pred[has]),
                "profile": scores(y[has], np.maximum(prof[has], PROFILE_FLOOR)),
            }
        print(f"{target:7s} {fset:9s} rounds={booster.best_iteration:4d} {entry[fset]} {time.time() - t0:.0f}s", flush=True)

    # Cold start. Real: test rows at stations with no training history. Simulated: hide the
    # profile of a random share of established stations and see how much accuracy survives.
    cold = test[PROFILE_FEATURES[0]].isna().values
    sim = station_subset(test["station_key"], SIM_COLD_SHARE, a.seed + 20) & ~cold
    test_sim = hide_profile(test.loc[sim], np.ones(sim.sum(), dtype=bool))
    results["cold_start"] = {"real_cold_share_of_test": round(float(cold.mean()), 4), "simulated_share_of_test": round(float(sim.mean()), 4), "targets": {}}
    for target in TARGETS:
        booster, features = models[(target, "live")]
        y = test[target].values
        nbr = test[f"nbr_profile_{target}"].values
        sim_pred = booster.predict(test_sim[features], num_threads=0)
        results["cold_start"]["targets"][target] = {
            "real_cold": {
                "model": scores(y[cold], preds[(target, "live")][cold]),
                "neighbour_profile": scores(y[cold], np.maximum(np.nan_to_num(nbr[cold]), PROFILE_FLOOR)),
            },
            "simulated_cold": {
                "model_with_own_profile": scores(y[sim], preds[(target, "live")][sim]),
                "model_profile_hidden": scores(y[sim], sim_pred),
                "neighbour_profile": scores(y[sim], np.maximum(np.nan_to_num(nbr[sim]), PROFILE_FLOOR)),
            },
        }
        print(f"cold start {target}: {results['cold_start']['targets'][target]}", flush=True)

    # Breakdown of the headline target, departures in the next 60 minutes, on rows where the
    # profile baseline exists, scored by Poisson deviance.
    h = max(HORIZONS)
    tgt = f"dep_h{h}"
    y, pred, prof = test[tgt].values, preds[(tgt, "live")], test[f"profile_{tgt}"].values
    has_prof = ~np.isnan(prof)
    prof = np.maximum(np.nan_to_num(prof), PROFILE_FLOOR)
    volume = test.groupby("station_key")[tgt].transform("mean")
    groups = {
        "hour": pd.cut(test["hour"], [-1, 5, 9, 15, 19, 23], labels=["00-05", "06-09", "10-15", "16-19", "20-23"]),
        "day_type": np.where((test["is_weekend"] == 1) | (test["is_holiday"] == 1), "weekend/holiday", "weekday"),
        "station_volume": pd.qcut(volume, 3, labels=["quiet", "medium", "busy"]),
        "rain": np.where(test["precipitation"] > 1, "rain >1mm/h", "dry/light"),
    }
    results["breakdown_dep_h4"] = {}
    for name, g in groups.items():
        rows = {}
        for level in pd.Series(g).dropna().unique():
            m = np.asarray(g == level) & has_prof
            rows[str(level)] = {
                "share": round(float(m.mean()), 4),
                "mean_target": round(float(y[m].mean()), 3),
                "dev_model": round(poisson_deviance(y[m].astype(float), pred[m]), 4),
                "dev_profile": round(poisson_deviance(y[m].astype(float), prof[m]), 4),
                "mae_model": round(float(np.mean(np.abs(y[m] - pred[m]))), 4),
                "mae_profile": round(float(np.mean(np.abs(y[m] - prof[m]))), 4),
            }
        results["breakdown_dep_h4"][name] = dict(sorted(rows.items()))

    # Uncertainty on net flow for each horizon: a Poisson-implied band, then the same band
    # with its width calibrated on validation (split conformal). Val is winter and test is
    # summer, so test coverage also shows whether the calibration survives a season change.
    results["net_flow_intervals"] = {}
    for hh in HORIZONS:
        la, ld = preds[(f"arr_h{hh}", "live")], preds[(f"dep_h{hh}", "live")]
        la_v, ld_v = preds[(f"arr_h{hh}", "live", "val")], preds[(f"dep_h{hh}", "live", "val")]
        y_net = (test[f"arr_h{hh}"].values - test[f"dep_h{hh}"].values).astype(np.float64)
        y_net_v = (val[f"arr_h{hh}"].values - val[f"dep_h{hh}"].values).astype(np.float64)
        mean, sd = la - ld, np.sqrt(la + ld)
        mean_v, sd_v = la_v - ld_v, np.sqrt(la_v + ld_v)
        out = {
            "point": {
                "rmse_mean_forecast": round(float(np.sqrt(np.mean((y_net - mean) ** 2))), 4),
                "rmse_zero": round(float(np.sqrt(np.mean(y_net**2))), 4),
                "mae_rounded_forecast": round(float(np.mean(np.abs(y_net - np.round(mean)))), 4),
                "mae_zero": round(float(np.mean(np.abs(y_net))), 4),
            }
        }
        busy = sd >= np.quantile(sd, 0.9)  # the busiest tenth of test forecasts
        for c in COVERAGES:
            q = calibrate_scale(y_net_v, mean_v, sd_v, c)
            edges, scales = calibrate_by_group(y_net_v, mean_v, sd_v, c)
            bands = {
                "poisson": integer_band(mean, sd, Z[c]),
                "conformal": integer_band(mean, sd, q),
                "conformal_by_volume": apply_by_group(mean, sd, edges, scales),
            }
            entry = {}
            for name, (lo, hi) in bands.items():
                entry[name] = coverage_and_width(y_net, lo, hi) | {
                    "coverage_busiest_10pct": round(float(np.mean((y_net[busy] >= lo[busy]) & (y_net[busy] <= hi[busy]))), 4)
                }
            entry["poisson"]["scale"] = Z[c]
            entry["conformal"]["scale"] = q
            entry["conformal_by_volume"]["scales"] = [round(float(x), 2) for x in scales]
            out[f"{int(c * 100)}%"] = entry
        results["net_flow_intervals"][f"{15 * hh}min"] = out

    (report_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({k: v for k, v in results.items() if k != "params"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

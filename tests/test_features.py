import numpy as np
import pandas as pd

from bikecast import features, flows, stations


def test_window_sum_future_and_past():
    x = np.arange(6, dtype=np.float32)[None, :]  # 0..5
    fut = features.window_sum(x, 0, 2)  # t, t+1
    past = features.window_sum(x, -2, 2)  # t-2, t-1
    np.testing.assert_array_equal(fut[0, :5], [1, 3, 5, 7, 9])
    assert np.isnan(fut[0, 5])
    assert np.isnan(past[0, :2]).all()
    np.testing.assert_array_equal(past[0, 2:], [1, 3, 5, 7])


def test_active_mask_drops_long_closures_but_keeps_quiet_days():
    n_days = 20
    dep = np.zeros((1, n_days * 96), dtype=np.float32)
    for d in [0, 2, 3, 12, 19]:  # day 1 is quiet (kept), days 4-11 are a closure (dropped)
        dep[0, d * 96] = 1
    a = features.active_mask(dep, np.zeros_like(dep), n_days)[0].reshape(n_days, 96)[:, 0]
    assert a[[0, 1, 2, 3, 12, 19]].all()
    assert not a[4:12].any()
    assert a[13:19].all()  # 6 quiet days is shorter than CLOSED_RUN_DAYS


def _toy(n_days=14):
    bins = pd.date_range("2026-06-01", periods=n_days * 96, freq="15min")
    rng = np.random.default_rng(0)
    dep = rng.poisson(1.0, len(bins))
    arr = rng.poisson(1.0, len(bins))
    fl = pd.DataFrame({"station_key": "s1", "bin": bins, "dep": dep, "arr": arr, "dep_e": 0, "arr_e": 0})
    fl = fl[(fl.dep + fl.arr) > 0]
    st = pd.DataFrame({"station_key": ["s1"], "lat": [41.9], "lon": [-87.6], "capacity": [15]})
    hours = pd.date_range(bins[0] - pd.Timedelta(hours=3), bins[-1] + pd.Timedelta(hours=1), freq="h")
    wx = pd.DataFrame({"hour": hours, **{c: 1.0 for c in features.WEATHER_COLS}})
    return bins, dep, arr, fl, st, wx


def test_build_targets_lags_and_no_profile_leakage(tmp_path):
    bins, dep, arr, fl, st, wx = _toy()
    split = features.Split(val_start="2026-06-08", test_start="2026-06-11")
    counts = features.build(fl, st, wx, "2026-06-01", "2026-06-15", split, tmp_path)
    assert set(counts) == {"train", "val", "test"} and all(counts.values())
    df = pd.concat(pd.read_parquet(tmp_path / f"{k}.parquet") for k in counts).sort_values("bin").reset_index(drop=True)

    i = int(np.flatnonzero(bins == pd.Timestamp("2026-06-09 08:00"))[0])
    row = df[df.bin == bins[i]].iloc[0]
    assert row.dep_h1 == dep[i] and row.dep_h4 == dep[i : i + 4].sum()
    assert row.arr_h2 == arr[i : i + 2].sum()
    assert row.net_1h == (arr[i - 4 : i] - dep[i - 4 : i]).sum()
    assert row.dep_15m == dep[i - 1]

    # Profile for a val row = mean over train days only (all weekdays here: Jun 1-5 2026, Mon-Fri).
    train_days = [d for d in range(7) if pd.Timestamp("2026-06-01") + pd.Timedelta(days=d) < pd.Timestamp("2026-06-06")]
    b = i % 96
    expected = np.mean([dep[d * 96 + b] for d in train_days])
    assert abs(row.profile_dep_h1 - expected) < 1e-5
    # A train row's profile leaves its own day out.
    j = int(np.flatnonzero(bins == pd.Timestamp("2026-06-02 08:00"))[0])
    trow = df[df.bin == bins[j]].iloc[0]
    loo = np.mean([dep[d * 96 + b] for d in train_days if d != 1])
    assert abs(trow.profile_dep_h1 - loo) < 1e-5
    assert set(features.LIVE_FEATURES + features.TRIP_FEATURES + features.TARGETS) <= set(df.columns)


def test_resolve_prefers_short_name_then_name_then_nearest():
    gbfs = pd.DataFrame(
        {
            "station_id": ["A", "B", "C"],
            "short_name": ["CHI1", "CHI2", None],
            "name": ["Oak & Elm", "Pine & 1st", "Public Rack - Lake"],
            "lat": [41.900, 41.910, 41.920],
            "lon": [-87.60, -87.61, -87.62],
            "capacity": [10, 12, 2],
        }
    )
    pairs = pd.DataFrame(
        {
            "raw_id": ["CHI1", "13001", "999", "777", "CHI2"],
            "raw_name": ["Oak & Elm", "pine &  1st", "Unnamed", "Far Away", "Pine & 1st"],
            "trips": [10, 10, 10, 10, 10],
            "lat": [41.900, 41.910, 41.9202, 42.5, 41.95],  # last: ID reused 4.5 km away
            "lng": [-87.60, -87.61, -87.6201, -87.9, -87.61],
            "first_seen": pd.Timestamp("2025-01-01"),
            "last_seen": pd.Timestamp("2025-02-01"),
            "coord_source": "classic",
        }
    )
    r = stations.resolve(pairs, gbfs)
    assert list(r.method) == ["short_name", "name", "nearest", "retired", "moved"]
    assert list(r.station_key[:3]) == ["A", "B", "C"]
    assert r.station_key[3].startswith("retired:") and r.station_key[4].startswith("retired:")
    st = stations.station_table(r, gbfs).set_index("station_key")
    assert st.loc["A", "kind"] == "dock" and st.loc["C", "kind"] == "public_rack"


def test_weighted_median_ignores_outliers():
    v = np.array([41.88, 41.88, 41.88, 10.0])
    assert stations.weighted_median(v, np.array([5, 5, 5, 1.0])) == 41.88


def test_month_flows_counts_departures_and_arrivals():
    t = pd.Timestamp("2026-06-01 08:05")
    trips = pd.DataFrame(
        {
            "start_station_id": ["x", "x", None],
            "start_station_name": ["X", "X", None],
            "end_station_id": ["y", "x", "y"],
            "end_station_name": ["Y", "X", "Y"],
            "started_at": [t, t, t],
            "ended_at": [t + pd.Timedelta(minutes=12), t + pd.Timedelta(minutes=3), t],
            "rideable_type": ["electric_bike", "classic_bike", "electric_bike"],
        }
    )
    km = pd.Series(["X", "Y"], index=pd.MultiIndex.from_tuples([("x", "X"), ("y", "Y")]))
    f = flows.month_flows(trips, km).set_index(["station_key", "bin"])
    assert f.loc[("X", pd.Timestamp("2026-06-01 08:00")), "dep"] == 2
    assert f.loc[("X", pd.Timestamp("2026-06-01 08:00")), "dep_e"] == 1
    assert f.loc[("X", pd.Timestamp("2026-06-01 08:00")), "arr"] == 1
    assert f.loc[("Y", pd.Timestamp("2026-06-01 08:15")), "arr"] == 1  # 08:17 arrival
    assert f.loc[("Y", pd.Timestamp("2026-06-01 08:00")), "arr"] == 1  # dockless start, docked end


def test_smooth_hourly_spreads_each_rounded_hour_over_its_four_bins():
    from bikecast.features import smooth_hourly

    x = np.zeros((1, 96), dtype=np.float32)
    x[0, 42] = 4  # 10:30 rounds to 11:00, whose hour covers 10:30-11:29 = bins 42..45
    out = smooth_hourly(x)
    assert np.allclose(out[0, 42:46], 1)
    assert out.sum() == 4
    assert np.allclose(smooth_hourly(out), out)  # already-rounded data passes through


def test_holdout_split_labels_only_the_window_as_test():
    import pandas as pd
    from bikecast.features import Holdout

    t = pd.DatetimeIndex(["2025-04-30 23:45", "2025-05-01", "2025-05-31 23:45", "2025-06-01"])
    assert list(Holdout("2025-05-01", "2025-06-01").label(t)) == ["train", "test", "test", "train"]

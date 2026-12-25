import numpy as np
import pandas as pd

from bikecast import coldstart, model


def _line_of_stations():
    # Five stations ~111 m apart along a meridian; station 4 has no training history.
    lat = 41.9 + np.arange(5) * 0.001
    lon = np.full(5, -87.6)
    train_days = np.array([400, 400, 400, 400, 0])
    return lat, lon, train_days


def test_neighbours_exclude_self_and_stations_without_history():
    lat, lon, days = _line_of_stations()
    idx, dist = coldstart.neighbour_index(lat, lon, days, k=2)
    assert idx.shape == (5, 2)
    for i in range(5):
        assert i not in idx[i]
        assert 4 not in idx[i]
    assert set(idx[4]) == {3, 2}  # the new station borrows from its two nearest
    assert np.all(np.diff(dist, axis=1) >= 0)


def test_neighbour_profiles_are_inverse_distance_weighted():
    lat, lon, days = _line_of_stations()
    idx, dist = coldstart.neighbour_index(lat, lon, days, k=2)
    prof = np.zeros((5, 2, 96), dtype=np.float32)
    prof[:, :, :] = np.arange(5)[:, None, None]  # station i's profile is i everywhere
    prof[4] = np.nan
    out = coldstart.neighbour_profiles({"p": prof}, idx, dist)["p"]
    w = 1 / (dist[4] + coldstart.IDW_OFFSET_M)
    expected = (w * prof[idx[4], 0, 0]).sum() / w.sum()
    assert abs(out[4, 0, 0] - expected) < 1e-5
    assert 2 < out[4, 0, 0] < 3  # between its neighbours' values, closer to station 3


def test_context_counts_and_center():
    lat, lon, days = _line_of_stations()
    st = pd.DataFrame({"lat": lat, "lon": lon, "capacity": 10})
    idx, dist = coldstart.neighbour_index(lat, lon, days, k=2)
    ctx = coldstart.context(st, st, dist)
    assert list(ctx["n_docks_500m"]) == [4, 4, 4, 4, 4]  # all others within ~450 m, self excluded
    assert ctx["dist_center_km"].idxmin() == 2  # middle station is the centre
    assert set(ctx.columns) == set(coldstart.CONTEXT_FEATURES)


def test_station_subset_hides_whole_stations():
    keys = pd.Series(np.repeat([f"s{i}" for i in range(200)], 10))
    m = model.station_subset(keys, 0.15, seed=0)
    per_station = pd.Series(m).groupby(keys.values).agg(["min", "max"])
    assert (per_station["min"] == per_station["max"]).all()  # all-or-nothing per station
    assert 0.08 < m.mean() < 0.22
    df = pd.DataFrame({"station_key": keys, **{c: 1.0 for c in model.PROFILE_FEATURES}})
    hidden = model.hide_profile(df, m)
    assert hidden.loc[m, model.PROFILE_FEATURES].isna().all().all()
    assert hidden.loc[~m, model.PROFILE_FEATURES].notna().all().all()

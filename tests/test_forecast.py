import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from bikecast import forecast
from bikecast.forecast import bikes_at, empty_full_prob, poisson_pmf


def test_poisson_pmf_sums_to_one_and_matches_mean():
    lam = np.array([0.01, 1.5, 12.0])
    p = poisson_pmf(lam)
    assert np.allclose(p.sum(axis=1), 1)
    assert np.allclose(p @ np.arange(p.shape[1]), lam)


def test_empty_full_prob_matches_simulation():
    rng = np.random.default_rng(0)
    bikes, docks = np.array([2, 0, 9]), np.array([10, 4, 1])
    la, ld = np.array([1.0, 0.5, 2.0]), np.array([3.0, 0.2, 0.5])
    pe, pf = empty_full_prob(bikes, docks, la, ld)
    n = 200_000
    end = bikes[:, None] + rng.poisson(la[:, None], (3, n)) - rng.poisson(ld[:, None], (3, n))
    assert np.allclose(pe, (end <= 0).mean(axis=1), atol=0.01)
    assert np.allclose(pf, (end >= (bikes + docks)[:, None]).mean(axis=1), atol=0.01)


def test_bikes_at_uses_last_recent_snapshot():
    snaps = pd.DataFrame(
        {
            "snapshot_ts": [1000, 1000, 1300, 1300],
            "station_id": ["a", "b", "a", "b"],
            "num_bikes_available": [5, 1, 3, 2],
        }
    )
    assert bikes_at(snaps, 1299).to_dict() == {"a": 5.0, "b": 1.0}
    assert bikes_at(snaps, 1400).to_dict() == {"a": 3.0, "b": 2.0}
    assert bikes_at(snaps, 5000).empty  # older than MAX_SNAPSHOT_AGE_S


def test_run_scales_only_the_empty_and_full_chances(tmp_path, monkeypatch):
    now = datetime(2027, 1, 1, 20, 0, tzinfo=timezone.utc)
    st = pd.DataFrame({"station_id": ["a", "b"], "name": ["A", "B"], "lat": [49.2, 49.3], "lon": [-123.1, -123.0], "capacity": [10, 10]})
    snaps = pd.DataFrame({"snapshot_ts": int(now.timestamp()), "station_id": ["a", "b"], "num_bikes_available": [1, 9], "num_ebikes_available": 0,
                          "num_docks_available": [9, 1], "is_renting": 1, "is_returning": 1})

    class Model:
        def __init__(self, model_file):
            pass

        def feature_name(self):
            return ["capacity"]

        def predict(self, X, num_threads):
            return np.ones(len(X))

    monkeypatch.setattr(forecast.np, "load", lambda *a, **k: {})
    monkeypatch.setattr(forecast, "latest_stations", lambda root: st)
    monkeypatch.setattr(forecast, "recent_snapshots", lambda store, now: snaps)
    monkeypatch.setattr(forecast, "weather_now", lambda *a: {})
    monkeypatch.setattr(forecast, "features_now", lambda *a: pd.DataFrame({"capacity": [10.0, 10.0], forecast.PROFILE_FEATURES[0]: 1.0}))
    monkeypatch.setattr(forecast.lgb, "Booster", Model)
    limits = tmp_path / "limits.json"
    limits.write_text(json.dumps({"empty": 0.5, "full": 0.25}))
    go = lambda path: forecast.run(tmp_path, tmp_path, tmp_path, scale_path=tmp_path / "none", limits_path=path, now=now)["stations"]
    plain, scaled = go(tmp_path / "none"), go(limits)
    one = np.ones(1)
    assert scaled[0]["f"][0]["p_empty"] == round(float(empty_full_prob([1], [9], one, one * 0.5)[0][0]), 3) < plain[0]["f"][0]["p_empty"]
    assert scaled[1]["f"][0]["p_full"] == round(float(empty_full_prob([9], [1], one * 0.25, one)[1][0]), 3) < plain[1]["f"][0]["p_full"]
    for p, s in zip(plain, scaled):
        for k in ("arr", "dep", "bikes", "lo", "hi"):
            assert p["f"][0][k] == s["f"][0][k]

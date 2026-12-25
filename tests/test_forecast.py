import numpy as np
import pandas as pd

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

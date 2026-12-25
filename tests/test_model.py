import numpy as np

from bikecast import model


def test_integer_band_keeps_nearest_integer_when_narrow():
    lo, hi = model.integer_band(np.array([0.3, -1.6, 2.0]), np.array([1.0, 1.0, 1.0]), 0.0)
    np.testing.assert_array_equal(lo, [0, -2, 2])
    np.testing.assert_array_equal(hi, [0, -2, 2])


def test_integer_band_contains_integers_in_continuous_band():
    lo, hi = model.integer_band(np.array([0.4]), np.array([1.0]), 1.5)  # [-1.1, 1.9]
    assert (lo[0], hi[0]) == (-1, 1)


def test_calibrate_scale_reaches_target_and_is_minimal():
    rng = np.random.default_rng(0)
    lam_a, lam_d = rng.uniform(0.1, 3, 20000), rng.uniform(0.1, 3, 20000)
    # overdispersed truth: negative binomial counts with the same means
    def nb(lam, k=1.5):
        return rng.negative_binomial(k, k / (k + lam))
    y = (nb(lam_a) - nb(lam_d)).astype(float)
    mean, sd = lam_a - lam_d, np.sqrt(lam_a + lam_d)
    q = model.calibrate_scale(y, mean, sd, 0.9)
    lo, hi = model.integer_band(mean, sd, q)
    assert np.mean((y >= lo) & (y <= hi)) >= 0.9
    lo2, hi2 = model.integer_band(mean, sd, q - 0.01)
    assert np.mean((y >= lo2) & (y <= hi2)) < 0.9 + 1e-3
    assert q > model.Z[0.9]  # overdispersion needs a wider band than Poisson implies


def test_poisson_deviance_zero_for_perfect_forecast():
    y = np.array([0.0, 1.0, 3.0])
    assert abs(model.poisson_deviance(y, y + 1e-12)) < 1e-6


def test_group_calibration_survives_a_shift_toward_busy_rows():
    rng = np.random.default_rng(1)

    def sample(n, busy_share):
        busy = rng.random(n) < busy_share
        lam = np.where(busy, rng.uniform(3, 8, n), rng.uniform(0.05, 0.5, n))
        k = 1.0
        y = rng.negative_binomial(k, k / (k + lam)) - rng.negative_binomial(k, k / (k + lam))
        return y.astype(float), np.zeros(n), np.sqrt(2 * lam)

    y_c, m_c, sd_c = sample(40000, 0.05)  # quiet calibration period
    y_t, m_t, sd_t = sample(40000, 0.5)  # busy test period
    lo, hi = model.integer_band(m_t, sd_t, model.calibrate_scale(y_c, m_c, sd_c, 0.9))
    global_cov = np.mean((y_t >= lo) & (y_t <= hi))
    edges, scales = model.calibrate_by_group(y_c, m_c, sd_c, 0.9)
    lo, hi = model.apply_by_group(m_t, sd_t, edges, scales)
    hit = (y_t >= lo) & (y_t <= hi)
    assert hit.mean() > global_cov + 0.03
    # Groups the calibration data covers well hit the target. The top group can still fall
    # short: test rows there are busier than any calibration row, which no scale can know.
    g = np.searchsorted(edges, sd_t, side="right")
    for i in range(len(scales) - 1):
        assert hit[g == i].mean() >= 0.88

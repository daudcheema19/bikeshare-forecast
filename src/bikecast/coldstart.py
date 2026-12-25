"""Priors for stations without their own history: neighbours and location context.

A station that opened after the training period has no `profile_*` (its usual flow for the
time of day), which is the model's strongest feature. These features stand in for it, and
every one of them can be computed for a brand-new station from the GBFS station list plus
the profiles of the stations around it:

  nbr_profile_*    inverse-distance-weighted mean profile of the K nearest other stations
                   that have at least MIN_TRAIN_DAYS of training history
  nbr_dist_m       mean distance to those neighbours (how far the prior is borrowed from)
  n_docks_500m     live docks within 500 m and 1 km: how dense the network is around it
  n_docks_1km
  dist_center_km   distance to the capacity-weighted centre of the network (computable for
                   any city from GBFS alone)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .stations import haversine_m

K_NEIGHBOURS = 5
MIN_TRAIN_DAYS = 28
IDW_OFFSET_M = 200.0  # keeps one very close neighbour from taking all the weight

CONTEXT_FEATURES = ["nbr_dist_m", "n_docks_500m", "n_docks_1km", "dist_center_km"]


def pairwise_m(lat_a, lon_a, lat_b, lon_b) -> np.ndarray:
    return haversine_m(
        np.asarray(lat_a, float)[:, None], np.asarray(lon_a, float)[:, None],
        np.asarray(lat_b, float)[None, :], np.asarray(lon_b, float)[None, :],
    )


def neighbour_index(lat, lon, train_days, k: int = K_NEIGHBOURS) -> tuple[np.ndarray, np.ndarray]:
    """For each station: indices of and distances to its k nearest *other* stations with enough
    training history. Shapes (n, k)."""
    d = pairwise_m(lat, lon, lat, lon)
    np.fill_diagonal(d, np.inf)
    d[:, np.asarray(train_days) < MIN_TRAIN_DAYS] = np.inf
    k = min(k, int(np.isfinite(d).any(axis=0).sum()))
    idx = np.argsort(d, axis=1)[:, :k]
    return idx, np.take_along_axis(d, idx, axis=1)


def neighbour_profiles(profiles: dict[str, np.ndarray], idx: np.ndarray, dist: np.ndarray) -> dict[str, np.ndarray]:
    """profiles: name -> (n, 2, 96) per-station means. Returns name -> (n, 2, 96) IDW means."""
    w = 1.0 / (dist + IDW_OFFSET_M)
    out = {}
    for name, p in profiles.items():
        nb = p[idx]  # (n, k, 2, 96)
        ok = ~np.isnan(nb)
        ww = np.where(ok, w[:, :, None, None], 0.0)
        num = np.where(ok, nb, 0.0) * ww
        den = ww.sum(axis=1)
        out[name] = np.divide(num.sum(axis=1), den, out=np.full(den.shape, np.nan), where=den > 0).astype(np.float32)
    return out


def context(stations: pd.DataFrame, all_docks: pd.DataFrame, dist: np.ndarray) -> pd.DataFrame:
    """Location context per station (rows aligned with `stations`)."""
    d = pairwise_m(stations["lat"], stations["lon"], all_docks["lat"], all_docks["lon"])
    cap = all_docks["capacity"].astype(float).fillna(all_docks["capacity"].astype(float).median()).values
    c_lat = np.average(all_docks["lat"].astype(float), weights=cap)
    c_lon = np.average(all_docks["lon"].astype(float), weights=cap)
    center = haversine_m(stations["lat"].astype(float).values, stations["lon"].astype(float).values, c_lat, c_lon)
    return pd.DataFrame(
        {
            "nbr_dist_m": (dist.mean(axis=1) if dist.shape[1] else np.full(len(dist), np.nan)).astype(np.float32),
            # a station counts itself if it is in all_docks; subtract it out
            "n_docks_500m": ((d <= 500).sum(axis=1) - (d.min(axis=1) < 1)).astype(np.int16),
            "n_docks_1km": ((d <= 1000).sum(axis=1) - (d.min(axis=1) < 1)).astype(np.int16),
            "dist_center_km": (center / 1000).astype(np.float32),
        },
        index=stations.index,
    )

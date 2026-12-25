"""Hourly historical weather from Open-Meteo's archive API (free, no key).

Rain and cold change bike demand more than almost anything else, so weather is a feature.
In production the model would use a weather forecast for the same hour; training on
observed weather is the standard stand-in and slightly flatters the model, which the
write-up should say.
"""

from __future__ import annotations

import urllib.parse

import pandas as pd

from .gbfs import fetch_json

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
VARS = ["temperature_2m", "apparent_temperature", "precipitation", "rain", "snowfall", "wind_speed_10m", "cloud_cover"]


def hourly(lat: float, lon: float, start: str, end: str, tz: str) -> pd.DataFrame:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(VARS),
        "timezone": tz,
    }
    data = fetch_json(f"{ARCHIVE}?{urllib.parse.urlencode(params)}", timeout=120)["hourly"]
    df = pd.DataFrame(data)
    df["hour"] = pd.to_datetime(df.pop("time"))
    # Local time repeats an hour on the fall-back night; average the duplicate.
    return df.groupby("hour", as_index=False).mean()

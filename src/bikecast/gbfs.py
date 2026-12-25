"""Fetch GBFS feeds and normalize v2.x and v3.0 into one schema.

GBFS v2 and v3 differ in ways that matter here:
- discovery: v2 nests feeds under a language key (data.en.feeds), v3 lists them in data.feeds
- timestamps: v2 uses POSIX seconds, v3 uses RFC 3339 strings
- counts: v2 says num_bikes_available, v3 says num_vehicles_available
- names: v2 uses plain strings, v3 uses lists of {language, text}
- booleans: some v2 feeds send 0/1
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime

USER_AGENT = "bikecast-collector/0.1"

STATUS_COLUMNS = [
    "system",
    "snapshot_ts",
    "feed_last_updated",
    "station_id",
    "num_bikes_available",
    "num_ebikes_available",
    "num_docks_available",
    "is_installed",
    "is_renting",
    "is_returning",
    "last_reported",
]

STATION_COLUMNS = ["system", "station_id", "short_name", "name", "lat", "lon", "capacity"]


def fetch_json(url: str, timeout: float = 20.0, retries: int = 3) -> dict:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except Exception as err:  # network errors, bad JSON
            last_err = err
            time.sleep(2**attempt)
    raise RuntimeError(f"failed to fetch {url}: {last_err}")


def to_epoch(value) -> int | None:
    """POSIX seconds (v2) or RFC 3339 string (v3) -> int seconds."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return int(datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp())


def to_bool(value) -> int | None:
    if value is None:
        return None
    return int(bool(value))


def localized(value, lang: str = "en") -> str | None:
    """v2 plain string, or v3 list of {language, text}."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, list) and value:
        for item in value:
            if item.get("language", "").startswith(lang):
                return item.get("text")
        return value[0].get("text")
    return str(value)


def feed_urls(discovery: dict, lang: str = "en") -> dict[str, str]:
    data = discovery.get("data", {})
    if "feeds" in data:  # v3
        feeds = data["feeds"]
    elif lang in data:  # v2
        feeds = data[lang]["feeds"]
    else:  # v2 without the preferred language
        feeds = next(iter(data.values()))["feeds"]
    return {f["name"]: f["url"] for f in feeds}


def electric_type_ids(vehicle_types: dict | None) -> set[str]:
    if not vehicle_types:
        return set()
    return {
        vt["vehicle_type_id"]
        for vt in vehicle_types.get("data", {}).get("vehicle_types", [])
        if vt.get("propulsion_type") not in (None, "human")
    }


def normalize_status(
    system: str, payload: dict, snapshot_ts: int, electric_ids: set[str] = frozenset()
) -> list[dict]:
    feed_last_updated = to_epoch(payload.get("last_updated"))
    rows = []
    for st in payload.get("data", {}).get("stations", []):
        bikes = st.get("num_vehicles_available", st.get("num_bikes_available"))
        ebikes = st.get("num_ebikes_available")
        if ebikes is None and electric_ids and "vehicle_types_available" in st:
            ebikes = sum(
                vt.get("count", 0)
                for vt in st["vehicle_types_available"]
                if vt.get("vehicle_type_id") in electric_ids
            )
        rows.append(
            {
                "system": system,
                "snapshot_ts": snapshot_ts,
                "feed_last_updated": feed_last_updated,
                "station_id": str(st["station_id"]),
                "num_bikes_available": bikes,
                "num_ebikes_available": ebikes,
                "num_docks_available": st.get("num_docks_available"),
                "is_installed": to_bool(st.get("is_installed")),
                "is_renting": to_bool(st.get("is_renting")),
                "is_returning": to_bool(st.get("is_returning")),
                "last_reported": to_epoch(st.get("last_reported")),
            }
        )
    return rows


def normalize_stations(system: str, payload: dict) -> list[dict]:
    rows = []
    for st in payload.get("data", {}).get("stations", []):
        rows.append(
            {
                "system": system,
                "station_id": str(st["station_id"]),
                # Lyft systems put the ID used in trip histories in short_name
                "short_name": localized(st.get("short_name")),
                "name": localized(st.get("name")),
                "lat": st.get("lat"),
                "lon": st.get("lon"),
                "capacity": st.get("capacity"),
            }
        )
    return rows


@dataclass
class Snapshot:
    status: list[dict]
    stations: list[dict]


def snapshot(system: str, discovery_url: str, with_stations: bool = True) -> Snapshot:
    urls = feed_urls(fetch_json(discovery_url))
    snapshot_ts = int(time.time())
    vehicle_types = fetch_json(urls["vehicle_types"]) if "vehicle_types" in urls else None
    status = normalize_status(
        system, fetch_json(urls["station_status"]), snapshot_ts, electric_type_ids(vehicle_types)
    )
    stations = (
        normalize_stations(system, fetch_json(urls["station_information"])) if with_stations else []
    )
    return Snapshot(status=status, stations=stations)

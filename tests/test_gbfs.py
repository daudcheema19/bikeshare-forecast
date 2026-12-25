"""Normalization tests, with payloads trimmed from the real Mobi (v3.0) and Divvy (v2.3) feeds."""

import gzip
import csv
import io
import zipfile

from bikecast import collect, gbfs, trips

V3_DISCOVERY = {
    "data": {"feeds": [{"name": "station_status", "url": "https://x/status.json"}]},
    "last_updated": "2026-12-25T04:09:03Z",
    "version": "3.0",
}
V2_DISCOVERY = {
    "data": {"en": {"feeds": [{"name": "station_status", "url": "https://y/status.json"}]}},
    "last_updated": 1798171491,
    "version": "2.3",
}

V3_VEHICLE_TYPES = {
    "data": {
        "vehicle_types": [
            {"vehicle_type_id": "1", "propulsion_type": "human"},
            {"vehicle_type_id": "2", "propulsion_type": "electric_assist"},
            {"vehicle_type_id": "3", "propulsion_type": "electric_assist"},
        ]
    }
}
V3_STATUS = {
    "last_updated": "2026-12-25T04:09:36Z",
    "data": {
        "stations": [
            {
                "station_id": "0008",
                "is_installed": True,
                "is_renting": True,
                "is_returning": False,
                "last_reported": "2026-12-25T04:09:38Z",
                "num_docks_available": 8,
                "num_vehicles_available": 9,
                "vehicle_types_available": [
                    {"vehicle_type_id": "3", "count": 1},
                    {"vehicle_type_id": "1", "count": 6},
                    {"vehicle_type_id": "2", "count": 2},
                ],
            }
        ]
    },
}
V2_STATUS = {
    "last_updated": 1798171491,
    "data": {
        "stations": [
            {
                "station_id": 2209665962787237634,
                "num_bikes_available": 5,
                "num_ebikes_available": 2,
                "num_docks_available": 6,
                "is_installed": 1,
                "is_renting": 1,
                "is_returning": 0,
                "last_reported": 1798171491,
            }
        ]
    },
}


def test_feed_urls_v2_and_v3():
    assert gbfs.feed_urls(V3_DISCOVERY) == {"station_status": "https://x/status.json"}
    assert gbfs.feed_urls(V2_DISCOVERY) == {"station_status": "https://y/status.json"}


def test_feed_urls_v2_falls_back_to_first_language():
    disc = {"data": {"fr": {"feeds": [{"name": "station_status", "url": "u"}]}}}
    assert gbfs.feed_urls(disc) == {"station_status": "u"}


def test_to_epoch_handles_both_formats():
    assert gbfs.to_epoch("2026-12-25T04:09:38Z") == gbfs.to_epoch(1798171778)
    assert gbfs.to_epoch("2026-12-25T04:09:38+00:00") == 1798171778
    assert gbfs.to_epoch(None) is None


def test_normalize_v3_status_counts_ebikes_from_vehicle_types():
    ids = gbfs.electric_type_ids(V3_VEHICLE_TYPES)
    (row,) = gbfs.normalize_status("mobi", V3_STATUS, snapshot_ts=100, electric_ids=ids)
    assert row["num_bikes_available"] == 9
    assert row["num_ebikes_available"] == 3
    assert row["is_returning"] == 0 and row["is_renting"] == 1
    assert row["last_reported"] == 1798171778
    assert set(row) == set(gbfs.STATUS_COLUMNS)


def test_normalize_v2_status():
    (row,) = gbfs.normalize_status("divvy", V2_STATUS, snapshot_ts=100)
    assert row["station_id"] == "2209665962787237634"
    assert row["num_bikes_available"] == 5
    assert row["num_ebikes_available"] == 2
    assert row["feed_last_updated"] == 1798171491


def test_normalize_stations_localized_names():
    v3 = {"data": {"stations": [{"station_id": "0008", "name": [{"language": "en", "text": "7th & Ash"}],
                                 "lat": 49.26, "lon": -123.11, "capacity": 16}]}}
    v2 = {"data": {"stations": [{"station_id": "18", "name": "Keeler Ave", "short_name": "CHI00959",
                                 "lat": 41.9, "lon": -87.7, "capacity": 15}]}}
    assert gbfs.normalize_stations("mobi", v3)[0]["name"] == "7th & Ash"
    row = gbfs.normalize_stations("divvy", v2)[0]
    assert row["short_name"] == "CHI00959" and row["name"] == "Keeler Ave"


def test_collect_writes_snapshot_and_daily_stations(tmp_path, monkeypatch):
    calls = []

    def fake_snapshot(system, url, with_stations=True):
        calls.append(with_stations)
        rows = gbfs.normalize_status(system, V2_STATUS, snapshot_ts=100)
        st = [{"system": system, "station_id": "1", "short_name": None, "name": "A",
               "lat": 1.0, "lon": 2.0, "capacity": 10}] if with_stations else []
        return gbfs.Snapshot(status=rows, stations=st)

    monkeypatch.setattr(collect, "snapshot", fake_snapshot)
    path, n = collect.collect("divvy", tmp_path)
    collect.collect("divvy", tmp_path)

    assert n == 1 and path.exists()
    assert calls == [True, False]  # station info fetched once per day
    with gzip.open(path, "rt") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["num_bikes_available"] == "5"
    assert len(list((tmp_path / "stations" / "divvy").glob("*.csv.gz"))) == 1


def test_read_trip_zip_merges_split_csvs(tmp_path):
    header = ",".join(trips.TRIP_COLUMNS)
    row = "r{i},classic_bike,2026-11-01 08:00:00,2026-11-01 08:10:00.123,A,1,B,2,41.0,-87.0,41.1,-87.1,member"
    buf = tmp_path / "202611.zip"
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("part1.csv", header + "\n" + row.format(i=1) + "\n")
        zf.writestr("part2.csv", header + "\n" + row.format(i=2) + "\n")
        zf.writestr("__MACOSX/._part1.csv", "junk")
    df = trips.read_trip_zip(buf)
    assert list(df["ride_id"]) == ["r1", "r2"]
    assert str(df["started_at"].dtype).startswith("datetime64")
    assert df["start_station_id"].iloc[0] == "1"


def test_months_range():
    assert trips.months("2025-11", "2026-02") == ["202511", "202512", "202601", "202602"]

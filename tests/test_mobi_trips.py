import pandas as pd

from bikecast import mobi_trips

CODED = b"""Departure,Return,Bike,Electric bike,Departure station,Return station,Duration (sec.)
2026-07-01 11:00:00,2026-07-01 12:00:00,1,True,0026 Beatty & Robson,0047 Chilco & Beach,1800
"""
NAME_ONLY = b"""Departure,Return,Bike,Electric bike,Departure station,Return station,Duration (sec.),Manager
2025/05/31 18:40:00,2025/05/31 19:00:00,2,FALSE,Beatty & Robson,Chilco & Beach,1200,TRUE
"""


def test_parse_reads_codes_and_converts_utc_months():
    a = mobi_trips.parse(CODED)
    assert a.loc[0, ["start_id", "start_name", "end_id"]].tolist() == ["0026", "Beatty & Robson", "0047"]
    assert bool(a.loc[0, "electric"]) and not a["exact"].iloc[0]
    b = mobi_trips.parse(NAME_ONLY, utc=True)
    assert b.loc[0, "departed_at"] == pd.Timestamp("2025-05-31 11:40")  # UTC-7 in summer
    assert pd.isna(b.loc[0, "start_id"]) and bool(b.loc[0, "staff"])


def test_name_only_rows_get_codes_and_rounded_trips_spread_over_the_hour():
    trips = pd.concat([mobi_trips.parse(CODED), mobi_trips.parse(NAME_ONLY)], ignore_index=True)
    gbfs = pd.DataFrame({"station_id": ["0026", "0047"], "name": ["Beatty & Robson", "Chilco & Beach"]})
    trips, info = mobi_trips.fill_station_ids(trips, gbfs)
    assert trips["start_id"].tolist() == ["0026", "0026"] and info["start_name_only_matched_share"] == 1.0
    f = mobi_trips.flows(trips.iloc[:1], ["0026", "0047"])
    dep = f[f["station_key"] == "0026"].set_index("bin")["dep"]
    assert dep.to_dict() == {pd.Timestamp(f"2026-07-01 {t}"): 0.25 for t in ("10:30", "10:45", "11:00", "11:15")}

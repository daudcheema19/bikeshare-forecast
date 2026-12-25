# bikecast

Forecast how many bikes and free docks a bike-share station will have 15–60 minutes from now,
with uncertainty, for any city that publishes a [GBFS](https://github.com/MobilityData/gbfs) feed.

The model is developed on years of public trip history from Chicago (Divvy) and New York
(Citi Bike), and runs live on Vancouver's Mobi.

> Work in progress. Right now this repo collects data; modelling comes next.

## Data

| System | City | Live feed | Trip history |
|---|---|---|---|
| Mobi | Vancouver | GBFS 3.0, polled every 5 min into the `data` branch | none published, so we build it by polling |
| Divvy | Chicago | GBFS 2.3 | monthly since 2020-04 |
| Citi Bike | New York | GBFS 2.3 | monthly since 2024-01 (yearly before that) |

GBFS 2.x and 3.0 differ in field names, timestamp formats and how they list feeds.
`bikecast.gbfs` normalizes both into one schema, so adding a city is one entry in
`bikecast/systems.py`.

Things worth knowing about the data:
- About 18% of Divvy trips have no start station: they are dockless e-bike rides.
- Trip files identify stations by the GBFS `short_name` (e.g. `CHI00959`), not `station_id`.
- Trip data doesn't record bikes the operator moves by truck, so station counts rebuilt
  from trips drift. The live feed is the ground truth.

## Usage

```sh
uv sync

# one snapshot of every system's live feed into ./data
uv run python -m bikecast.collect

# download trip history and convert it to Parquet
uv run python -m bikecast.trips divvy 2026-01 2026-11

uv run pytest
```

## Layout

```
data/snapshots/<system>/<YYYY>/<MM>/<DD>/<HHMMSS>Z.csv.gz   one file per snapshot
data/stations/<system>/<YYYY-MM-DD>.csv.gz                  station info, once a day
data/trips/<system>/<YYYYMM>.parquet                        trip history
```

Live Mobi snapshots are committed to the `data` branch by
[`.github/workflows/collect.yml`](.github/workflows/collect.yml). Everything under `data/`
on your machine is git-ignored.

## Data sources

- Mobi, Divvy and Citi Bike GBFS feeds, found through the
  [MobilityData systems catalog](https://github.com/MobilityData/gbfs/blob/master/systems.csv)
- [Divvy trip data](https://divvybikes.com/system-data) and
  [Citi Bike trip data](https://citibikenyc.com/system-data), each under its operator's data license

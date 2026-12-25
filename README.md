# bikecast

Forecast how many bikes and free docks a bike-share station will have 15–60 minutes from now,
with uncertainty, for any city that publishes a [GBFS](https://github.com/MobilityData/gbfs) feed.

The model is developed on years of public trip history from Chicago (Divvy) and New York
(Citi Bike), and runs live on Vancouver's Mobi.

> Work in progress. Data collection and the Divvy training data are done; modelling comes next.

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

## Training data (Divvy, 2023-01 to 2026-11)

`python -m bikecast.build divvy` turns 23.4M trips into a model-ready table: one row per
station per 15-minute forecast time, targets = departures and arrivals in the next 15, 30
and 60 minutes. It takes about 3 minutes and 4 GB of RAM.

**Station matching.** Divvy switched station-ID schemes on 1 June 2025 (`13137`,
`TA1308000006` → `CHI00959`). Each raw trip station is mapped onto today's GBFS stations by
ID, then exact name, then nearest dock within 75 m. Locations use medians, because some
months carry trips with coordinates kilometres off. A match more than 300 m from its dock
means the ID was reused for a dock that moved, so it is kept separate.

| Match method | Share of trip endpoints |
|---|---|
| exact name (bridges the ID switch) | 53.6% |
| GBFS `short_name` | 41.1% |
| nearest dock | 3.6% |
| retired station | 1.6% |
| moved dock | 0.1% |

The model covers the 796 live docks averaging at least one trip a day: 96.3% of all trip endpoints.

**Splits** are chronological. Test is the latest full riding season.

| Split | Dates | Rows |
|---|---|---|
| train | 2023-01-01 to 2025-10-31 | 62.1M |
| val | 2025-11-01 to 2026-04-30 | 12.5M |
| test | 2026-05-01 to 2026-11-30 | 15.9M |

**Features.** The live system only sees bike counts from GBFS, never individual trips, so
features are split by what production can compute (`bikecast.features`):

- *Live:* calendar and US holidays; hourly weather (Open-Meteo); station location and
  capacity; the station's usual flow for that day type and time of day (`profile_*`, from
  train only, leave-one-out on train rows); recent net flow (arrivals − departures), which a
  live system reads off changes in the bike count.
- *Trip-only, for analysis:* recent gross departures and arrivals.

**Baselines to beat** (test, departures in the next 60 min, MAE):

| Baseline | MAE |
|---|---|
| always 0 | 0.978 |
| last hour's departures (trip-only) | 0.892 |
| station profile (live) | 0.757 |

Known simplification: weather is observed, not forecast, which slightly flatters the model.

## Usage

```sh
uv sync

# one snapshot of every system's live feed into ./data
uv run python -m bikecast.collect

# download trip history and convert it to Parquet
uv run python -m bikecast.trips divvy 2023-01 2026-11

# build the training data (stations, flows, weather, features)
uv run python -m bikecast.build divvy

uv run pytest
```

## Layout

```
data/snapshots/<system>/<YYYY>/<MM>/<DD>/<HHMMSS>Z.csv.gz   one file per snapshot
data/stations/<system>/<YYYY-MM-DD>.csv.gz                  station info, once a day
data/trips/<system>/<YYYYMM>.parquet                        trip history
data/prep/<system>/                                         stations, 15-min flows, weather
data/features/<system>/{train,val,test}.parquet             model-ready tables + report.json
```

Live Mobi snapshots are committed to the `data` branch by
[`.github/workflows/collect.yml`](.github/workflows/collect.yml). Everything under `data/`
on your machine is git-ignored.

## Data sources

- Mobi, Divvy and Citi Bike GBFS feeds, found through the
  [MobilityData systems catalog](https://github.com/MobilityData/gbfs/blob/master/systems.csv)
- [Divvy trip data](https://divvybikes.com/system-data) and
  [Citi Bike trip data](https://citibikenyc.com/system-data), each under its operator's data license
- Weather: [Open-Meteo historical weather API](https://open-meteo.com/en/docs/historical-weather-api) (CC BY 4.0)

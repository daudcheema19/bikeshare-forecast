# bikecast

Forecast how many bikes and free docks a bike-share station will have 15–60 minutes from now,
with uncertainty, for any city that publishes a [GBFS](https://github.com/MobilityData/gbfs) feed.

The model is developed on years of public trip history from Chicago (Divvy) and New York
(Citi Bike), and runs live on Vancouver's Mobi.

> Work in progress. Data collection, the Divvy training data and the first models are done.
> Next: a prior for stations without history, then live availability forecasts for Mobi.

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

## Results (Divvy test set, May–Nov 2026)

`python -m bikecast.model divvy` trains one LightGBM model (Poisson objective) per target on
a 4M-row sample of train, early-stopped on val, and scores all 15.9M test rows. Full numbers:
[`reports/divvy/metrics.json`](reports/divvy/metrics.json).

**Metric.** Mean Poisson deviance (lower is better). MAE is misleading for sparse counts:
"always 0" has the best 15-minute MAE (0.244) because the median outcome is 0, but it is a
useless forecast. Rows below are the 93.5% of test rows whose station has a training-period
profile, so the profile baseline is defined.

| Target | Station profile | Model (live features) | Improvement |
|---|---|---|---|
| departures, next 15 min | 0.635 | 0.576 | −9% |
| departures, next 30 min | 0.885 | 0.775 | −12% |
| departures, next 60 min | 1.202 | 1.001 | −17% |
| arrivals, next 15 min | 0.616 | 0.573 | −7% |
| arrivals, next 30 min | 0.857 | 0.764 | −11% |
| arrivals, next 60 min | 1.168 | 0.991 | −15% |

Where the model gains most over the profile (departures, 60 min): rain over 1 mm/h (−26%),
the evening peak 16:00–19:00 (−22%), busy stations (−23%) and weekends/holidays (−21%).
Those are the moments the average day doesn't describe. Top features by gain: the station
profile (~80% combined), then apparent temperature and temperature.

**What production loses.** Adding the trip-only features (recent gross departures and
arrivals) improves 60-minute deviance on all test rows from 1.234 to 1.147 for departures
(−7%) and 1.208 to 1.148 for arrivals (−5%). That is the price of only seeing GBFS counts.

**Cold start is the biggest error.** The 6.5% of test rows at stations that opened after
the training period (no profile) have a 60-minute deviance of about 4.5, roughly 4.5× the
rest, and they account for about a quarter of all test deviance. A new station needs a
prior from somewhere else (nearby stations, location features). Mobi has no trip history
at all, so this is also the problem to solve for the live Vancouver demo.

**Uncertainty on net flow** (arrivals − departures, which is what gets added to the live bike
count). Coverage of integer bands on test; "busiest 10%" is the tenth of forecasts with the
highest predicted variance.

| Horizon | Target | Poisson band | Conformal, one scale | Conformal by volume |
|---|---|---|---|---|
| 60 min | 80% | 83.1% (busiest 81.8%), 2.72 values | 71.0% (57.0%), 1.71 | **80.8% (80.2%), 2.51** |
| 60 min | 90% | 88.1% (90.1%), 3.43 | 85.1% (85.3%), 2.97 | 87.3% (89.8%), 3.31 |
| 15 min | 90% | 91.0% (89.3%), 1.86 | 83.2% (66.6%), 1.23 | 91.0% (89.2%), 1.87 |

- A single conformal scale calibrated on val (winter) under-covers in summer: the quiet season
  teaches it that narrow bands are enough. Calibrating separately by predicted variance
  ("Mondrian" conformal) fixes that and gives the tightest band that hits 80%.
- At 90% and 60 minutes every method is 1–3 points short: calibrating on the same season
  (rolling recalibration) is the next fix.

**Tuning note.** Early stopping with 50 rounds of patience stopped the arrival models at
~100 rounds on a long, slow plateau. A diagnostic run showed val and test both still
improving at 900 rounds; with patience 200 the 60-minute arrival model ran 1,951 rounds and
its test deviance fell from 1.395 to 1.208 (−13%).

## Usage

```sh
uv sync

# one snapshot of every system's live feed into ./data
uv run python -m bikecast.collect

# download trip history and convert it to Parquet
uv run python -m bikecast.trips divvy 2023-01 2026-11

# build the training data (stations, flows, weather, features)
uv run python -m bikecast.build divvy

# train and evaluate (about an hour on a 10-core laptop; --reuse-models rescores saved models)
uv run python -m bikecast.model divvy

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

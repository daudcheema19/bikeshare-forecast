# bikecast

Forecast how many bikes and free docks a bike-share station will have 15–60 minutes from now,
with uncertainty, for any city that publishes a [GBFS](https://github.com/MobilityData/gbfs) feed.

The model is developed on years of public trip history from Chicago (Divvy) and runs live on
Vancouver's bike share: **[live map](https://daudcheema.com/demos/bikecast/)**,
updated every 5 minutes.

Independent project: not affiliated with or endorsed by any bike-share operator or city.

## Data

| System | City | Live feed | Trip history |
|---|---|---|---|
| `mobi` | Vancouver | GBFS 3.0, polled every 5 min into the `data` branch | monthly, times rounded to the hour; used locally, not redistributed |
| `divvy` | Chicago | GBFS 2.3 | monthly since 2020-04 |
| `citibike` | New York | GBFS 2.3 | monthly since 2024-01 (yearly before that) |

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
| departures, next 15 min | 0.635 | 0.575 | −9% |
| departures, next 30 min | 0.885 | 0.774 | −12% |
| departures, next 60 min | 1.202 | 1.000 | −17% |
| arrivals, next 15 min | 0.616 | 0.567 | −8% |
| arrivals, next 30 min | 0.857 | 0.763 | −11% |
| arrivals, next 60 min | 1.168 | 0.991 | −15% |

Where the model gains most over the profile (departures, 60 min): rain over 1 mm/h (−26%),
the evening peak 16:00–19:00 (−22%), busy stations (−23%) and weekends/holidays (−21%).
Those are the moments the average day doesn't describe. Top features by gain: the station's
own and neighbours' profiles (~75% combined), then temperature and apparent temperature.

**What production loses.** Adding the trip-only features (recent gross departures and
arrivals) improves 60-minute deviance on all test rows from 1.021 to 0.981 for departures
(−4%) and 1.013 to 0.982 for arrivals (−3%). That is the price of only seeing GBFS counts.

**Cold start: stations with no history.** In the first version, the 6.5% of test rows at
stations that opened after the training period had a 60-minute deviance of about 4.5, ~4.5×
the rest, and made up a quarter of all test error. Two changes fix most of it
(`bikecast.coldstart`):

- *Features any new station has:* the inverse-distance-weighted profile of its 5 nearest
  docks with history, the number of docks within 500 m and 1 km, distance to the network's
  capacity-weighted centre, and distance to those neighbours. All of it comes from the GBFS
  station list plus neighbours' history.
- *Profile dropout:* during training, a random 15% of stations have their own profile hidden
  on every row, so the model learns to fall back on neighbours. Without it, almost no
  training row lacks a profile and the model never learns the fallback.

| 60-min deviance | Departures | Arrivals |
|---|---|---|
| new stations, first version | ~4.6 | ~4.3 |
| new stations, neighbour profile alone | 1.511 | 1.483 |
| new stations, model now | **1.322** | **1.336** |
| simulated: established stations with own profile hidden | 1.076 | 1.074 |
| the same stations with their profile | 0.952 | 0.939 |
| all test rows, first version → now | 1.234 → **1.021** | 1.208 → **1.013** |

New-station error falls ~70%, and the model beats simply copying the neighbours by 10–13%.
Hiding an established station's own history costs 13–14% at 60 minutes: that's what a
station's own past is worth beyond its neighbours. Established stations lose nothing from
the change (60-minute deviance 1.001 → 1.000).

Real new stations stay harder than simulated ones (1.32 vs 1.08), and not because they are
isolated: their neighbours are closer (median 497 m vs 544 m) and they have more docks
within 1 km (14 vs 11). A likely explanation, not yet tested, is that new stations behave
differently from the neighbourhood average for a while: demand still ramping up, or infill
docks taking riders from the docks around them.

**Uncertainty on net flow** (arrivals − departures, which is what gets added to the live bike
count). Coverage of integer bands on test; "busiest 10%" is the tenth of forecasts with the
highest predicted variance.

| Horizon | Target | Poisson band | Conformal, one scale | Conformal by volume |
|---|---|---|---|---|
| 60 min | 80% | 84.7% (busiest 81.7%), 2.85 values | 71.5% (56.3%), 1.74 | **82.2% (80.2%), 2.62** |
| 60 min | 90% | 90.0% (90.0%), 3.61 | 86.2% (84.1%), 3.03 | 89.0% (89.8%), 3.46 |
| 15 min | 90% | 91.8% (89.6%), 1.93 | 83.3% (66.4%), 1.24 | 91.8% (89.1%), 1.93 |

- A single conformal scale calibrated on val (winter) under-covers in summer: the quiet season
  teaches it that narrow bands are enough. Calibrating separately by predicted variance
  ("Mondrian" conformal) fixes that and gives the tightest band that hits 80%.
- At 90% and 60 minutes the Poisson and by-volume bands are now within a point of target;
  calibrating on the same season (rolling recalibration) would close the rest.

**Tuning note.** Early stopping with 50 rounds of patience stopped the arrival models at
~100 rounds on a long, slow plateau. A diagnostic run showed val and test both still
improving at 900 rounds; with patience 200 the 60-minute arrival model ran 1,951 rounds and
its test deviance fell from 1.395 to 1.208 (−13%).

## Vancouver: a Chicago model, live

Vancouver publishes far less history than Chicago, and its trip files round every time to the
nearest hour, so they can't supply 15-minute targets. Instead, the Chicago model is retrained
to transfer (`bikecast.transfer`), and Vancouver's history only provides each station's usual
flow by day type and hour.

- *No coordinates.* Latitude and longitude mean nothing outside Chicago, so they are dropped.
  Everything else (calendar, weather, capacity, profiles, neighbours, network density, recent
  net flow) means the same in any city.
- *Profiles built the way Vancouver's must be.* In Chicago too, profiles come from flows
  rounded to the nearest hour and spread evenly over that hour (`--profile-hourly`), so the
  model learns from inputs that look like Vancouver's.

Both changes cost Chicago almost nothing: 60-minute deviance on the Divvy test set goes from
1.021 to 1.024 for departures and 1.013 to 1.018 for arrivals.

**Test.** One Vancouver month, May 2025, was published with exact times. It is the test set
(254 stations, 749k forecasts); the other 22 months (Jan 2025 – Nov 2026) feed the profiles.

| Target | Station profile | Chicago model | Improvement |
|---|---|---|---|
| departures, next 15 min | 0.478 | 0.462 | −3% |
| departures, next 60 min | 0.912 | 0.853 | −6% |
| arrivals, next 15 min | 0.468 | 0.453 | −3% |
| arrivals, next 60 min | 0.887 | 0.835 | −6% |

The gain is smaller than in Chicago (−17% at 60 minutes), as expected: the model has never
seen this city, and Vancouver's profile is all it knows of it. Full numbers:
[`reports/mobi/transfer.json`](reports/mobi/transfer.json).

**Two things the data got wrong, and what fixed them.**

- *Time zones.* The May and June 2025 files are in UTC; every other month is local time. It
  showed up as a test deviance twice the training months', and the station profiles scoring
  worse than a flat per-station average. Each month's time-of-day curve, compared with
  summer 2026's, lines up only after shifting those two files by 7 hours (PDT). Fixed, the
  60-minute deviance fell from 1.84 to 0.86.
- *Level.* The model under-forecasts Vancouver in winter and spring (by up to 30%) and
  over-forecasts in autumn (~10%): Chicago's seasons are not Vancouver's. Because times are
  rounded to the nearest hour, the trips labelled 11:00 are exactly those from 10:30 to 11:30,
  which is the 60-minute target of a forecast issued at 10:30. So every month gives exact
  60-minute targets, and the bias can be measured. Live forecasts are scaled by half the
  latest published month's actual/forecast ratio (`reports/mobi/scale.json`). Tested on 2026
  with each month corrected by an earlier month's ratio, half strength beat both no correction
  and full strength, at one- and two-month publication lags.

**Uncertainty.** The live map shows an 80% range for the bike count. On the May 2025 test,
the Poisson band for net flow covers 89% at 15 minutes and 86% at 60 (90% bands: 92% and
91%): a little wide, so the ranges err on the cautious side.

**Live.** `bikecast.forecast` runs after each 5-minute snapshot in the collector
(`scripts/collect_loop.sh`). It reads recent net flow off the last three hours of bike counts,
takes the current hour's weather from Open-Meteo's forecast API, and predicts arrivals and
departures for each station. The bike count h minutes ahead is bikes + A − D with A and D
independent Poisson counts, held between 0 and the station's docks. That gives a likely
range and the chance the station is empty or full. Those two chances also get a correction
fitted to the live feed (see [the first week live](#the-first-week-live)).

- The map ([`demo/index.html`](demo/index.html)) reads `mobi/latest.json` from the `live`
  branch, which is force-pushed as a single commit each time, so it adds no history.
  It shows the chance that a station's count changes, not the expected count: over an hour most stations gain or lose less
  than half a bike on average, so the rounded expectation nearly always equals the current count. Dot colour is the
  chance of finding no bike or no dock, dot size the expected trips compared with the other stations.
  The range on the page is the 10th to 90th percentile of the same distribution, worked out in the browser.
- Every 15 minutes the expected flows are also archived to `forecasts/` on the `data` branch,
  to score the live forecasts against what the feed showed.
- Live recent net flow includes the operator's rebalancing trucks; the training data's
  doesn't.
- Models are attached to the `models-divvy-hourly-v1` release. Vancouver's trip files are
  downloaded into the CI cache and never committed.

### The first week live

`scripts/score_live.py` scores the archived forecasts against the bike counts the feed showed
afterwards: 673 forecasts for 260 stations, 25 December 2026 to 1 January 2027.

| Horizon | Count changed | Squared error vs assuming no change (95% range) | 80% range held |
|---|---|---|---|
| 15 min | 5% | 0.0% lower (−0.2 to 0.2%) | 95% |
| 30 min | 10% | 0.0% lower (−0.5 to 0.4%) | 92% |
| 60 min | 16% | 0.5% lower (−0.4 to 1.3%) | 89% |

**Bike counts: no clear gain over assuming nothing changes.** It was a quiet holiday week, so this
says little about spring or summer; on the trip data for May to November 2026 the 60-minute
forecast was 10% better than no change. Jumps of five or more bikes, probably
mostly rebalancing trucks (the feed doesn't say), were 0.4% of the 60-minute rows but 47% of the
squared change. Without them the forecast is 0.8% better (0.1 to 1.3%).

**Empty and full: the chances were nearly twice too high, now corrected.** Stations with one bike
left lost it less often than the forecast departures imply, and the same goes for the last free
dock. The feed doesn't say why; a last bike that nobody wants or can use would look like this. So
for these two chances only, departures are multiplied by 0.55 (empty) and arrivals by 0.65 (full).
Each day below was scored with factors fitted on the other days:

| Within 60 min | Happened | Before | Corrected |
|---|---|---|---|
| Station with bikes runs empty | 0.20% | 0.39% | 0.20% |
| Station with free docks fills up | 0.16% | 0.28% | 0.17% |

The log loss of the two chances fell 3.4% and 2.2%, on 6 and 7 of the 8 days. The factors come
from one winter week and should be refitted on busier months. The expected trips, the range and the chance
of a change on the map are not corrected. Full numbers:
[`reports/mobi/live.json`](reports/mobi/live.json).

## Experiment: 3 and 6 hours ahead (not on the map)

Can the forecast reach further, and does predicting trips well mean predicting bikes well? The
bike count ahead is today's count plus arrivals minus departures, so an error in that net change
is an error in bikes. Tests are on Vancouver, May to November 2026 (1.33M forecasts), using
weather forecasts issued a day earlier for the 3- and 6-hour models.

**Trips: yes.** Models trained on Chicago as before, with 3- and 6-hour targets and the weather
ahead, have 17–19% lower deviance than the station's usual pattern at 3 hours and 22–24% at 6.

**Bikes: barely.** Typical miss (RMSE) in bikes per station:

| Horizon | Model | Usual pattern | No change |
|---|---|---|---|
| 60 min (live) | 1.172 | 1.172 | 1.238 |
| 3 hours, arrivals − departures | 1.941 | 1.928 | 2.219 |
| 3 hours, trained on net change | **1.909** | 1.928 | 2.219 |
| 6 hours, arrivals − departures | 2.696 | 2.621 | 3.242 |

- Being right about how busy a station is doesn't say which way its count will move: arrivals
  and departures largely cancel, and what is left is mostly the usual pattern plus chance.
- Training directly on the net change fixes the 3-hour model. It beats the usual pattern in all
  seven months, with 2.0% lower squared error (95% range 1.6 to 2.5%), but that is only about 1%
  off the typical miss. Its 80% range held 74% of the time. This was not tried at 6 hours.
- The live forecasts have the same limit. At 15, 30 and 60 minutes their bike-count error is
  level with the usual pattern's (the 95% ranges include zero), though better than assuming no
  change. The 15- and 30-minute tests use May 2025, the only month with exact times.

**Decision.** The map stays at 60 minutes. What the model adds is how busy a station will be, not a
better bike count than the station's own routine. These tests count trips only, not bikes
moved by truck. Full numbers: [`reports/mobi/longer.json`](reports/mobi/longer.json) and
[`reports/mobi/net_change.json`](reports/mobi/net_change.json).

## Usage

```sh
uv sync

# one snapshot of every system's live feed into ./data
uv run python -m bikecast.collect

# download trip history and convert it to Parquet
uv run python -m bikecast.trips divvy 2023-01 2026-11

# build the training data (stations, flows, weather, features)
uv run python -m bikecast.build divvy

# train and evaluate (about an hour on a 10-core laptop; --reuse-models rescores saved
# models and trains only missing ones)
uv run python -m bikecast.model divvy

# or all of it: rebuild features, smoke test, train (keeps the Mac awake, logs to data/logs/)
scripts/train_all.sh divvy

# Vancouver: the transfer models, the test, the level correction, a live forecast
uv run python -m bikecast.build divvy --profile-hourly --name divvy-hourly
uv run python -m bikecast.model divvy-hourly --exclude lat,lon --live-only
uv run python -m bikecast.mobi_trips            # trip files (add new months' ids first)
uv run python -m bikecast.transfer build
uv run python -m bikecast.transfer evaluate
uv run python -m bikecast.transfer scale        # rerun when a new month is published
uv run python -m bikecast.forecast priors
uv run python -m bikecast.forecast run

# score the live forecasts; --fit also refits the empty/full correction
git fetch origin data && mkdir -p /tmp/store && git archive origin/data snapshots forecasts | tar -x -C /tmp/store
uv run python scripts/score_live.py /tmp/store --fit

# the 3- and 6-hour experiment
uv run python scripts/longer_horizons.py build-chicago
uv run python scripts/longer_horizons.py build-vancouver
for t in dep_h12 arr_h12 dep_h24 arr_h24; do uv run python scripts/longer_horizons.py train $t; done
uv run python scripts/longer_horizons.py evaluate
uv run python scripts/net_change.py live
uv run python scripts/net_change.py train direct
uv run python scripts/net_change.py train adjust
uv run python scripts/net_change.py test

uv run pytest
```

## Layout

```
data/snapshots/<system>/<YYYY>/<MM>/<DD>/<HHMMSS>Z.csv.gz   one file per snapshot
data/stations/<system>/<YYYY-MM-DD>.csv.gz                  station info, once a day
data/trips/<system>/<YYYYMM>.parquet                        trip history
data/prep/<system>/                                         stations, 15-min flows, weather
data/features/<system>/{train,val,test}.parquet             model-ready tables + report.json
data/models/<name>/                                         one LightGBM model per target
```

Live Vancouver snapshots and the forecast archive are committed to the `data` branch by
[`.github/workflows/collect.yml`](.github/workflows/collect.yml), and the latest forecast to
the `live` branch. Everything under `data/` on your machine is git-ignored.

## Data sources

- GBFS feeds, found through the
  [MobilityData systems catalog](https://github.com/MobilityData/gbfs/blob/master/systems.csv).
  Vancouver's feed is published under the
  [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/); the
  snapshot archive on the `data` branch is a derived database under the same licence.
- [Divvy trip data](https://divvybikes.com/system-data) and
  [Citi Bike trip data](https://citibikenyc.com/system-data), each under its operator's data license
- Vancouver trip data from the operator's public system-data page, under its data licence,
  which allows use in non-commercial analyses but not redistribution. This repository holds
  no copy of it and nothing derived per station; only aggregate scores and the level
  correction.
- Weather: [Open-Meteo](https://open-meteo.com/) historical and forecast APIs (CC BY 4.0)
- Map tiles: © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors

# stintlab

[![CI](https://github.com/BetoBraga/f1-stint-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/BetoBraga/f1-stint-lab/actions/workflows/ci.yml)

**Tyre degradation and lap comparison analytics for Formula 1, built on public timing data.**

`stintlab` turns raw lap timing and car telemetry into the numbers a race strategist looks at
on Sunday: how many tenths each compound loses per lap, whether a tyre has hit the "cliff",
and where on track one driver gains time over another. It is a small but complete data
product: ingestion with caching, auditable cleaning, statistical models with honest
uncertainty, out-of-sample validation, a DuckDB store, a CLI, a FastAPI service and CI.

![Degradation by stint for the 2024 Bahrain GP podium](docs/figures/degradation.png)

## What it answers

| Question | How | Output |
|---|---|---|
| How fast does each compound degrade at this track? | Pooled regression with per-stint fixed effects, cluster-robust 95% CIs | `compound_degradation.csv`, chart |
| How did each driver manage each stint? | Robust Theil-Sen fit per stint on fuel-corrected lap time | `stint_fits.csv` |
| Did a tyre fall off a cliff, or was it just warming up? | Hinge (piecewise-linear) model vs linear, BIC test | `cliffs.csv` |
| Is the model useful for forecasting, or only for describing? | Hold-out test on the last 40% of every stint vs naive baselines | `holdout_eval.csv`, chart |
| Where does driver A gain on driver B? | Telemetry resampled onto a shared distance grid, cumulative delta, 25 minisectors | chart + minisector CSV |
| How does degradation compare across a season? | Every race stored in DuckDB, queried with SQL | season chart |

## Results on real races

### 2024 Bahrain Grand Prix

```
$ stintlab analyze 2024 "Bahrain Grand Prix"
{
  "laps_total": 1129,
  "laps_clean": 931,
  "stints_modelled": 62,
  "deg_s_per_lap_by_compound": {"HARD": 0.089, "SOFT": 0.113},
  "fuel_effect_s_per_lap": 0.0526,
  ...
}
```

<img src="docs/figures/compound_degradation.png" width="560" alt="Pooled degradation per compound">

The soft loses about **0.11 s per lap of age** and the hard about **0.09 s**. Sakhir's
abrasive surface makes even the hard a high-degradation tyre, which is consistent with
most of the field two-stopping that day.

**Forecasting check.** For each of 41 long stints, the model was fitted on the first 60% of
laps and asked to predict the rest:

<img src="docs/figures/holdout_eval.png" width="560" alt="Hold-out error of the model vs naive baselines">

The degradation model cuts the error of the best naive baseline by about 29% and wins 30 of
41 stints. Its bias is negative (-0.22 s): late in a stint the tyre degrades *faster* than a
straight line predicts, which is the expected non-linearity and the reason the cliff detector
exists.

**Cliff vs warm-up.** Six long stints show a clear change of slope. Five of them are lap
times *improving* first and then degrading (mostly hards that needed several laps to come up
to temperature), so they are labelled `warm_up`; only Albon's final hard stint is a real
`cliff` (flat, then +0.13 s/lap after 7 laps of age). Without that distinction a naive
changepoint detector would report six cliffs.

**Lap comparison.** Verstappen's fastest race lap vs Leclerc's:

![Speed traces and time delta, VER vs LEC](docs/figures/compare_VER39_LEC36.png)

Leclerc is faster down the main straight (about 320 vs 300 km/h, most likely DRS or a tow) and gains 0.45 s by
turn 1, then loses it all and more through the medium- and high-speed corners of sector 2.
Verstappen is quicker in 17 of 25 minisectors.

### Across the 2024 season

```
$ stintlab season 2024 "Bahrain Grand Prix" "Saudi Arabian Grand Prix" "Spanish Grand Prix" \
    "British Grand Prix" "Hungarian Grand Prix" "Italian Grand Prix" "Abu Dhabi Grand Prix"
```

![Degradation per compound across seven 2024 races](docs/figures/season_2024_degradation.png)

Jeddah's smooth street surface shows almost no measurable degradation on the medium and hard,
while Bahrain and the soft at Silverstone sit at the top. Compounds run by fewer than three
stints in a race are estimated but flagged `reliable = false` and left off the chart, since a
cluster-robust interval from one or two stints is meaningless.

## Method

```
public timing mirror ──► TracingInsightsSource ──► canonical lap schema ──► clean_laps
   (or FastF1)             httpx + disk cache        (schema.py, validated)     (audit trail)
                                                                                    │
     DuckDB ◄── AnalysisStore ◄── SessionAnalysis ◄── models ◄── fuel correction ◄──┘
        │                                │            stint fits, race model,
        └── SQL / season chart           └── CLI, FastAPI, charts   cliffs, hold-out eval
```

1. **Ingestion.** A source adapter converts its own format into one canonical lap table
   (`schema.py`), which is type-cast and validated (no duplicate laps, sane lap times).
   Models never know where data came from. Two adapters ship: the TracingInsights mirror
   (default, static files) and FastF1 (`pip install stintlab[fastf1]`). Raw payloads are cached
   on disk, writes are atomic, transient HTTP errors are retried with backoff.
2. **Cleaning** (`cleaning.py`). Removes standing-start laps, in/out laps, laps under any
   non-green track status (yellow, SC, VSC, red), deleted laps, wet running, then pace
   outliers: the 107% rule per stint and a robust z-score against a Theil-Sen trend. Fitting
   the trend first matters, because on a worn tyre the last laps are *legitimately* slower and
   a plain median filter would throw away exactly the signal we want. Every excluded lap keeps
   an `exclude_reason`.
3. **Fuel correction** (`fuel.py`). A car gets about 0.03 s faster per kg of fuel burned. Within
   a stint fuel burn and tyre age move in lock-step, so the data alone cannot separate them;
   the fuel effect is an explicit parameter instead of a hidden assumption.
4. **Models** (`degradation.py`, `cliff.py`). Per-stint Theil-Sen slopes, plus a pooled model
   `t = α_stint + β_compound · age + γ · track_temp + ε`. The stint intercepts absorb car,
   driver and engine-mode differences, so compound slopes are comparable across the field;
   standard errors are clustered by stint, because laps within a stint are not independent.
5. **Validation** (`evaluate.py`). Forward-in-time hold-out per stint against two baselines a
   strategist could use without any model.

### Sensitivity to the fuel assumption

Because fuel and tyre age are confounded, the reported degradation shifts almost one-for-one
with the assumed fuel effect. 2024 Bahrain, start fuel 100 kg:

| Fuel sensitivity (s/kg) | Fuel effect (s/lap) | Hard (s/lap) | Soft (s/lap) |
|---|---|---|---|
| 0.00 (no correction) | 0.000 | 0.036 | 0.060 |
| 0.02 | 0.035 | 0.071 | 0.095 |
| **0.03 (default)** | **0.053** | **0.089** | **0.113** |
| 0.04 | 0.070 | 0.106 | 0.131 |

The *ranking* and the *gap* between compounds (about 0.024 s/lap) are stable; the absolute
level depends on the fuel model. Uncorrected analyses therefore underestimate degradation by
half or more here. Both `--start-fuel-kg` and `--fuel-sensitivity` are CLI options.

## Testing

```
$ make check     # ruff, ruff format, mypy, pytest
29 passed, coverage 92%
```

The tests do not just check that code runs:

* **Parameter recovery.** A simulator generates races with *known* degradation, fuel burn and
  noise; the models must recover the true slopes (within 0.01 s/lap).
* **Interval calibration.** Over 40 simulated races the 95% CI must contain the true value at
  least 85% of the time.
* **Physics checks.** Two laps at constant 200 and 180 km/h must produce the analytically
  expected time delta.
* **Recorded real data.** A trimmed copy of the 2024 Bahrain timing (VER, LEC) is served
  through a mocked HTTP layer (`respx`), covering parsing, caching, retries, 404 handling, the
  API and the CLI, all offline.
* A scheduled CI job runs the full pipeline against live data weekly, so an upstream format
  change is caught even without new commits.

## Usage

```bash
pip install -e ".[dev,api]"

stintlab analyze 2024 "Bahrain Grand Prix" --db reports/season.duckdb
stintlab compare 2024 "Bahrain Grand Prix" VER LEC            # fastest valid laps
stintlab compare 2024 "Bahrain Grand Prix" VER LEC --lap-a 20 --lap-b 20
stintlab season 2024 "Bahrain Grand Prix" "Spanish Grand Prix"
stintlab serve                                                 # http://127.0.0.1:8000/docs
```

API (`stintlab serve` or `docker build -t stintlab . && docker run -p 8000:8000 stintlab`):

| Endpoint | Returns |
|---|---|
| `GET /sessions/{year}/{event}/{session}/summary` | headline numbers and the pooled model |
| `GET /sessions/{year}/{event}/{session}/stints?driver=VER` | per-stint fits |
| `GET /sessions/{year}/{event}/{session}/cliffs` | cliff / warm-up classification |
| `GET /sessions/{year}/{event}/{session}/compare?a=VER&lap_a=39&b=LEC&lap_b=36` | lap delta and minisectors |

Querying the store:

```sql
SELECT event, compound, round(deg_s_per_lap, 3) AS deg, n_stints
FROM compound_deg WHERE reliable ORDER BY event, compound;
```

## Limitations and next steps

* Degradation is modelled as linear in tyre age plus an optional cliff; a Bayesian
  hierarchical model (driver within team within compound) would share strength across
  short stints.
* Traffic is handled only as an outlier; using gap-to-car-ahead from telemetry to flag
  dirty-air laps would be cleaner.
* The track-temperature coefficient is reported, but within one race temperature mostly
  falls with time of day, so it is confounded with track evolution. Pooling many races is
  the right way to estimate it.
* The telemetry lap delta is integrated from car-data timestamps and can differ from the
  official lap time gap by a few tenths (1.31 s vs 1.48 s for the example above).
* Next: a Monte Carlo race strategy simulator that uses these degradation estimates as input.

## Data and credits

Timing data comes from the official Formula 1 live timing feed, accessed through the public
[TracingInsights](https://github.com/TracingInsights) mirror (produced with
[FastF1](https://github.com/theOehrly/Fast-F1)) or directly through FastF1. This project is
unofficial and not associated with Formula 1 companies. F1, FORMULA ONE and related marks are
trademarks of Formula One Licensing B.V.

MIT licensed.

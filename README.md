# AirWatch — AI-Based Pollution Pattern Analysis System

AirWatch analyses hourly air-quality observations for statistically unusual
pollutant patterns, groups consecutive anomalies into candidate episodes,
and generates investigation alerts.

> **Important:** An anomaly is not proof of a pollution incident, a sensor
> failure, or a public-health emergency. Alerts are candidates for human
> investigation. The PM thresholds in the alert module are provisional
> project rules, not official health-warning thresholds.

## Current capabilities

- Data-quality screening for repeated pollutant profiles and unchanged readings.
- IQR-based statistical extreme-value flags.
- Isolation Forest anomaly detection across eight pollutant features.
- Grouping of consecutive hourly anomalies into episodes.
- Rule-based alert categories and investigation priorities.
- Streamlit dashboard with filters, charts, episode details, and CSV export.

## Repository structure

```text
.
├── app.py
├── detect.py
├── alerts.csv
├── requirements.txt
├── data/
│   ├── coimbatore_2025.csv
│   └── processed/                 # generated pipeline outputs
├── models/                        # generated trained model
├── reports/                       # generated text summaries
└── src/
    ├── quality_checks.py
    ├── extreme_value_analysis.py
    ├── anomaly_detection.py
    ├── event_grouping.py
    └── alert_generation.py
```

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the full pipeline

Run from the repository root:

```powershell
python detect.py
```

The runner executes these stages in order:

1. `src/quality_checks.py`
2. `src/anomaly_detection.py`
3. `src/event_grouping.py`
4. `src/alert_generation.py`

It stops if a stage fails. `src/extreme_value_analysis.py` currently
overlaps with the quality-check stage and is not run by the pipeline.

## Launch the dashboard

```powershell
streamlit run app.py
```

## Data expectations

The source CSV is expected at `data/coimbatore_2025.csv`. It must contain
a `Timestamp` column and the pollutant columns referenced by the processing
scripts, including PM2.5, PM10, NO, NO2, NOx, NH3, SO2 and Ozone.

The current analysis assumes hourly observations when grouping consecutive
anomalies. Missing timestamps can split an episode. Check timestamp
regularity and sensor coverage before interpreting episode durations.

## Interpretation and limitations

- Isolation Forest is unsupervised; there are no labelled ground-truth
  incidents in the current workflow to establish classification accuracy.
- The contamination parameter controls the expected outlier fraction used
  by the model; it is not a measured pollution rate.
- IQR flags are statistical screening signals, not causal explanations.
- Fixed PM thresholds are project-specific rules and must not be presented
  as official regulatory or medical thresholds.
- The current dataset is historical Coimbatore data, not a verified
  real-time sensor feed.

## Recommended next development steps

1. Add automated tests and schema validation for source data.
2. Add time-aware validation and compare anomaly models.
3. Add explainable alerts with pollutant contributions and baseline context.
4. Add geospatial hotspot analysis only after reliable station coordinates
   and station identifiers are available.
5. Add forecasting only after evaluating time-series baselines on a
   chronological holdout set.

## Disclaimer

AirWatch is an educational analysis and decision-support prototype. It does
not provide medical advice, official AQI reporting, or emergency warnings.

# AirWatch: AI-Based Pollution Pattern Analysis System

AirWatch is a local Streamlit application for exploring hourly air-quality measurements, screening unusual observations, reviewing potential sensor issues, and evaluating short-term forecasts. It is designed for investigation and learning. It does not issue official health warnings or confirm pollution incidents or sensor failures.

## Start here

Python 3.12 is supported. Create an environment and install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the end-to-end batch pipeline:

```powershell
python detect.py
```

The runner validates source files and stage outputs, then executes quality checks, anomaly detection, episode grouping, alert generation, and chronological forecast evaluation. It stops at the first failed stage and uses the active Python interpreter.

Launch the interactive dashboard:

```powershell
streamlit run app.py
```

The dashboard opens with `data/coimbatore_2025.csv`. Use **Analyze a CSV dataset** in the sidebar to analyze another CSV with a `Timestamp` column and supported pollutant measurements. Uploads are processed in memory and are not written over the source dataset.

Run the automated checks:

```powershell
python -m pytest
```

## Dashboard pages

| Page | What it contains |
|---|---|
| Overview | Supplied AQI, CPCB AQI category bands, recent readings, time coverage, and data-quality counts |
| Pollution analytics | Daily, weekly, and monthly pollutant averages and AQI category distribution |
| AI anomaly detection | Isolation Forest results, IQR screens, past-only rolling spike screens, timestamps, parameters, and explanations |
| Sensor validation | Missing values, duplicate timestamps, continuous flatlines, repeated profiles, abrupt changes, and PM2.5/PM10 consistency candidates |
| Pollution forecasting | Random Forest short-term forecast, chronological holdout metrics, persistence baseline, empirical interval, and feature importances |
| Alerts | Filterable AQI threshold periods, pollutant-pattern episodes, and suspected sensor-fault episodes |
| Reports | Dataset summary and downloads for processed readings, anomalies, alert history, and a text summary |

The app does not display a map because the supplied dataset has no coordinates or station identifier.

## Analysis methods

### AQI

The app categorizes the CSV's supplied `AQI` values using the Central Pollution Control Board's six India AQI bands: Good (0–50), Satisfactory (51–100), Moderate (101–200), Poor (201–300), Very Poor (301–400), and Severe (401–500). It does **not** recalculate AQI. CPCB's method uses pollutant-specific sub-indices and averaging periods; this repository has no source methodology or averaging provenance to verify that its supplied AQI was produced that way. See the [CPCB National AQI description](https://cpcb.nic.in/displaypdf.php?id=bmF0aW9uYWwtYWlyLXF1YWxpdHktaW5kZXgvQWJvdXRfQVFJLnBkZg%3D%3D#page=1) and [CPCB National AQI final report](https://airquality.cpcb.gov.in/ccr_docs/FINAL-REPORT_AQI_.pdf).

### Anomaly and sensor screening

- Isolation Forest uses the available non-constant pollutant features, median imputation, 200 trees, and a fixed random seed. Its 5% contamination setting controls the approximate anomaly share; it is not a measured real-world incidence rate.
- The per-pollutant statistical screen uses 1.5× IQR bounds.
- The rolling screen compares each reading with a 24-hour history that ends before that reading. Its threshold combines a robust rolling deviation and a high quantile of historical absolute changes. This is a screening rule, not a regulatory threshold.
- Sensor checks flag missing values, duplicate timestamps, pollutant flatlines lasting at least six consecutive hourly records, repeated full profiles, and readings where PM2.5 exceeds PM10. Each flag is a review candidate; independent evidence is needed to confirm a sensor fault.
- Row statuses are **Normal**, **Potential pollution event**, **Suspected sensor fault**, and **Requires verification**. The status and severity are internal triage labels.

### Forecasting and evaluation

The dashboard offers a 24-hour, 48-hour, or 7-day recursive forecast for available pollutant columns and the provided AQI. It requires a continuous hourly series and at least 500 usable examples after lag construction. It does not fill missing target readings or silently bridge timestamp gaps.

For evaluation, the final 20% of observations are held out chronologically. Reported predictions are one-step-ahead rolling predictions: each test hour can use the previously observed hour, matching an hourly monitoring workflow. The model is compared against a persistence baseline (last observed value) with MAE, RMSE, and R². The displayed future band is an empirical 90th-percentile absolute residual interval estimated from an earlier chronological calibration slice; it is not a guaranteed prediction interval. Random Forest feature importance describes model reliance, not causal explanation.

The checked-in evaluation report (`reports/model_evaluation_summary.txt`) currently shows:

| Target | Random Forest RMSE | Persistence RMSE | Random Forest R² | Persistence R² |
|---|---:|---:|---:|---:|
| PM2.5 | 123.4005 | 37.8685 | 0.1118 | 0.9164 |
| PM10 | 56.3587 | 34.5824 | 0.3563 | 0.7576 |
| Supplied AQI | 41.6930 | 5.7128 | 0.7453 | 0.9952 |

Persistence outperformed Random Forest on the final holdout for all three targets. The future model is selected from an earlier training calibration slice, so the PM2.5 Random Forest selection did not carry over to the final holdout; the dashboard calls out this mismatch.

## Project layout

```text
app.py                         Streamlit navigation and dataset selection
app_pages/                     Seven dashboard pages and shared display helpers
src/analytics.py               Reusable quality, anomaly, alert, and forecast logic
src/dashboard_data.py          Cached analysis and forecast calls
src/quality_checks.py          Existing batch quality-check stage
src/anomaly_detection.py       Existing batch Isolation Forest stage
src/event_grouping.py          Existing batch episode grouping stage
src/alert_generation.py        Existing batch alert generation stage
detect.py                      Validating pipeline runner, including forecast evaluation
data/coimbatore_2025.csv       Source dataset
data/processed/                Batch pipeline outputs
models/                        Saved Isolation Forest pipeline
reports/                       Batch summaries and forecast evaluation report
tests/                         Analysis and Streamlit behavior checks
```

## Current dataset snapshot

The checked-in CSV contains 8,745 timestamped hourly records from 1 January 2025 at 15:00 through 31 December 2025 at 23:00, 18 source columns, no missing cells, and no duplicate timestamps. Measurements include particulate matter, gases, meteorology, and a supplied AQI value. The existing batch pipeline has reported 438 Isolation Forest anomalies grouped into 150 episodes. Those counts depend on the model settings and the older batch rules; the dashboard combines additional screens and may produce different candidate counts.

## Limitations

- No labeled incidents or verified sensor-fault outcomes are provided. Precision, recall, F1, false-positive rates, and validated detection accuracy cannot be reported.
- The supplied AQI's calculation method and averaging periods are unknown. AQI category labels are informative only if the source AQI follows the intended India scale.
- No station identifier or coordinates exist, so geographic comparison is unsupported.
- The current source is one year's hourly series from one stated city dataset. It cannot establish generalization to other stations, regions, instruments, or future periods.
- Isolation Forest and full-dataset IQR screens are retrospective analyses of the uploaded file, not a causal online detector evaluated on unseen future observations.
- The 7-day forecast is recursively generated and can accumulate error. Forecast performance must be judged from the chronological holdout results for each target; no target is guaranteed to beat persistence.
- Statistical, rolling, and relationship checks can flag legitimate changes. Human review is required before action.
- The legacy `src/extreme_value_analysis.py` overlaps with the quality-check stage and is retained for compatibility; `detect.py` runs `src/quality_checks.py` as the canonical stage.

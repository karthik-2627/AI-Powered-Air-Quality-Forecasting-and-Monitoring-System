# Air quality forecast lab

An end-to-end educational project that explores hourly air-quality readings, compares forecasting models, and turns the selected forecast into a clear monitoring summary.

## Problem statement

Air pollution changes over time and can vary with traffic, weather, and seasonal patterns. People who monitor local air quality need a simple way to understand recent trends and anticipate what readings might look like over the next few hours. Raw sensor data alone can be difficult to interpret, and a forecast is only useful when users can compare its quality and understand its limitations.

## Solution

Build an interactive dashboard that cleans hourly readings, explores available pollutant and weather relationships, forecasts future AQI values with two models, compares them on a chronological holdout set, and presents an explainable AI monitoring prompt. The project ships with synthetic demo data and accepts a CSV containing real observations.

## Objective

Create a reproducible prototype that:

1. Turns timestamped readings into a regular hourly time series.
2. Shows recent measurements and correlations for exploratory data analysis.
3. Trains and compares a random-forest regressor and a deep neural network against a persistence baseline.
4. Forecasts 6–72 hours ahead and makes the selected prediction downloadable.
5. Summarizes the forecast direction with a transparent, rule-based AI layer.

## How the project includes each area

- **Data science:** data validation, hourly aggregation, exploratory time-series charts, and correlation analysis.
- **Machine learning:** a random-forest regression model trained from lagged AQI and calendar features.
- **Deep learning:** a multilayer perceptron with three hidden layers trained on the same forecasting task.
- **AI:** an integrated decision-support layer combines the chosen forecast and recent readings into a trend summary and monitoring prompt. Its rules are visible and do not require a paid API or internet connection.

## Requirements

### Functional requirements

- Load the bundled sample dataset or upload a CSV.
- Accept `timestamp` (or `date`/`datetime`) and `aqi` or `aqi_proxy` columns.
- Optionally use numeric pollutant and weather columns for correlation analysis.
- Compare persistence, random-forest, and neural-network error on a time-ordered holdout set.
- Let the user choose a model and a 6–72 hour forecast horizon.
- Display recent readings, forecasts, evaluation metrics, and a monitoring summary.
- Download the forecast as a CSV.

### Data requirements

- One timestamped observation per hour is recommended.
- At least 400 hourly readings are required; a few months or more is recommended for useful seasonality.
- Gaps up to six consecutive hours are interpolated. Longer gaps are rejected so the lag features remain meaningful.
- Optional numeric columns can include `pm25`, `pm10`, `no2`, `o3`, `co`, `temperature_c`, `humidity_pct`, and `wind_speed_kmh`.

### Software and hardware

- Python 3.10 or newer.
- Packages listed in `requirements.txt`.
- A standard laptop CPU is sufficient; no GPU, API key, or network access is needed after dependencies are installed.

## Run it

From this folder:

```bash
python -m venv .venv
```

Activate the environment, then install and launch:

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app opens with the included sample dataset. Use **Upload CSV** in the sidebar to work with your own readings.

## CSV format

Minimum example:

```csv
timestamp,aqi
2026-01-01 00:00:00,42.1
2026-01-01 01:00:00,40.8
```

The target may instead be named `aqi_proxy`. Readings finer than hourly are averaged into hourly values. The provided sample has additional pollutant and weather fields.

## Project files

```text
air_quality_forecasting/
├── air_quality.py             # Cleaning, features, model training, forecasts, AI summary
├── streamlit_app.py           # Interactive dashboard
├── generate_sample_data.py    # Rebuilds the deterministic demo dataset
├── requirements.txt
└── data/
    └── sample_air_quality.csv # Synthetic hourly demonstration data
```

## Evaluation and limitations

The evaluation split is chronological: earlier rows train the models and the latest 20% form a one-hour-ahead holdout. MAE and RMSE are reported in target points. The multi-hour forecast is recursive, which means errors can accumulate as the horizon grows. The starter model uses AQI history and calendar cycles; it does not use future weather forecasts.

The bundled series and its `aqi_proxy` are synthetic and are not an official AQI calculation. For real deployment, use validated local sensor data, the relevant jurisdiction's AQI calculation and thresholds, uncertainty estimates, and expert review. This educational dashboard is not a public-health alert system.

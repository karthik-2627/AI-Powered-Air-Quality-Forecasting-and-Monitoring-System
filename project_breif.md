# Project brief: air quality forecasting

## Problem statement

Hourly air-quality readings are hard to interpret in isolation. Monitoring teams need a practical way to identify trends, estimate near-term changes, and compare whether different forecasting models are useful.

## Proposed solution

Create an interactive dashboard that analyzes timestamped air-quality data, forecasts AQI for the next few hours, compares machine-learning and deep-learning models, and provides a transparent, rule-based AI monitoring summary.

## Objectives

- Prepare and explore an hourly time series.
- Identify relationships between AQI and available pollutant/weather variables.
- Train a random forest and a multilayer neural network for hourly forecasting.
- Evaluate both against a persistence baseline using chronological holdout MAE and RMSE.
- Provide an adjustable 6–72 hour forecast and export it as CSV.
- Explain the forecast direction with visible, rule-based guidance.

## Requirements

### Functional

- Read bundled sample data or accept user-uploaded CSV files.
- Require a timestamp and numeric `aqi` or `aqi_proxy` column.
- Support optional pollutant and weather fields for exploratory analysis.
- Compare models and display metrics, recent readings, and a forecast.
- Allow model and forecast-horizon selection.
- Generate a monitoring summary and downloadable forecast.

### Technical

- Python 3.10+ with Streamlit, pandas, NumPy, and scikit-learn.
- Hourly observations; minimum 400 records recommended for this implementation.
- A CPU-only machine is sufficient; no external API is required.

## System flow

`CSV or sample data → validation and hourly aggregation → exploratory analysis → lag features → model training and time-ordered evaluation → recursive forecast → explainable AI summary and dashboard`

## Scope and limitation

This is a learning prototype. Its bundled values and AQI proxy are synthetic. The forecast is not an official AQI computation or a public-health warning; real deployment would require local standards, real sensor data, uncertainty reporting, and domain review.

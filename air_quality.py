"""Data preparation, forecasting models, and explainable AI guidance."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

LAGS = (1, 2, 3, 6, 12, 24, 48, 168)
TIME_FEATURES = (
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "yearday_sin",
    "yearday_cos",
)


def make_sample_data(periods: int = 365 * 24, seed: int = 7) -> pd.DataFrame:
    """Create one year of deterministic hourly readings for a runnable demo."""
    timestamps = pd.date_range("2025-12-07 00:00", periods=periods, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    hour = timestamps.hour.to_numpy(dtype=float)
    weekday = timestamps.dayofweek.to_numpy(dtype=float)
    day_of_year = timestamps.dayofyear.to_numpy(dtype=float)
    hour_phase = 2 * np.pi * hour / 24
    year_phase = 2 * np.pi * day_of_year / 365.25
    warm_season = -np.cos(year_phase)
    cold_season = (1 + np.cos(year_phase)) / 2
    weekday_factor = np.where(weekday < 5, 1.0, 0.72)
    morning_rush = np.exp(-0.5 * ((hour - 8) / 2.1) ** 2)
    evening_rush = np.exp(-0.5 * ((hour - 18) / 2.5) ** 2)
    commute = (morning_rush + evening_rush) * weekday_factor
    midday_sun = np.exp(-0.5 * ((hour - 14) / 3.2) ** 2)

    temperature = 18 + 10 * warm_season + 4 * np.sin(hour_phase - 1.4) + rng.normal(0, 1.8, periods)
    humidity = np.clip(58 - 12 * warm_season + 9 * np.sin(hour_phase + 0.7) + rng.normal(0, 6, periods), 18, 98)
    wind = np.clip(7 + 2 * np.sin(hour_phase + 1.8) + rng.normal(0, 2.1, periods), 0.4, 18)
    pm25 = np.clip(6 + 9 * cold_season + 13 * commute + 3.5 * (10 - wind) / 10 + rng.normal(0, 3.8, periods), 1, None)
    pm10 = np.clip(9 + 0.62 * pm25 + 3 * cold_season + rng.normal(0, 5, periods), 2, None)
    no2 = np.clip(4 + 17 * commute + rng.normal(0, 4, periods), 1, None)
    ozone = np.clip(7 + (16 + 0.35 * temperature) * midday_sun + rng.normal(0, 4, periods), 1, None)
    co = np.clip(0.12 + 0.5 * commute + rng.normal(0, 0.12, periods), 0.03, None)

    # This transparent composite is a teaching proxy, not a jurisdiction's AQI formula.
    aqi_proxy = np.maximum.reduce((pm25 * 2.0, pm10 * 0.82, no2 * 1.35, ozone * 0.78))
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "aqi_proxy": np.round(aqi_proxy, 2),
            "pm25": np.round(pm25, 2),
            "pm10": np.round(pm10, 2),
            "no2": np.round(no2, 2),
            "o3": np.round(ozone, 2),
            "co": np.round(co, 3),
            "temperature_c": np.round(temperature, 2),
            "humidity_pct": np.round(humidity, 2),
            "wind_speed_kmh": np.round(wind, 2),
        }
    )


def _clean_column_name(value: Any) -> str:
    name = str(value).strip().lower().replace("µ", "u").replace("μ", "u")
    return re.sub(r"[^a-z0-9]+", "_", name).strip("_")


def normalize_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate a CSV and return a regular hourly frame with canonical columns.

    The upload must include a timestamp/date column and an AQI or AQI-proxy
    column. Duplicate/sub-hour readings are averaged to hourly values. Gaps of
    up to six consecutive hours are interpolated; longer gaps are rejected.
    """
    if raw.empty:
        raise ValueError("The uploaded CSV is empty.")

    frame = raw.copy()
    frame.columns = [_clean_column_name(column) for column in frame.columns]
    aliases = {
        "date": "timestamp",
        "datetime": "timestamp",
        "time": "timestamp",
        "air_quality_index": "aqi",
        "aqi_value": "aqi",
        "pm2_5": "pm25",
        "pm_25": "pm25",
        "pm_10": "pm10",
        "ozone": "o3",
        "temperature": "temperature_c",
        "wind_speed": "wind_speed_kmh",
    }
    frame = frame.rename(columns={key: value for key, value in aliases.items() if key in frame.columns})
    if "timestamp" not in frame.columns:
        raise ValueError("CSV needs a timestamp column (timestamp, date, or datetime).")

    target = "aqi_proxy" if "aqi_proxy" in frame.columns else "aqi" if "aqi" in frame.columns else None
    if target is None:
        raise ValueError("CSV needs a numeric aqi or aqi_proxy column.")

    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
    frame[target] = pd.to_numeric(frame[target], errors="coerce")
    frame = frame.dropna(subset=["timestamp", target])
    if frame.empty:
        raise ValueError("No rows have both a valid timestamp and AQI value.")
    if target == "aqi":
        frame["aqi_proxy"] = frame["aqi"]

    numeric_columns = frame.select_dtypes(include="number").columns.tolist()
    if "aqi_proxy" not in numeric_columns:
        numeric_columns.append("aqi_proxy")
    hourly = frame.set_index("timestamp")[numeric_columns].resample("h").mean()
    aqi = hourly["aqi_proxy"].interpolate(method="time", limit=6, limit_area="inside")
    if aqi.isna().any():
        raise ValueError("AQI data has gaps longer than six hours. Clean the series before upload.")
    hourly["aqi_proxy"] = aqi.clip(lower=0)

    if len(hourly) < 400:
        raise ValueError("Please provide at least 400 hourly readings (about 17 days).")
    return hourly.reset_index()


def _time_features(timestamp: pd.Timestamp) -> dict[str, float]:
    timestamp = pd.Timestamp(timestamp)
    hour_phase = 2 * np.pi * timestamp.hour / 24
    weekday_phase = 2 * np.pi * timestamp.dayofweek / 7
    yearday_phase = 2 * np.pi * timestamp.dayofyear / 365.25
    return {
        "hour_sin": float(np.sin(hour_phase)),
        "hour_cos": float(np.cos(hour_phase)),
        "weekday_sin": float(np.sin(weekday_phase)),
        "weekday_cos": float(np.cos(weekday_phase)),
        "yearday_sin": float(np.sin(yearday_phase)),
        "yearday_cos": float(np.cos(yearday_phase)),
    }


def make_supervised(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build one-hour-ahead features from lagged AQI and calendar cycles."""
    readings = data["aqi_proxy"].astype(float).reset_index(drop=True)
    features = pd.DataFrame(index=data.index)
    for lag in LAGS:
        features[f"aqi_lag_{lag}h"] = readings.shift(lag)

    timestamps = pd.to_datetime(data["timestamp"], utc=True)
    hours = timestamps.dt.hour.to_numpy()
    weekdays = timestamps.dt.dayofweek.to_numpy()
    yeardays = timestamps.dt.dayofyear.to_numpy()
    features["hour_sin"] = np.sin(2 * np.pi * hours / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hours / 24)
    features["weekday_sin"] = np.sin(2 * np.pi * weekdays / 7)
    features["weekday_cos"] = np.cos(2 * np.pi * weekdays / 7)
    features["yearday_sin"] = np.sin(2 * np.pi * yeardays / 365.25)
    features["yearday_cos"] = np.cos(2 * np.pi * yeardays / 365.25)

    valid = features.notna().all(axis=1)
    return features.loc[valid].reset_index(drop=True), readings.loc[valid].reset_index(drop=True)


def train_models(data: pd.DataFrame) -> dict[str, Any]:
    """Train and chronologically evaluate a baseline, random forest, and DNN."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    features, target = make_supervised(data)
    if len(features) < 300:
        raise ValueError("Not enough usable rows after lag creation; provide more hourly data.")

    split = int(len(features) * 0.8)
    x_train, x_test = features.iloc[:split], features.iloc[split:]
    y_train, y_test = target.iloc[:split], target.iloc[split:]

    forest = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    )
    neural_net = make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(32, 16, 8),
            activation="relu",
            alpha=0.002,
            learning_rate_init=0.002,
            max_iter=140,
            early_stopping=True,
            n_iter_no_change=12,
            random_state=42,
        ),
    )
    forest.fit(x_train, y_train)
    neural_net.fit(x_train, y_train)

    predictions = {
        "Persistence baseline": x_test["aqi_lag_1h"].to_numpy(),
        "Random forest": forest.predict(x_test),
        "Deep learning (MLP)": neural_net.predict(x_test),
    }
    metric_rows = []
    for name, values in predictions.items():
        metric_rows.append(
            {
                "Model": name,
                "MAE (points)": float(mean_absolute_error(y_test, values)),
                "RMSE (points)": float(np.sqrt(mean_squared_error(y_test, values))),
            }
        )
    metrics = pd.DataFrame(metric_rows).sort_values("MAE (points)").reset_index(drop=True)
    models = {"Random forest": forest, "Deep learning (MLP)": neural_net}
    return {
        "models": models,
        "metrics": metrics,
        "feature_columns": features.columns.tolist(),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
    }


def forecast_ahead(
    model: Any,
    data: pd.DataFrame,
    feature_columns: list[str],
    horizon: int,
) -> pd.DataFrame:
    """Make recursive hourly predictions using only readings available so far."""
    history = data["aqi_proxy"].astype(float).tolist()
    last_timestamp = pd.Timestamp(data["timestamp"].iloc[-1])
    forecast_rows = []
    for step in range(1, horizon + 1):
        timestamp = last_timestamp + pd.Timedelta(hours=step)
        row: dict[str, float] = {}
        for lag in LAGS:
            row[f"aqi_lag_{lag}h"] = float(history[-lag])
        row.update(_time_features(timestamp))
        prediction = max(0.0, float(model.predict(pd.DataFrame([row])[feature_columns])[0]))
        history.append(prediction)
        forecast_rows.append({"timestamp": timestamp, "aqi_forecast": prediction})
    return pd.DataFrame(forecast_rows)


def correlation_insights(data: pd.DataFrame) -> pd.DataFrame:
    """Rank available pollutant/weather columns by correlation with AQI."""
    numeric = data.select_dtypes(include="number").drop(columns=["aqi_proxy", "aqi"], errors="ignore")
    correlations = numeric.corrwith(data["aqi_proxy"]).dropna()
    result = correlations.rename("Correlation with AQI").rename_axis("Feature").reset_index()
    return result.assign(Absolute=result["Correlation with AQI"].abs()).sort_values(
        "Absolute", ascending=False
    ).drop(columns="Absolute").reset_index(drop=True)


def ai_guidance(data: pd.DataFrame, forecast: pd.DataFrame) -> dict[str, str | float]:
    """Generate a transparent trend summary and monitoring prompt."""
    latest = float(data["aqi_proxy"].iloc[-1])
    ending = float(forecast["aqi_forecast"].iloc[-1])
    peak_row = forecast.loc[forecast["aqi_forecast"].idxmax()]
    change = ending - latest
    if change >= 5:
        trend = "Rising"
        prompt = "Review nearby readings and local air-quality notices before sharing a public update."
    elif change <= -5:
        trend = "Falling"
        prompt = "Keep monitoring; confirm the improvement with observed readings as they arrive."
    else:
        trend = "Broadly stable"
        prompt = "Continue routine monitoring and compare the next readings with this forecast."

    return {
        "trend": trend,
        "change": change,
        "peak": float(peak_row["aqi_forecast"]),
        "peak_time": pd.Timestamp(peak_row["timestamp"]).strftime("%b %d, %H:%M UTC"),
        "prompt": prompt,
    }

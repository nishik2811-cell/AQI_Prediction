"""Forecast Delhi AQI from a trusted local model and recent hourly readings."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

POLLUTANTS = ["pm2_5", "pm10", "no", "no2", "nh3", "co", "so2", "o3"]
WEATHER = ["T2M", "RH2M", "WS10M", "PRECTOTCORR"]


def get_season(month):
    if month in [12, 1, 2]:
        return 1
    elif month in [3, 4, 5]:
        return 2
    elif month in [6, 7, 8]:
        return 3
    else:
        return 4


def get_pm25_subindex(x):
    if pd.isna(x):
        return 0
    elif x <= 30:
        return x * 50 / 30
    elif x <= 60:
        return 50 + (x - 30) * 50 / 30
    elif x <= 90:
        return 100 + (x - 60) * 100 / 30
    elif x <= 120:
        return 200 + (x - 90) * 100 / 30
    elif x <= 250:
        return 300 + (x - 120) * 100 / 130
    else:
        return 400 + (x - 250) * 100 / 130


def get_pm10_subindex(x):
    if pd.isna(x):
        return 0
    elif x <= 50:
        return x
    elif x <= 100:
        return 50 + (x - 50) * 50 / 50
    elif x <= 250:
        return 100 + (x - 100) * 100 / 150
    elif x <= 350:
        return 200 + (x - 250) * 100 / 100
    elif x <= 430:
        return 300 + (x - 350) * 100 / 80
    else:
        return 400 + (x - 430) * 100 / 80


def engineer_features(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    df["hour"] = df["date"].dt.hour
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["quarter"] = df["date"].dt.quarter
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["season"] = df["month"].apply(get_season)

    # --- Cyclical encodings ---
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    df["season_sin"] = np.sin(2 * np.pi * df["season"] / 4)
    df["season_cos"] = np.cos(2 * np.pi * df["season"] / 4)

    df["weekday_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["weekday_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # --- Lag + rolling features ---
    for col in POLLUTANTS:
        df[f"{col}_lag1"] = df[col].shift(1)
        df[f"{col}_lag24"] = df[col].shift(24)

    for col in ["pm2_5", "pm10", "co"]:
        df[f"{col}_rolling3"] = df[col].shift(1).rolling(window=3, min_periods=1).mean()
        df[f"{col}_rolling24"] = df[col].shift(1).rolling(window=24, min_periods=1).mean()

    df = df.iloc[24:].reset_index(drop=True)

    df["pm2_5_raw"] = df["pm2_5"]
    df["pm10_raw"] = df["pm10"]

    return df


def particulate_aqi(frame):
    pm25 = frame["pm2_5"].map(get_pm25_subindex)
    pm10 = frame["pm10"].map(get_pm10_subindex)
    return np.maximum(pm25, pm10).round()


def model_inputs(engineered):
    frame = engineered.set_index("date").drop(columns=["pm2_5_raw", "pm10_raw"])
    frame["aqi_now"] = particulate_aqi(frame)
    return frame


def forecast_inputs(readings, horizon, feature_names=None):
    # Older saved day-ahead forests use the same columns as the original hourly model.
    if horizon == 24 and (feature_names is None or "log_pm2_5" in feature_names):
        frame = np.log1p(readings[POLLUTANTS]).add_prefix("log_")
        daily = readings[POLLUTANTS].rolling(24).mean()
        frame = frame.join(np.log1p(daily).add_prefix("log_mean24_"))
        for col in ("pm2_5", "pm10"):
            frame[f"log_mean6_{col}"] = np.log1p(readings[col].rolling(6).mean())
        for name, position, period in (("hour", readings.index.hour, 24),
                                       ("year", readings.index.dayofyear, 365.25)):
            angle = 2 * np.pi * position / period
            for harmonic in (1, 2):
                frame[f"{name}_sin{harmonic}"] = np.sin(harmonic * angle)
                frame[f"{name}_cos{harmonic}"] = np.cos(harmonic * angle)
        return frame.iloc[24:]

    frame = model_inputs(engineer_features(readings.reset_index()))
    if horizon == 1:
        for col in ("pm2_5", "pm10"):
            delta = readings[col].diff()
            frame[f"{col}_delta"] = delta
            frame[f"{col}_acceleration"] = delta.diff()
            frame[f"{col}_projected"] = readings[col] + delta
    return frame


def utc_times(series):
    times = pd.to_datetime(series, utc=True, format="mixed").dt.tz_localize(None)
    if times.isna().any():
        raise ValueError(f"missing timestamp in {series.name}")
    return times


def read_weather(path):
    frame = pd.read_csv(path)
    values = frame[WEATHER].apply(pd.to_numeric)
    if (not np.isfinite(values).all().all() or (values == -999).any().any()
            or not values.RH2M.between(0, 100).all()
            or (values[["WS10M", "PRECTOTCORR"]] < 0).any().any()):
        raise ValueError("weather contains missing or invalid measurements")
    frame[WEATHER] = values
    return frame


def read_weather_history(path):
    frame = read_weather(path)
    frame["date"] = utc_times(frame["date"])
    dates = frame["date"]
    if dates.duplicated().any() or not dates.eq(dates.dt.floor("h")).all():
        raise ValueError("weather history requires unique hourly timestamps")
    return frame.set_index("date")[WEATHER]


def issued_weather(path, origins, horizon):
    forecasts = read_weather(path)
    forecasts["issued_at"] = utc_times(forecasts["issued_at"])
    forecasts["valid_at"] = utc_times(forecasts["valid_at"])
    if forecasts.duplicated(["issued_at", "valid_at"]).any():
        raise ValueError("duplicate weather forecast issue and validity times")
    forecasts["date"] = forecasts["valid_at"] - pd.Timedelta(hours=horizon)
    eligible = forecasts[forecasts["issued_at"] <= forecasts["date"]]
    latest = eligible.sort_values("issued_at").drop_duplicates("date", keep="last")
    return latest.set_index("date")[WEATHER].reindex(origins)


def save_model(path, model, horizon):
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        joblib.dump({"model": model, "horizon_hours": horizon}, temporary, compress=3)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def predict(model_path, readings_path, weather_path=None):
    bundle = joblib.load(model_path)
    model, horizon = bundle["model"], bundle["horizon_hours"]
    history = pd.read_csv(readings_path, usecols=["date", *POLLUTANTS])
    history["date"] = utc_times(history["date"])
    history = history.sort_values("date").tail(25)
    hours = pd.DatetimeIndex(history["date"])
    if (len(hours) != 25 or not hours.equals(hours.floor("h"))
            or not (hours[1:] - hours[:-1] == pd.Timedelta(hours=1)).all()):
        raise ValueError("provide 25 consecutive hourly pollutant readings ending at the forecast origin")
    history[POLLUTANTS] = history[POLLUTANTS].apply(pd.to_numeric)
    if not np.isfinite(history[POLLUTANTS]).all().all() or (history[POLLUTANTS] < 0).any().any():
        raise ValueError("all recent pollutant readings must be finite and nonnegative")
    inputs = forecast_inputs(history.set_index("date"), horizon, model.feature_names_in_)
    if WEATHER[0] in model.feature_names_in_:
        if weather_path is None:
            raise ValueError("this model requires --weather-forecasts for the target hour")
        weather = issued_weather(weather_path, inputs.index, horizon)
        if weather.isna().any().any():
            raise ValueError("no target-hour weather forecast issued by the AQI forecast origin")
        inputs = inputs.join(weather)
    elif weather_path is not None:
        raise ValueError("this model was trained without weather")
    origin = hours[-1]
    forecast = model.predict(inputs.loc[:, model.feature_names_in_])[0]
    return origin, origin + pd.Timedelta(hours=horizon), float(forecast)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Trusted .joblib file produced by main_changes.py")
    parser.add_argument("readings", type=Path, help="Recent hourly Delhi pollutant readings in CSV format")
    parser.add_argument("--weather-forecasts", type=Path)
    args = parser.parse_args()
    try:
        origin, target, value = predict(args.model, args.readings, args.weather_forecasts)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Forecast input error: {exc}\n")
    print(f"Readings through {origin} UTC | Forecast for {target} UTC | AQI {value:.1f}")

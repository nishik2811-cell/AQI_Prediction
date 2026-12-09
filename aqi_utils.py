"""Shared helpers for the Delhi AQI pipeline (main_changes.py)."""

import os

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor

# India's National AQI (CPCB) runs from 0 to 500.
AQI_MAX = 500
AQI_BANDS = [
    (50, "Good"),
    (100, "Satisfactory"),
    (200, "Moderate"),
    (300, "Poor"),
    (400, "Very Poor"),
    (AQI_MAX, "Severe"),
]


def get_pm25_subindex(x):
    """CPCB sub-index for a 24-hour average PM2.5 concentration (µg/m³)."""
    if pd.isna(x):
        return np.nan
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
        return min(AQI_MAX, 400 + (x - 250) * 100 / 130)


def get_pm10_subindex(x):
    """CPCB sub-index for a 24-hour average PM10 concentration (µg/m³)."""
    if pd.isna(x):
        return np.nan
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
        return min(AQI_MAX, 400 + (x - 430) * 100 / 80)


def aqi_band(aqi):
    """CPCB category name for an AQI value."""
    for upper, name in AQI_BANDS:
        if aqi <= upper:
            return name
    return AQI_BANDS[-1][1]


def add_aqi_now(df, horizon):
    """Add the official AQI for each hour plus AQI-based features.

    CPCB's AQI uses the AVERAGE PM2.5 / PM10 of the last 24 hours (at least
    16 valid hours), not a single hourly reading, and is capped at 500.
    Uses the RAW (unscaled, µg/m³) pm2_5 / pm10 columns, then drops them.
    """
    df = df.copy()
    pm25_24h = df["pm2_5_raw"].rolling(24, min_periods=16).mean()
    pm10_24h = df["pm10_raw"].rolling(24, min_periods=16).mean()
    df["aqi_now"] = np.fmax(
        pm25_24h.apply(get_pm25_subindex), pm10_24h.apply(get_pm10_subindex)
    ).round(0)

    df["aqi_lag1"] = df["aqi_now"].shift(1)
    df["aqi_lag24"] = df["aqi_now"].shift(24)
    df["aqi_change_1h"] = df["aqi_now"] - df["aqi_lag1"]

    # The AQI `horizon` hours from now averages hours t+horizon-23 .. t+horizon.
    # For horizons under 24h, part of that window has already happened:
    # give the model the average of that known part.
    if horizon < 24:
        known_hours = 24 - horizon
        df["pm2_5_known_window"] = (
            df["pm2_5_raw"].rolling(known_hours, min_periods=1).mean()
        )
        df["pm10_known_window"] = (
            df["pm10_raw"].rolling(known_hours, min_periods=1).mean()
        )

    return df.drop(columns=["pm2_5_raw", "pm10_raw"])


# Weather columns that get the detailed treatment in add_target_window_weather.
WEATHER_DETAIL = ["boundary_layer_m", "wind_speed_ms", "wind_u_ms", "wind_v_ms",
                  "temperature_c", "humidity_pct"]
LOW_MIXING_M = 300  # boundary layer below this traps smoke near the ground


def load_weather(history_file, forecast_file=None):
    """Hourly weather: the ERA5 history, then (if the file exists) the
    Open-Meteo forecast for the hours after it. Where both have an hour, the
    history is kept. Hours missing from both stay as NaN rows."""
    weather = pd.read_csv(history_file, parse_dates=["date"]).set_index("date")
    if forecast_file and os.path.exists(forecast_file):
        forecast = pd.read_csv(forecast_file, parse_dates=["date"]).set_index("date")
        weather = pd.concat([weather, forecast[forecast.index > weather.index.max()]])
    return weather.asfreq("h")


def add_target_window_weather(df, weather, horizon):
    """Add the average weather over the hours being forecast (t+1 .. t+horizon).

    `weather` is a CSV path or a frame from load_weather. In live use the
    coming hours come from a weather forecast. When training on history, the
    observed weather stands in for that forecast, so scores are a best case:
    real weather forecasts have some error of their own.
    """
    if isinstance(weather, pd.DataFrame):
        weather = weather.copy()
    else:
        weather = pd.read_csv(weather, parse_dates=["date"]).set_index("date").asfreq("h")
    # Wind direction is circular (359° is next to 1°), so split it into
    # east-west (u) and north-south (v) components before averaging.
    radians = np.radians(weather["wind_dir_deg"])
    weather["wind_u_ms"] = weather["wind_speed_ms"] * np.sin(radians)
    weather["wind_v_ms"] = weather["wind_speed_ms"] * np.cos(radians)
    weather = weather.drop(columns="wind_dir_deg")

    upcoming = weather.rolling(horizon).mean().shift(-horizon)
    upcoming["precip_mm"] = weather["precip_mm"].rolling(horizon).sum().shift(-horizon)
    upcoming.columns = [f"{c}_next{horizon}h" for c in upcoming.columns]

    # The window in two halves (when the air clears matters, not only whether
    # it does), the lowest mixing height in it and its hours of low mixing,
    # and how the coming hours differ from the last ones. Each group lowered
    # the cross-validation error on the training data.
    half = horizon // 2
    for key in WEATHER_DETAIL:
        upcoming[f"{key}_next0_{half}h"] = weather[key].rolling(half).mean().shift(-half)
        upcoming[f"{key}_next{half}_{horizon}h"] = weather[key].rolling(horizon - half).mean().shift(-horizon)
        upcoming[f"{key}_change_vs_last{horizon}h"] = (
            weather[key].rolling(horizon).mean().shift(-horizon) - weather[key].rolling(horizon).mean()
        )
    blh = weather["boundary_layer_m"]
    upcoming[f"boundary_layer_m_min_next{horizon}h"] = blh.rolling(horizon).min().shift(-horizon)
    upcoming[f"low_mixing_hours_next{horizon}h"] = (
        blh.where(blh < LOW_MIXING_M).rolling(horizon, min_periods=1).count().shift(-horizon)
    )
    upcoming[f"precip_mm_last{horizon}h"] = weather["precip_mm"].rolling(horizon).sum()

    # Forecasts more than a day ahead: each day's weather on its own, and the
    # target day (the 24 hours the forecast AQI averages) in two halves, so a
    # calm last day is not hidden by breezy days before it. Lowered the
    # cross-validation error of the 3-day forecast; neutral at 2 days.
    if horizon > 24:
        for day in range(1, horizon // 24 + 1):
            end = 24 * day  # hours t+end-23 .. t+end
            for key in WEATHER_DETAIL + ["precip_mm", "cloud_cover_pct"]:
                block = weather[key].rolling(24)
                block = block.sum() if key == "precip_mm" else block.mean()
                upcoming[f"{key}_day{day}"] = block.shift(-end)
            upcoming[f"boundary_layer_m_min_day{day}"] = blh.rolling(24).min().shift(-end)
            upcoming[f"low_mixing_hours_day{day}"] = (
                blh.where(blh < LOW_MIXING_M).rolling(24, min_periods=1).count().shift(-end)
            )
        for key in WEATHER_DETAIL:
            upcoming[f"{key}_target_day_first12h"] = weather[key].rolling(12).mean().shift(-(horizon - 12))
            upcoming[f"{key}_target_day_last12h"] = weather[key].rolling(12).mean().shift(-horizon)
    return df.merge(upcoming.reset_index(), on="date", how="left")


def add_fire_features(df, fires_file):
    """Add crop-fire activity upwind of Delhi over the last 24 hours.

    Counts and total fire radiative power (MW) of satellite fire detections
    over Punjab, Haryana and Delhi (NASA FIRMS, MODIS). Only past hours are
    used, so these are known at forecast time.
    """
    fires = pd.read_csv(fires_file, parse_dates=["date"]).set_index("date")
    hours = pd.date_range(fires.index.min().floor("D"), df["date"].max(), freq="h")
    fires = fires.reindex(hours, fill_value=0)  # no detection = no fire
    recent = pd.DataFrame({
        "fires_last24h": fires["fire_count"].rolling(24, min_periods=1).sum(),
        "fire_frp_last24h": fires["fire_frp_mw"].rolling(24, min_periods=1).sum(),
    })
    recent.index.name = "date"
    return df.merge(recent.reset_index(), on="date", how="left")


def add_cams_features(df, cams_file, horizon):
    """Add the CAMS pollution forecast (Copernicus atmosphere model, via
    Open-Meteo): its average PM2.5 and PM10 over the target day (the 24 hours
    the AQI at t+horizon averages) and over the last 24 hours, and the change
    it expects between them; plus dust over the target day. CAMS misses some
    of Delhi's local pollution, but it simulates smoke and dust blowing in.

    Hours before CAMS data starts (August 2022) get -1, "unknown", which the
    trees can tell apart from any real value.
    """
    cams = pd.read_csv(cams_file, parse_dates=["date"]).set_index("date").asfreq("h")
    out = pd.DataFrame(index=cams.index)
    for key in ("pm2_5", "pm10"):
        day = cams[key].rolling(24).mean()
        target = day.shift(-horizon)
        out[f"cams_{key}_target_day"] = target
        out[f"cams_{key}_last24h"] = day
        out[f"cams_{key}_change"] = np.log(target + 1) - np.log(day + 1)
    out["cams_dust_target_day"] = cams["dust"].rolling(24).mean().shift(-horizon)
    out.index.name = "date"
    df = df.merge(out.reset_index(), on="date", how="left")
    columns = list(out.columns)
    unknown = df["date"] < cams.index.min() + pd.Timedelta(hours=24)
    df.loc[unknown, columns] = df.loc[unknown, columns].fillna(-1)
    return df


def aqi_from_averages(pm25_24h, pm10_24h):
    """CPCB AQI from 24-hour average PM2.5 and PM10 (arrays), 0-500."""
    pm25 = np.maximum(np.asarray(pm25_24h, dtype=float), 0)
    pm10 = np.maximum(np.asarray(pm10_24h, dtype=float), 0)
    sub25 = np.array([get_pm25_subindex(v) for v in pm25])
    sub10 = np.array([get_pm10_subindex(v) for v in pm10])
    return np.clip(np.round(np.fmax(sub25, sub10)), 0, AQI_MAX)


class AQIForecaster(BaseEstimator, RegressorMixin):
    """Next-day AQI as the average of three forecasts:

    1. the AQI itself, trained on absolute error (the error we score), and
    2.-3. tomorrow's 24-hour average PM2.5 and PM10, predicted as the (log)
       change from the last 24 hours' averages, then turned into AQI with
       the CPCB formula, the same way the real AQI is computed. One pair of
       models is trained on squared error, one on absolute error.

    All use gradient-boosted trees. Each PM route alone beat the single AQI
    model in time-series cross-validation on the training data, and the
    average of all three beat every part.
    """

    PM_NOW = {"pm2_5": "pm2_5_rolling24", "pm10": "pm10_rolling24"}
    PM_LOSSES = ("squared_error", "absolute_error")

    def __init__(self, max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                 min_samples_leaf=100, l2_regularization=1.0):
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization

    def _trees(self, loss):
        return HistGradientBoostingRegressor(
            loss=loss, max_iter=self.max_iter, learning_rate=self.learning_rate,
            max_leaf_nodes=self.max_leaf_nodes, min_samples_leaf=self.min_samples_leaf,
            l2_regularization=self.l2_regularization, random_state=42,
        )

    def fit(self, X, y, pm_next24h, sample_weight=None):
        """y: AQI to forecast; pm_next24h: DataFrame with the pm2_5 and pm10
        averages of the same 24 hours that AQI is computed from."""
        self.direct_ = self._trees("absolute_error").fit(X, y, sample_weight=sample_weight)
        self.pm_ = {}
        for loss in self.PM_LOSSES:
            for pollutant, now_col in self.PM_NOW.items():
                change = np.log1p(pm_next24h[pollutant]) - np.log1p(X[now_col])
                self.pm_[loss, pollutant] = self._trees(loss).fit(X, change, sample_weight=sample_weight)
        return self

    def predict_pm(self, X, loss="squared_error"):
        """Forecast of tomorrow's 24-hour averages {pollutant: µg/m³}."""
        return {p: np.expm1(self.pm_[loss, p].predict(X) + np.log1p(X[now]))
                for p, now in self.PM_NOW.items()}

    def predict(self, X):
        forecasts = [np.clip(self.direct_.predict(X), 0, AQI_MAX)]
        for loss in self.PM_LOSSES:
            pm = self.predict_pm(X, loss)
            forecasts.append(aqi_from_averages(pm["pm2_5"], pm["pm10"]))
        return np.mean(forecasts, axis=0)

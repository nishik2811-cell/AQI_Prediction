"""Replay 24-hour Delhi weather forecasts from hourly observations (UTC)."""
import argparse
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from forecast import WEATHER, read_weather_history


def forecast_weather(history):
    hourly = history.sort_index().asfreq("h")
    features = pd.concat(
        [hourly.shift(lag).add_suffix(f"_lag{lag}") for lag in (0, 3, 6, 12, 24, 48)],
        axis=1,
    )
    for name, position, period in (("hour", hourly.index.hour, 24),
                                    ("year", hourly.index.dayofyear, 365.25)):
        angle = 2 * np.pi * position / period
        features[f"{name}_sin"] = np.sin(angle)
        features[f"{name}_cos"] = np.cos(angle)
    features = features.dropna()
    tomorrow = hourly.shift(-24).reindex(features.index)
    months = features.index.to_period("M")
    forecasts = []
    for month in months.unique():
        # Refit monthly, using only weather outcomes preceding this month.
        known = (features.index + pd.Timedelta(days=1) < month.start_time) & tomorrow.notna().all(axis=1)
        if known.sum() < 30 * 24:
            continue
        model = make_pipeline(StandardScaler(), Ridge(alpha=10))
        model.fit(features.loc[known], tomorrow.loc[known])
        origins = features.loc[months == month]
        forecast = pd.DataFrame(model.predict(origins), columns=WEATHER, index=origins.index)
        forecast["RH2M"] = forecast["RH2M"].clip(0, 100)
        forecast[["WS10M", "PRECTOTCORR"]] = forecast[["WS10M", "PRECTOTCORR"]].clip(lower=0)
        forecast["valid_at"] = forecast.index + pd.Timedelta(days=1)
        forecasts.append(forecast)
    if not forecasts:
        raise ValueError("provide at least 30 complete training days before a forecast month, plus lag history")
    return pd.concat(forecasts).rename_axis("issued_at").reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", help="CSV with date, T2M, RH2M, WS10M and PRECTOTCORR")
    args = parser.parse_args()
    try:
        forecast_weather(read_weather_history(args.history)).to_csv(sys.stdout, index=False)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Weather input error: {exc}\n")

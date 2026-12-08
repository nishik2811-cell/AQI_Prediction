import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from forecast import POLLUTANTS, WEATHER, forecast_inputs, issued_weather, predict, read_weather_history
from weather_forecast import forecast_weather


class ForecastTest(unittest.TestCase):
    def test_training_features_match_25_hour_live_window(self):
        history = pd.read_csv("delhi_aqi.csv", nrows=80, parse_dates=["date"]).set_index("date")
        window = history.iloc[15:40]
        origin = window.index[-1]
        for horizon in (1, 24):
            past = forecast_inputs(window, horizon)
            full = forecast_inputs(history, horizon)
            pd.testing.assert_series_equal(past.loc[origin], full.loc[origin])
        pm = window.pm2_5
        self.assertAlmostEqual(forecast_inputs(window, 1).at[origin, "pm2_5_acceleration"],
                               pm.iloc[-1] - 2 * pm.iloc[-2] + pm.iloc[-3])
        self.assertAlmostEqual(past.at[origin, "log_mean24_pm2_5"], np.log1p(pm.tail(24).mean()))

    def test_issued_forecast_cutoff(self):
        origin = pd.Timestamp("2023-01-24 08:00")
        rows = []
        for offset in (-2, 0, 1):
            rows.append(dict(issued_at=origin + pd.Timedelta(hours=offset),
                             valid_at=origin + pd.Timedelta(days=1),
                             **dict.fromkeys(WEATHER, 10 + offset)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "issued.csv"
            frame = pd.DataFrame(rows)
            frame.to_csv(path, index=False)
            matched = issued_weather(path, pd.DatetimeIndex([origin]), 24)
            self.assertEqual(matched.iloc[0]["T2M"], 10)
            frame.tail(1).to_csv(path, index=False)
            self.assertTrue(issued_weather(path, [origin], 24).isna().all().all())

    def test_replay_cannot_see_later_weather(self):
        history = read_weather_history("delhi_weather_hourly.csv").iloc[:2000]
        origin = history.index[-48]
        replay = forecast_weather(history).set_index("issued_at")
        prefix = forecast_weather(history.loc[:origin]).set_index("issued_at")
        np.testing.assert_allclose(replay.loc[origin, WEATHER].astype(float),
                                   prefix.loc[origin, WEATHER].astype(float))

    def test_saved_models_and_missing_reading(self):
        history = pd.read_csv("delhi_aqi.csv").tail(25)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "readings.csv"
            history.to_csv(path, index=False)
            origin, target, value = predict("aqi-1h.joblib", path)
            self.assertEqual(target - origin, pd.Timedelta(hours=1))
            self.assertTrue(np.isfinite(value))
            with self.assertRaisesRegex(ValueError, "requires --weather-forecasts"):
                predict("aqi-24h-weather.joblib", path)
            issued = Path(directory) / "weather.csv"
            pd.DataFrame([dict(issued_at=origin, valid_at=origin + pd.Timedelta(days=1),
                               **dict.fromkeys(WEATHER, 10))]).to_csv(issued, index=False)
            _, tomorrow, estimate = predict("aqi-24h-weather.joblib", path, issued)
            self.assertEqual(tomorrow - origin, pd.Timedelta(days=1))
            self.assertTrue(np.isfinite(estimate))
            history.loc[history.index[-2], POLLUTANTS[0]] = np.nan
            history.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "finite"):
                predict("aqi-1h.joblib", path)
            history.iloc[1:].to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "25 consecutive"):
                predict("aqi-1h.joblib", path)


if __name__ == "__main__":
    unittest.main()

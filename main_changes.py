"""
Delhi AQI pipeline
1. Clean hourly PM2.5 / PM10 from Delhi's monitoring stations
2. Combine the stations into one citywide series
3. Feature engineering
4. Official (CPCB) AQI + next-day AQI forecast model
5. Dashboard data (data.js)

Input files come from download_data.py (already included in the repo).
"""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from aqi_utils import (
    AQI_BANDS,
    AQIForecaster,
    add_aqi_now,
    add_fire_features,
    add_target_window_weather,
    aqi_band,
    get_pm10_subindex,
    get_pm25_subindex,
)

# ============================================================
# CONSTANTS
# ============================================================
STATION_HOURLY_FILE = "delhi_stations_hourly.csv.gz"
STATIONS_FILE = "delhi_stations.csv"
WEATHER_FILE = "delhi_weather.csv"
FIRES_FILE = "delhi_fires.csv"
CITY_FILE = "delhi_aqi_final.csv"
MODEL_FILE = "aqi_forecast_model.joblib"

POLLUTANTS = ["pm2_5", "pm10"]
# Hourly values above these are sensor errors, not air (µg/m³).
MAX_PLAUSIBLE = {"pm2_5": 1000, "pm10": 1500}
MIN_FREEZE_RUN = 6  # identical value for 6+ hours = stuck sensor
SPIKE_FACTOR = 3  # one-hour spike: 3x both neighbours ...
SPIKE_MIN_JUMP = 200  # ... and at least 200 µg/m³ above them
MIN_STATIONS = 2  # citywide value needs at least this many stations
MAX_GAP_FILL = 3  # interpolate across gaps of up to 3 hours only

# Forecast the AQI this many hours ahead. CPCB's AQI is a 24-hour average,
# so it moves slowly: 1h ahead is nearly trivial, 24h (next day) is the
# forecast that matters.
FORECAST_HORIZON = 24

# Use the weather expected over the forecast window (ERA5 via Open-Meteo,
# incl. boundary-layer height) and crop fires over the last 24 hours.
USE_WEATHER_FORECAST = True
USE_FIRES = True

# Delhi's air has changed over the decade (far less crop burning since 2024),
# so recent years count more in training: a reading's weight halves for every
# year it is older than the newest training hour. Chosen by time-series
# cross-validation on the training data (half-lives of 1, 2, 3 years, none).
RECENT_HALF_LIFE_YEARS = 2

IST_OFFSET = pd.Timedelta(hours=5, minutes=30)  # timestamps in the data are UTC


def make_model():
    """Blend of a direct AQI forecast and a PM-average forecast (see
    AQIForecaster). The method and these tree settings won a 4-fold
    time-series cross-validation on the training data only (never the test set)."""
    return AQIForecaster(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=100,
        l2_regularization=1.0,
    )


def recency_weights(row_dates):
    """Weight 1 for the newest hour, halving every RECENT_HALF_LIFE_YEARS."""
    age_years = (row_dates.max() - row_dates).dt.days / 365.25
    return 0.5 ** (age_years / RECENT_HALF_LIFE_YEARS)


def stuck_mask(series, min_run):
    """True for every hour in a run of >= min_run identical readings."""
    run_id = (series != series.shift()).cumsum()
    run_length = series.groupby(run_id).transform("size")
    return series.notna() & (run_length >= min_run)


# ============================================================
# STEP 1 — LOAD STATION DATA + BASIC CHECKS
# ============================================================
raw = pd.read_csv(STATION_HOURLY_FILE, parse_dates=["date"]).set_index("date")
print(f"Duplicate timestamps: {raw.index.duplicated().sum()}")
# Strict one-row-per-hour grid, so "consecutive rows" means consecutive hours.
full_range = pd.date_range(raw.index.min(), raw.index.max(), freq="1h")
raw = raw.reindex(full_range)
raw.index.name = "date"
stations = pd.read_csv(STATIONS_FILE)
sites = stations["site"].tolist()
print(f"Stations: {len(sites)}  |  hours: {len(raw)}  "
      f"({raw.index.min():%Y-%m-%d} to {raw.index.max():%Y-%m-%d}, UTC)")

raw_readings = int(raw.notna().sum().sum())
print(f"Station readings (hourly averages): {raw_readings:,}")

df = raw.copy()
removed = {}


def count_and_remove(name, mask):
    removed[name] = int(mask.sum().sum())
    df[mask] = np.nan
    print(f"  {name}: {removed[name]:,} readings removed")


# ============================================================
# STEP 2 — IMPOSSIBLE READINGS
# ============================================================
print("\nFix 1 — Impossible readings:")
count_and_remove("zero_or_negative", df <= 0)
too_high = pd.DataFrame(False, index=df.index, columns=df.columns)
for col in df.columns:
    pollutant = "pm2_5" if col.endswith("pm2_5") else "pm10"
    too_high[col] = df[col] > MAX_PLAUSIBLE[pollutant]
count_and_remove("above_plausible_max", too_high)

# PM2.5 is part of PM10, so PM2.5 > PM10 at the same station means one of
# the two sensors is wrong. We can't tell which: drop both.
inverted = pd.DataFrame(False, index=df.index, columns=df.columns)
for site in sites:
    a, b = f"{site}_pm2_5", f"{site}_pm10"
    if a in df and b in df:
        bad = df[a] > df[b]
        inverted[a] = inverted[b] = bad
count_and_remove("pm25_above_pm10", inverted)


# ============================================================
# STEP 3 — STUCK SENSORS
# ============================================================
print(f"\nFix 2 — Stuck sensors (same value {MIN_FREEZE_RUN}+ hours in a row):")
stuck = pd.DataFrame({col: stuck_mask(df[col], MIN_FREEZE_RUN) for col in df.columns})
count_and_remove("stuck_sensor", stuck)


# ============================================================
# STEP 4 — ONE-HOUR SPIKES
# ============================================================
print("\nFix 3 — One-hour spikes:")
before, after = df.shift(1), df.shift(-1)
spikes = (
    (df > SPIKE_FACTOR * before)
    & (df > SPIKE_FACTOR * after)
    & (df - np.fmax(before, after) > SPIKE_MIN_JUMP)
)
count_and_remove("one_hour_spike", spikes)
clean_readings = int(df.notna().sum().sum())


# ============================================================
# STEP 5 — CITYWIDE SERIES
# ============================================================
# The median across stations: one broken station can't drag it around, and
# it is close to the city AQI CPCB publishes (an average over stations).
print("\nCitywide series (median across stations):")
city = pd.DataFrame(index=full_range)
city.index.name = "date"
for pollutant in POLLUTANTS:
    cols = [c for c in df.columns if c.endswith("_" + pollutant)]
    values = df[cols]
    n = values.notna().sum(axis=1)
    city[pollutant] = values.median(axis=1).where(n >= MIN_STATIONS)
city["n_stations"] = df[[c for c in df.columns if c.endswith("_pm2_5")]].notna().sum(axis=1)

missing_before = int(city["pm2_5"].isna().sum())
for pollutant in POLLUTANTS:
    city[pollutant] = city[pollutant].interpolate(limit=MAX_GAP_FILL, limit_area="inside")
gaps_filled = missing_before - int(city["pm2_5"].isna().sum())
city_hours = int(city["pm2_5"].notna().sum())
print(f"  hours with a citywide value: {city_hours:,} of {len(city):,}")
print(f"  short gaps (<= {MAX_GAP_FILL}h) filled: {gaps_filled}")
print("  hours covered per year:")
print((city["pm2_5"].notna().groupby(city.index.year).mean() * 100).round(0).to_string())


# ============================================================
# STEP 6 — VERIFICATION
# ============================================================
print("\nVERIFICATION")
for pollutant in POLLUTANTS:
    s = city[pollutant]
    max_run = int(s.groupby((s != s.shift()).cumsum()).transform("size")[s.notna()].max())
    print(f"  {pollutant}: min {s.min():.1f}  max {s.max():.1f}  longest identical run {max_run}h")
print(f"  pm2_5 ~ pm10 corr: {city['pm2_5'].corr(city['pm10']):.3f}  (expect > 0.8)")
print(f"  pm2_5 > pm10 hours: {(city['pm2_5'] > city['pm10']).sum()}")

city.dropna(subset=POLLUTANTS).round(1).to_csv(CITY_FILE)
print(f"Saved → {CITY_FILE}")


# ============================================================
# STEP 7 — FEATURE ENGINEERING
# ============================================================
# Every feature uses only hour t and earlier. Gaps stay as gaps: lags that
# reach into a missing stretch are NaN and those rows are dropped later.
df = city[POLLUTANTS].reset_index()
date = df["date"]

# No month / day-of-year inputs: they made cross-validation worse. The
# season reaches the model through the weather and crop-fire inputs, which
# also capture years that don't follow the usual calendar.
df["hour_sin"] = np.sin(2 * np.pi * date.dt.hour / 24)
df["hour_cos"] = np.cos(2 * np.pi * date.dt.hour / 24)
df["day_of_week"] = date.dt.day_of_week

for col in POLLUTANTS:
    df[f"{col}_lag1"] = df[col].shift(1)
    df[f"{col}_lag24"] = df[col].shift(24)
    df[f"{col}_rolling3"] = df[col].shift(1).rolling(window=3, min_periods=1).mean()
    df[f"{col}_rolling24"] = df[col].shift(1).rolling(window=24, min_periods=1).mean()

df["pm2_5_raw"] = df["pm2_5"]
df["pm10_raw"] = df["pm10"]

# Same 0–500 formula on single-hour readings: not the official AQI, but it
# shows the daily rhythm that the 24-hour average smooths away (dashboard).
hourly_index = np.fmax(
    df["pm2_5_raw"].apply(get_pm25_subindex), df["pm10_raw"].apply(get_pm10_subindex)
)

# ============================================================
# STEP 8 — OFFICIAL AQI + FORECAST MODEL
# ============================================================
# Official CPCB AQI: from 24-hour average PM2.5 / PM10, capped at 500.
df = add_aqi_now(df, FORECAST_HORIZON)
df["aqi_lag48"] = df["aqi_now"].shift(48)
df["aqi_lag168"] = df["aqi_now"].shift(168)  # same hour last week
aqi_history = df[["date", "aqi_now"]].assign(hourly_index=hourly_index).dropna()

if USE_WEATHER_FORECAST:
    df = add_target_window_weather(df, WEATHER_FILE, FORECAST_HORIZON)
if USE_FIRES:
    df = add_fire_features(df, FIRES_FILE)

# ------------------------------------------------------------
# FORECAST TARGET: AQI `FORECAST_HORIZON` hours AHEAD
# ------------------------------------------------------------
# Each row describes "now" (hour t); the target is the AQI at hour
# t + FORECAST_HORIZON, which is not yet known at time t.
target_col = f"aqi_t_plus_{FORECAST_HORIZON}h"
df[target_col] = df["aqi_now"].shift(-FORECAST_HORIZON)
# The same AQI's ingredients: average PM2.5 / PM10 of hours t+horizon-23 .. t+horizon.
# Part of the model forecasts these and applies the CPCB formula.
pm_target_cols = {p: f"{p}_avg_t_plus_{FORECAST_HORIZON}h" for p in POLLUTANTS}
for pollutant, column in pm_target_cols.items():
    df[column] = df[pollutant].rolling(24, min_periods=16).mean().shift(-FORECAST_HORIZON)

# The newest hour with data has no target yet: it is what we forecast live.
target_cols = [target_col, *pm_target_cols.values()]
latest_row = df[df["aqi_now"].notna()].iloc[[-1]].drop(columns=target_cols)
df = df.dropna().reset_index(drop=True)
dates = df.pop("date")
pm_targets = pd.DataFrame({p: df.pop(c) for p, c in pm_target_cols.items()})

X = df.drop(columns=[target_col])
y = df[target_col]
print(f"\nFeatures: {X.shape[1]}  |  usable hours: {len(X):,}")

# Chronological split (no shuffling) — the test set is a genuine block of
# "future" rows the model has never seen, which matters because lag/rolling
# features make neighboring rows look very similar.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)
test_dates = dates.iloc[len(X_train):]
print(f"Train: {dates.iloc[0]:%Y-%m-%d} to {dates.iloc[len(X_train) - 1]:%Y-%m-%d}  |  "
      f"test: {test_dates.iloc[0]:%Y-%m-%d} to {test_dates.iloc[-1]:%Y-%m-%d}")

model = make_model()
model.fit(X_train, y_train, pm_targets.iloc[:len(X_train)],
          sample_weight=recency_weights(dates.iloc[:len(X_train)]))

predictions = np.clip(model.predict(X_test), 0, 500)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

# Persistence baseline: "AQI in N hours will equal AQI now".
# A forecast is only useful if it beats this.
baseline_mae = mean_absolute_error(y_test, X_test["aqi_now"])
baseline_r2 = r2_score(y_test, X_test["aqi_now"])

print(f"\nForecast horizon      : {FORECAST_HORIZON} hour(s) ahead")
print(f"Weather / fires used  : {USE_WEATHER_FORECAST} / {USE_FIRES}")
print(f"Target Variable Used  : {target_col}")
print(f"Train / test rows     : {len(X_train)} / {len(X_test)}")
print(f"Model    MAE / R2     : {mae:.2f} / {r2:.3f}")
print(f"Baseline MAE / R2     : {baseline_mae:.2f} / {baseline_r2:.3f}  (AQI stays the same)")
print(f"MAE improvement       : {100 * (1 - mae / baseline_mae):.1f}% better than baseline")

# How often the forecast lands in the right CPCB category (Good, Poor, ...).
band_names = [name for _, name in AQI_BANDS]
band_index = lambda values: np.array([band_names.index(aqi_band(v)) for v in values])
actual_bands = band_index(y_test)
forecast_bands = band_index(predictions)
baseline_bands = band_index(X_test["aqi_now"])
category_accuracy = (forecast_bands == actual_bands).mean()
category_within_one = (abs(forecast_bands - actual_bands) <= 1).mean()
baseline_category_accuracy = (baseline_bands == actual_bands).mean()
print(f"Right AQI category    : {100 * category_accuracy:.1f}% of hours "
      f"(baseline {100 * baseline_category_accuracy:.1f}%), "
      f"within one category: {100 * category_within_one:.1f}%")

# Error by month of the test period (forecast month = the hour forecast, in UTC).
by_month = pd.DataFrame({
    "month": (test_dates + pd.Timedelta(hours=FORECAST_HORIZON)).dt.to_period("M").astype(str).to_numpy(),
    "model": np.abs(predictions - y_test.values),
    "no_change": np.abs(X_test["aqi_now"].values - y_test.values),
    "bias": predictions - y_test.values,
}).groupby("month").mean().round(1)
print("\nTest error by month (AQI points; bias > 0 = forecast too high):")
print(by_month.to_string())

# Which inputs matter: how much worse the test error gets when each one
# is shuffled (gradient boosting has no built-in importance scores).
perm = permutation_importance(
    model, X_test, y_test, n_repeats=5, random_state=42,
    scoring="neg_mean_absolute_error", n_jobs=-1,
)
importance_df = pd.DataFrame(
    {"Feature": X.columns, "Importance": perm.importances_mean.clip(min=0)}
)

# ------------------------------------------------------------
# SAVE A MODEL FOR LIVE FORECASTS
# ------------------------------------------------------------
# The scores above come from the 80/20 split. For live use, retrain on
# every hour we have, so the model has seen the most recent behaviour.
final_model = make_model()
final_model.fit(X, y, pm_targets, sample_weight=recency_weights(dates))
joblib.dump(
    {
        "model": final_model,
        "features": list(X.columns),
        "horizon_hours": FORECAST_HORIZON,
        "use_weather_forecast": USE_WEATHER_FORECAST,
        "use_fires": USE_FIRES,
        "recent_half_life_years": RECENT_HALF_LIFE_YEARS,
    },
    MODEL_FILE,
)
print(f"Model saved → {MODEL_FILE}")

latest_time = latest_row["date"].iloc[0]
latest_features = latest_row[list(X.columns)]
if latest_features.isna().any(axis=None):
    print("Latest forecast       : skipped (weather for the forecast window is missing)")
else:
    latest_forecast = float(np.clip(final_model.predict(latest_features)[0], 0, 500))
    target_time_ist = latest_time + pd.Timedelta(hours=FORECAST_HORIZON) + IST_OFFSET
    print(
        f"Latest forecast       : AQI {latest_forecast:.0f} ({aqi_band(latest_forecast)}) "
        f"for {target_time_ist:%Y-%m-%d %H:%M} IST"
    )

# --- Feature importance plot ---
top15 = importance_df.sort_values(by="Importance", ascending=True).tail(15)
plt.figure(figsize=(10, 8))
plt.barh(top15["Feature"], top15["Importance"], color="steelblue")
plt.xlabel("Increase in test MAE when the feature is shuffled (AQI points)")
plt.ylabel("Features")
plt.title(f"Top 15 Features ({FORECAST_HORIZON}h-ahead forecast)")
plt.tight_layout()
plt.savefig("feature_importance.png")
print("Chart successfully saved as feature_importance.png!")

# ============================================================
# Actual vs Predicted AQI
# ============================================================
plt.figure(figsize=(8, 8))
plt.scatter(
    y_test, predictions, color="steelblue", alpha=0.4,
    edgecolors="black", linewidths=0.3, s=14, label="Forecasts",
)
plt.plot([0, 500], [0, 500], color="red", linestyle="--", linewidth=2,
         label="Perfect forecast")
plt.xlim(0, 500)
plt.ylim(0, 500)
plt.xlabel(f"Actual AQI ({FORECAST_HORIZON}h later)")
plt.ylabel(f"Forecast AQI ({FORECAST_HORIZON}h ahead)")
plt.title(f"Actual vs Forecast AQI, {FORECAST_HORIZON}h ahead "
          f"({test_dates.iloc[0]:%b %Y} – {test_dates.iloc[-1]:%b %Y})")
plt.text(
    0.05, 0.95,
    f"MAE = {mae:.2f}\nR² = {r2:.3f}\nBaseline MAE = {baseline_mae:.2f}",
    transform=plt.gca().transAxes, fontsize=11, verticalalignment="top",
    bbox=dict(facecolor="white", edgecolor="gray"),
)
plt.grid(True, alpha=0.3)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=300)
print("Chart successfully saved as actual_vs_predicted.png!")


# ============================================================
# STEP 9 — DASHBOARD DATA (data.js)
# ============================================================
# Writes this run's numbers into data.js so index.html always matches it.
aqi_ist = aqi_history.assign(date=aqi_history["date"] + IST_OFFSET)
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
hourly = aqi_ist.groupby(aqi_ist["date"].dt.hour)["hourly_index"].mean()
monthly = aqi_ist.groupby(aqi_ist["date"].dt.month)["aqi_now"].mean()
daily = aqi_ist.groupby(aqi_ist["date"].dt.date)["aqi_now"].mean()
bands = aqi_ist["aqi_now"].apply(aqi_band).value_counts()

top_features = importance_df.sort_values("Importance", ascending=False).head(15)
total_importance = importance_df["Importance"].sum()
y_test_list = y_test.reset_index(drop=True)

dashboard = {
    "period_start": f"{aqi_ist['date'].min():%Y-%m-%d}",
    "period_end": f"{aqi_ist['date'].max():%Y-%m-%d}",
    "n_stations": len(sites),
    "station_readings_raw": raw_readings,
    "station_readings_clean": clean_readings,
    "removed": removed,
    "city_hours": city_hours,
    "gaps_filled": gaps_filled,
    "features_engineered": X.shape[1],
    "target": target_col,
    "horizon_hours": FORECAST_HORIZON,
    "uses_weather_forecast": USE_WEATHER_FORECAST,
    "uses_fires": USE_FIRES,
    "mae": round(mae, 2),
    "r2": round(r2, 3),
    "baseline_mae": round(baseline_mae, 2),
    "baseline_r2": round(baseline_r2, 3),
    "category_accuracy": round(float(category_accuracy), 3),
    "category_within_one": round(float(category_within_one), 3),
    "baseline_category_accuracy": round(float(baseline_category_accuracy), 3),
    "n_train": len(X_train),
    "n_test": len(X_test),
    "train_start": f"{dates.iloc[0]:%Y-%m-%d}",
    "test_start": f"{test_dates.iloc[0]:%Y-%m-%d}",
    "test_end": f"{test_dates.iloc[-1]:%Y-%m-%d}",
    "bucket_counts": {name: int(bands.get(name, 0)) for _, name in AQI_BANDS},
    "hourly_avg_aqi": {str(h): round(v, 1) for h, v in hourly.items()},
    "monthly_avg_aqi": {month_names[m - 1]: round(v, 1) for m, v in monthly.items()},
    "daily_avg_aqi": [{"date": str(d), "aqi": round(v, 1)} for d, v in daily.items()],
    # every 6th test hour keeps the dashboard scatter light
    "scatter": [
        {"actual": float(a), "predicted": round(float(p), 2)}
        for a, p in zip(y_test_list.iloc[::6], predictions[::6])
    ],
    # share of the total importance, so the dashboard can show percentages
    "feature_importance": [
        {"feature": f, "importance": round(float(i / total_importance), 4)}
        for f, i in zip(top_features["Feature"], top_features["Importance"])
    ],
}

with open("data.js", "w", encoding="utf-8") as f:
    f.write("const DATA = " + json.dumps(dashboard, ensure_ascii=False) + ";\n")
print("Dashboard data updated → data.js")

"""
Delhi AQI pipeline
1. Data cleaning / anomaly fixing
2. Feature engineering
3. AQI target construction and horizon-specific model training
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from forecast import (POLLUTANTS, WEATHER, engineer_features, forecast_inputs, issued_weather,
                      particulate_aqi, read_weather_history, save_model)

# ============================================================
# CONSTANTS
# ============================================================
MIN_FREEZE_RUN = 5
IQR_MULTIPLIER = 2.5
NIGHT_O3_THRESHOLD = 40
NIGHT_START_HOUR = 20
NIGHT_END_HOUR = 6
parser = argparse.ArgumentParser(description="Train a Delhi AQI forecast model.")
parser.add_argument("--horizon", type=int, default=1, metavar="HOURS")
weather_args = parser.add_mutually_exclusive_group()
weather_args.add_argument("--weather-history", type=Path, help="Hourly reanalysis for a perfect-weather experiment")
weather_args.add_argument("--weather-forecasts", type=Path, help="Archived forecasts with issued_at and valid_at")
args = parser.parse_args()
FORECAST_HORIZON = args.horizon
if FORECAST_HORIZON < 1:
    parser.error("--horizon must be a positive number of hours")
use_weather = bool(args.weather_history or args.weather_forecasts)
if use_weather and FORECAST_HORIZON != 24:
    parser.error("weather inputs are supported for --horizon 24")


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def fix_sensor_freeze(df, col, min_run=5):
    """Replace runs of >= min_run identical consecutive values with NaN,
    then interpolate over time.

    FIX: the previous version used `value == shift(1)` to mark rows, which
    undercounts every run's length by 1 (the first value in a frozen run
    is never "same as previous") and never replaces that first value.
    This version groups consecutive equal values directly, so a run's
    full length is measured and every member of it (including the first)
    gets replaced.
    """
    values = df[col]
    group_id = (values != values.shift(1)).cumsum()
    run_length = values.groupby(group_id).transform("size")
    mask = run_length >= min_run

    n_replaced = int(mask.sum())
    df.loc[mask, col] = np.nan

    df = df.set_index("date")
    df[col] = df[col].interpolate(method="time")
    df = df.reset_index()

    print(f"  {col}: {n_replaced} frozen values replaced via interpolation")
    return df


# ============================================================
# STEP 1 — LOAD + BASIC CHECKS
# ============================================================
df = pd.read_csv("delhi_aqi.csv")
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)
numeric_cols = df.select_dtypes(include="number").columns.tolist()

print("Shape before anomaly fixes:", df.shape)

# --- Missing values ---
if df.isnull().sum().sum() == 0:
    print("\nFix-1\n\tNo missing value")
else:
    print("Missing value: ", df.isnull().sum().sum())

# --- Duplicates ---
date_dups = df.duplicated(subset="date").sum()
if df.duplicated().sum() == 0 and date_dups == 0:
    print("\nFix-2\n\tNo duplicated row")
else:
    print(f"duplicated row: {df.duplicated().sum()}")
    print(f"duplicate timestamps: {date_dups}")

# --- Negative values ---
neg_found = False
for col in numeric_cols:
    neg = (df[col] < 0).sum()
    if neg > 0:
        neg_found = True
        print(f"{col}:{neg} negative values")
        print(df[df[col] < 0][["date", col]].head(5).to_string())
if not neg_found:
    print("\nFix-3\n\tNo negative values found.")


# ============================================================
# STEP 2 — FILL TIME GAPS
# ============================================================
full_range = pd.date_range(start=df["date"].min(), end=df["date"].max(), freq="1h")
df = df.set_index("date").reindex(full_range)  # inserts NaN rows for gaps
df.index.name = "date"
df[numeric_cols] = df[numeric_cols].interpolate(method="time")
df = df.reset_index()


# ============================================================
# STEP 3 — OUTLIER CAPPING (IQR)
# ============================================================
print("\nFix 4 — Outlier capping (IQR):")
for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    upper_fence = Q3 + 1.5 * IQR

    n_outliers = (df[col] > upper_fence).sum()
    if n_outliers > 0:
        df[col] = df[col].clip(upper=upper_fence)
        print(f"  {col}: {n_outliers} values capped at {upper_fence:.2f}")
    else:
        print(f"  {col}: no outliers above IQR fence")


# ============================================================
# STEP 4 — SENSOR FREEZE, PASS 1 (before capping)
# ============================================================
print("\nFix 5 — Sensor freeze (pass 1 — before capping):")
for col in ["no", "o3"]:
    df = fix_sensor_freeze(df, col, MIN_FREEZE_RUN)


# ============================================================
# STEP 5 — WIDER 2.5x IQR CEILING
# ============================================================
caps_25 = {}
for col in numeric_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    caps_25[col] = Q3 + IQR_MULTIPLIER * IQR

for col, new_cap in caps_25.items():
    old_cap_rows = (df[col] >= df[col].max() - 0.1).sum()  # rows at old ceiling
    print(
        f"  {col}: old cap={df[col].max():.2f} | new cap={new_cap:.2f} "
        f"| rows released from old ceiling={old_cap_rows}"
    )


# ============================================================
# STEP 6 — NIGHTTIME O3 CORRECTION
# ============================================================
print("\nFix 6 — Nighttime O3 correction:")
df = df.set_index("date")
df["hour"] = df.index.hour

night_mask = (
    (df["hour"] >= NIGHT_START_HOUR) | (df["hour"] < NIGHT_END_HOUR)
) & (df["o3"] > NIGHT_O3_THRESHOLD)

n_fixed = night_mask.sum()
df.loc[night_mask, "o3"] = np.nan
df["o3"] = df["o3"].interpolate(method="time")

night_hours = (df["hour"] >= NIGHT_START_HOUR) | (df["hour"] < NIGHT_END_HOUR)
still_high = (night_hours & (df["o3"] > NIGHT_O3_THRESHOLD)).sum()
df.loc[night_hours & (df["o3"] > NIGHT_O3_THRESHOLD), "o3"] = NIGHT_O3_THRESHOLD
df = df.drop(columns="hour").reset_index()

print(f"  {n_fixed} nighttime O3 rows corrected")
print(f"  {still_high} rows hard-capped at {NIGHT_O3_THRESHOLD} µg/m³ after interpolation")


# ============================================================
# STEP 7 — SMOOTH CAP PLATEAUS + APPLY 2.5x CEILING
# ============================================================
print("\nFix 7 — Smooth cap plateaus + apply 2.5x ceiling:")
df = df.set_index("date")

for col in numeric_cols:
    old_ceiling = df[col].max()
    new_ceiling = caps_25[col]
    at_ceiling = df[col] >= old_ceiling - 0.01
    run_id = (at_ceiling != at_ceiling.shift()).cumsum()
    plateau_count = 0

    for gid, group in df[at_ceiling].groupby(run_id[at_ceiling]):
        if len(group) >= 2:
            interior_idx = group.index[1:-1]
            if len(interior_idx) > 0:
                df.loc[interior_idx, col] = np.nan
                plateau_count += 1

    df[col] = df[col].interpolate(method="time")
    df[col] = df[col].clip(upper=new_ceiling)

    remaining_plateaus = (df[col] >= new_ceiling - 0.01).sum()
    print(
        f"  {col}: {plateau_count} plateaus smoothed | "
        f"new ceiling={new_ceiling:.2f} | rows at new ceiling={remaining_plateaus}"
    )

# --- Post-smooth freeze cleanup ---

print("\n  Post-smooth freeze cleanup:")
for col in numeric_cols:
    group_id = (df[col] != df[col].shift(1)).cumsum()
    run_length = df[col].groupby(group_id).transform("size")
    mask = run_length >= 5

    if not mask.any():
        print(f"  {col}: OK")
        continue

    n_replaced = int(mask.sum())
    df.loc[mask, col] = np.nan
    df[col] = df[col].interpolate(method="time")
    df[col] = df[col].clip(upper=caps_25[col])

    if col == "o3":
        night_mask2 = (df.index.hour >= NIGHT_START_HOUR) | (df.index.hour < NIGHT_END_HOUR)
        df.loc[night_mask2 & (df[col] > NIGHT_O3_THRESHOLD), col] = NIGHT_O3_THRESHOLD

    print(f"  {col}: {n_replaced} post-smooth frozen values re-interpolated")

df = df.reset_index()


# ============================================================
# STEP 8 — VERIFICATION
# ============================================================
print("VERIFICATION")

gaps = (df["date"].diff().dropna() > pd.Timedelta("1h")).sum()
print(f"Time gaps             : {gaps}")


df_tmp = df.set_index("date")
max_freezes = {}
for col in numeric_cols:
    series = df_tmp[col].copy()
    if col == "o3":
        night_hrs = (df_tmp.index.hour >= NIGHT_START_HOUR) | (df_tmp.index.hour < NIGHT_END_HOUR)
        series[night_hrs & (series == NIGHT_O3_THRESHOLD)] = np.nan
    group_id = (series != series.shift(1)).cumsum()
    run_lengths_per_row = series.groupby(group_id).transform("size")
    max_freezes[col] = int(run_lengths_per_row.max())

freeze_ok = all(v < 5 for v in max_freezes.values())
print(
    f"Max freeze runs       : {max(max_freezes.values())} "
    f"({'good all < 5' if freeze_ok else 'bad'})"
)

df["hour"] = df["date"].dt.hour
night_o3 = df[df["hour"].isin([0, 1, 2, 3])]["o3"]
print(
    f"Night O3 (0–3am) max  : {night_o3.max():.2f}  "
    f"({'good' if night_o3.max() <= NIGHT_O3_THRESHOLD else 'bad'})"
)
print(f"Night O3 (0–3am) mean : {night_o3.mean():.2f}")

print("Cliff edges remaining :")
for col in numeric_cols:
    cap = caps_25[col]
    at_cap = df[col] >= cap * 0.98
    next_val = df[col].shift(-1)
   
    safe_denom = df[col].replace(0, np.nan)
    big_drop = (df[col] - next_val) / safe_denom > 0.40
    cliff = (at_cap & big_drop).sum()
    tag = "good" if cliff == 0 else "bad"
    print(f"  {col}: {cliff} {tag}")

print(f"pm2_5 ~ pm10 corr     : {df['pm2_5'].corr(df['pm10']):.3f}  (expect > 0.85)")
print(f"no ~ no2 corr         : {df['no'].corr(df['no2']):.3f}  (expect > 0.5)")

df = df.drop(columns="hour")
print(f"\nFinal shape           : {df.shape}")
df[numeric_cols] = df[numeric_cols].round(2)

df.to_csv("delhi_aqi_final.csv", index=False)
print("Saved → delhi_aqi_final.csv")


# ============================================================
# STEP 9 — FEATURE ENGINEERING
# ============================================================
df = engineer_features(df)

print("\nFeature Engineering Completed Successfully")
print("Shape after Feature Engineering:", df.shape)

print("\nNew Features Added:")
print([
    "hour_sin", "hour_cos",
    "month_sin", "month_cos",
    "season_sin", "season_cos",
    "weekday_sin", "weekday_cos",
])

print("\nFirst Five Rows:")
print(df.head())

df.to_csv("delhi_aqi_feature_engineered.csv", index=False)
print("\nSaved → delhi_aqi_feature_engineered.csv")


# ============================================================
# STEP 10 — AQI TARGET + MODEL TRAINING
# ============================================================
target_col = f"aqi_t_plus_{FORECAST_HORIZON}h"
lead = pd.Timedelta(hours=FORECAST_HORIZON)
cleaned_aqi = particulate_aqi(df.set_index("date"))

# Offline interpolation can use future readings. Forecasts use raw sensor
# windows, and evaluation requires a PM observation at the target hour.
readings = pd.read_csv("delhi_aqi.csv", parse_dates=["date"]).set_index("date")
readings = readings[POLLUTANTS].sort_index().asfreq("h")
observed_pm = readings[["pm2_5", "pm10"]].notna().all(axis=1)
complete = readings.notna().all(axis=1).rolling(25).sum().eq(25)
X = forecast_inputs(readings, FORECAST_HORIZON).loc[complete]
targets = cleaned_aqi.where(observed_pm).reindex(X.index + lead)
y = pd.Series(targets.to_numpy(), index=X.index, name=target_col)
X, y = X.loc[y.notna()], y.dropna()
if args.weather_history:
    history = read_weather_history(args.weather_history)
    weather = history.reindex(X.index + lead)
    weather.index = X.index
    if weather.isna().any().any() or not X.index.isin(history.index).all():
        parser.error("weather history must cover all forecast origins and target hours")
    print("Perfect-weather experiment: target-hour reanalysis is supplied to the model.")
    X = X.join(weather)
elif args.weather_forecasts:
    weather = issued_weather(args.weather_forecasts, X.index, FORECAST_HORIZON)
    available = weather.notna().all(axis=1)
    print(f"Archived weather forecasts cover {available.sum()} / {len(X)} origins")
    X, y = X.join(weather).loc[available], y.loc[available]

if len(X) < 2:
    parser.error("too few hours with matching inputs and labels")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
# All retained training targets must precede the first test forecast.
before_test = X_train.index + lead < X_test.index[0]
X_train, y_train = X_train.loc[before_test], y_train.loc[before_test]
if X_train.empty:
    parser.error("too few training hours before the test period")

if FORECAST_HORIZON == 1:
    model = HistGradientBoostingRegressor(max_iter=300, max_leaf_nodes=15,
                                          l2_regularization=2, early_stopping=False, random_state=42)
elif FORECAST_HORIZON == 24:
    regression = make_pipeline(StandardScaler(), Nystroem(gamma=0.015, n_components=350,
                                                           random_state=42), Ridge(alpha=2))
    model = TransformedTargetRegressor(regressor=regression, func=np.log1p, inverse_func=np.expm1)
else:
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

# Persistence baseline: "AQI in N hours will equal AQI now".
# A forecast is only useful if it beats this.
current_aqi = particulate_aqi(readings.loc[X_test.index])
baseline_mae = mean_absolute_error(y_test, current_aqi)
baseline_r2 = r2_score(y_test, current_aqi)

print(f"\nForecast horizon      : {FORECAST_HORIZON} hour(s) ahead")
print(f"Target Variable Used  : {target_col}")
print(f"Train / test rows     : {len(X_train)} / {len(X_test)}")
print(f"Model    MAE / R2     : {mae:.2f} / {r2:.3f}")
print(f"Baseline MAE / R2     : {baseline_mae:.2f} / {baseline_r2:.3f}  (AQI stays the same)")
print(f"MAE improvement       : {100 * (1 - mae / baseline_mae):.1f}% better than baseline")

if use_weather:
    pollutants_only = clone(model)
    pollutants_only.fit(X_train.drop(columns=WEATHER), y_train)
    reference = pollutants_only.predict(X_test.drop(columns=WEATHER))
    print(f"Pollutant-only model on identical test hours, MAE / R2: {mean_absolute_error(y_test, reference):.2f} / {r2_score(y_test, reference):.3f}")
    if args.weather_history:
        print("Weather-model metrics above assume perfect knowledge of target-hour weather.")
        persistence = X_test.copy()
        persistence[WEATHER] = history.loc[X_test.index, WEATHER]
        estimate = model.predict(persistence)
        print(f"Persisting origin weather for 24h, MAE / R2: {mean_absolute_error(y_test, estimate):.2f} / {r2_score(y_test, estimate):.3f}")

suffix = "-perfect-weather" if args.weather_history else "-weather" if use_weather else ""
model_path = Path(f"aqi-{FORECAST_HORIZON}h{suffix}.joblib")
save_model(model_path, model, FORECAST_HORIZON)
print(f"Saved forecast model → {model_path}")

# The published dashboard and its chart captions describe the one-hour run.
if FORECAST_HORIZON != 1:
    raise SystemExit(0)

# --- Feature importance plot ---
sample = X_test.sample(n=min(1000, len(X_test)), random_state=42)
importances = permutation_importance(model, sample, y_test.loc[sample.index],
                                     scoring="neg_mean_absolute_error", n_repeats=3, random_state=42)
importance_df = pd.DataFrame({"Feature": X.columns, "Importance": importances.importances_mean})
importance_df = importance_df.nlargest(15, "Importance").sort_values("Importance")

plt.figure(figsize=(10, 8))
plt.barh(importance_df["Feature"], importance_df["Importance"], color="steelblue")
plt.xlabel("Increase in MAE after shuffling (AQI points)")
plt.ylabel("Features")
plt.title(f"Top 15 Feature Importances ({FORECAST_HORIZON}h-ahead forecast)")
plt.tight_layout()
plt.savefig("feature_importance.png")
print("Chart successfully saved as feature_importance.png!")

# ============================================================
# Actual vs Predicted AQI
# ============================================================
plt.figure(figsize=(8, 8))

# Scatter plot
plt.scatter(
    y_test,
    predictions,
    color="steelblue",
    alpha=0.7,
    edgecolors="black",
    s=45,
    label="Predictions"
)

# Perfect prediction line (y = x)
min_val = min(y_test.min(), predictions.min())
max_val = max(y_test.max(), predictions.max())

plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    color="red",
    linestyle="--",
    linewidth=2,
    label="Perfect Prediction"
)

# Same scale on both axes
plt.xlim(min_val, max_val)
plt.ylim(min_val, max_val)

# Labels and title
plt.xlabel(f"Actual AQI ({FORECAST_HORIZON}h later)")
plt.ylabel(f"Forecast AQI ({FORECAST_HORIZON}h ahead)")
plt.title(f"Actual vs Forecast AQI, {FORECAST_HORIZON}h ahead (gradient boosting)")

# Display evaluation metrics
plt.text(
    0.05,
    0.95,
    f"MAE = {mae:.2f}\nR² = {r2:.3f}\nBaseline MAE = {baseline_mae:.2f}",
    transform=plt.gca().transAxes,
    fontsize=11,
    verticalalignment="top",
    bbox=dict(facecolor="white", edgecolor="gray")
)

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig("actual_vs_predicted.png", dpi=300)

print("Chart successfully saved as actual_vs_predicted.png!")


# ============================================================
# STEP 11 — UPDATE DASHBOARD DATA (data.js)
# ============================================================
# Writes this run's model results into data.js so index.html always shows
# the numbers from the latest run. Only the model keys are replaced; the
# cleaning stats and AQI patterns already in data.js are kept as they are.
with open("data.js", encoding="utf-8") as f:
    dashboard = json.loads(re.search(r"\{.*\}", f.read(), re.S).group(0))

y_test_list = y_test.reset_index(drop=True)
dashboard.update({
    "target": target_col,
    "horizon_hours": FORECAST_HORIZON,
    "mae": round(mae, 2),
    "r2": round(r2, 3),
    "baseline_mae": round(baseline_mae, 2),
    "baseline_r2": round(baseline_r2, 3),
    "n_train": len(X_train),
    "n_test": len(X_test),
    "model_input_count": X.shape[1],
    # every 6th test hour keeps the dashboard scatter light
    "scatter": [
        {"actual": float(a), "predicted": round(float(p), 2)}
        for a, p in zip(y_test_list.iloc[::6], predictions[::6])
    ],
    "feature_importance": [
        {"feature": f, "importance": round(float(i), 4)}
        for f, i in importance_df.iloc[::-1].itertuples(index=False, name=None)
    ],
})

with open("data.js", "w", encoding="utf-8") as f:
    f.write("const DATA = " + json.dumps(dashboard, ensure_ascii=False) + ";\n")
print("Dashboard data updated → data.js")

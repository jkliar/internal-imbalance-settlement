"""Synthetic prosumer portfolio built from one PV series.

Input columns: datetime, gen_total (kWh/h), ghi, gti (W/m^2), temp_air,
temp_module (deg C). Forecasts are concurrent-weather regressions evaluated by
shuffled five-fold cross-validation, plus a (month, hour) median. They calibrate
a forecast-error profile and are not operational day-ahead forecasts.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor

WEATHER = ["ghi", "gti", "temp_air", "temp_module"]
REQUIRED = ["gen_total"] + WEATHER
MIN_GENERATION = 1.0  # kWh/h; hours at or below this are not settled


def read_pv(path):
    df = pd.read_csv(path, parse_dates=["datetime"]).set_index("datetime").sort_index()
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if df[REQUIRED].isna().any().any() or df.index.has_duplicates:
        raise ValueError("PV file contains missing values or duplicate hours")
    return df


def forecasts(df):
    f = df.copy()
    hour, month, doy = f.index.hour, f.index.month, f.index.dayofyear
    f["hour"], f["month"] = hour, month
    f["sin_h"], f["cos_h"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    f["sin_d"], f["cos_d"] = np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365)
    y = f["gen_total"].to_numpy()
    cv = KFold(5, shuffle=True, random_state=0)

    def oos(model, cols):
        return np.clip(cross_val_predict(model, f[cols].to_numpy(), y, cv=cv), 0, None)
    return [
        oos(LinearRegression(), ["ghi"]),
        oos(LinearRegression(), WEATHER + ["sin_h", "cos_h"]),
        oos(GradientBoostingRegressor(random_state=0),
            WEATHER + ["sin_h", "cos_h", "sin_d", "cos_d"]),
        oos(RandomForestRegressor(120, random_state=0, n_jobs=-1), WEATHER + ["hour", "month"]),
        oos(KNeighborsRegressor(15), WEATHER + ["sin_h", "cos_h"]),
        f.groupby(["month", "hour"])["gen_total"].transform("median").to_numpy(),
    ]


def day_ahead_forecasts(df, train=0.6):
    """Forecasts from past generation and calendar terms only, tested on later hours.

    Returns the evaluation part of df and one forecast per model. No weather
    observation of the target hour is used, and the split is chronological.
    """
    f = df.copy()
    f["lag24"], f["lag48"] = f["gen_total"].shift(24), f["gen_total"].shift(48)
    f["roll24"] = f["gen_total"].shift(24).rolling(24, min_periods=1).mean()
    hour, doy = f.index.hour, f.index.dayofyear
    f["sin_h"], f["cos_h"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    f["sin_d"], f["cos_d"] = np.sin(2 * np.pi * doy / 365), np.cos(2 * np.pi * doy / 365)
    lags, clock = ["lag24", "lag48", "roll24"], ["sin_h", "cos_h"]
    season = ["sin_d", "cos_d"]
    f = f.dropna()
    cut = int(len(f) * train)
    a, b = f.iloc[:cut], f.iloc[cut:]

    def fit(model, cols):
        model.fit(a[cols].to_numpy(), a["gen_total"].to_numpy())
        return np.clip(model.predict(b[cols].to_numpy()), 0, None)
    models = [
        b["lag24"].to_numpy(),
        fit(LinearRegression(), lags + clock),
        fit(GradientBoostingRegressor(random_state=0), lags + clock + season),
        fit(RandomForestRegressor(120, random_state=0, n_jobs=-1), lags + clock),
        fit(KNeighborsRegressor(15), lags + clock),
        0.5 * (b["lag24"] + b["lag48"]).to_numpy(),
    ]
    return b, models


def prosumer_errors(df, fc, n=10, seed=1, bias=1.0, noise=1.0):
    """Signed errors (MWh) of n prosumers in active hours at the baseline scale.

    bias and noise multiply the prosumer-specific bias and idiosyncratic noise;
    zero removes the component.
    """
    g = df["gen_total"].to_numpy()
    rng = np.random.default_rng(seed)
    spec = [(rng.uniform(-0.15, 0.15), rng.uniform(0.3, 1.2) / n) for _ in range(n)]
    rng = np.random.default_rng(seed)
    cols = []
    for i, (tau, sd) in enumerate(spec):
        eta = np.where(g > 1e-6, rng.normal(0.0, sd * noise, len(g)), 0.0)
        cols.append(g / n - np.clip(fc[i % len(fc)] / n * (1 + tau * bias) + eta, 0, None))
    on = g > MIN_GENERATION
    return pd.DataFrame(np.column_stack(cols)[on] / 1e3, index=df.index[on])

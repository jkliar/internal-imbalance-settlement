"""Generate an artificial PV file with the input format expected by the code.

The series comes from a textbook clear-sky shape and random cloudiness. No
parameter is fitted to, or derived from, measured data. Results obtained with it
only show that the code runs and do not reproduce the article.
"""
import numpy as np
import pandas as pd


def make_pv(start="2021-01-01", days=365, capacity=100.0, seed=2024):
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=24 * days, freq="h")
    doy, h = t.dayofyear.to_numpy(), t.hour.to_numpy()
    decl = np.deg2rad(23.45) * np.sin(2 * np.pi * (284 + doy) / 365)
    lat = np.deg2rad(35.0)
    elev = (np.sin(lat) * np.sin(decl)
            + np.cos(lat) * np.cos(decl) * np.cos(np.deg2rad(15 * (h - 12))))
    clear = 1000 * np.clip(elev, 0, None)
    cloud = np.empty(len(t))
    level = 0.7
    for i in range(len(t)):
        level = np.clip(0.7 + 0.85 * (level - 0.7) + rng.normal(0, 0.12), 0.1, 1.0)
        cloud[i] = level
    ghi = clear * cloud
    gti = 1.1 * ghi * np.clip(rng.normal(1, 0.04, len(t)), 0.8, 1.2)
    air = 12 - 12 * np.cos(2 * np.pi * (doy - 20) / 365) + 4 * np.sin(2 * np.pi * (h - 9) / 24)
    air = air + rng.normal(0, 1.5, len(t))
    module = air + 0.025 * gti
    gen = capacity * gti / 1000 * (1 - 0.004 * (module - 25)) * rng.normal(0.9, 0.06, len(t))
    gen = np.clip(gen, 0, None)
    values = dict(gen_total=gen, ghi=ghi, gti=gti, temp_air=air, temp_module=module)
    return pd.DataFrame({"datetime": t, **{k: np.round(v, 3) for k, v in values.items()}})


if __name__ == "__main__":
    make_pv().to_csv("data/synthetic_pv.csv", index=False)

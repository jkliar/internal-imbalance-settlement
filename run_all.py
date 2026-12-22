"""Run all experiments: python run_all.py [--pv FILE] [--errors FILE] [--quick]"""
import argparse
import time
from pathlib import Path

import pandas as pd

from settlement import Params
from settlement import experiments as X
from settlement.portfolio import forecasts, prosumer_errors, read_pv

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--pv", default="data/synthetic_pv.csv", help="hourly PV and weather file")
ap.add_argument("--errors", help="optional CSV of prosumer errors in MWh at the baseline scale")
ap.add_argument("--out", default="results")
ap.add_argument("--quick", action="store_true", help="skip the portfolio-composition runs")
a = ap.parse_args()

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
p = Params()
df = read_pv(a.pv)
fc = forecasts(df)
errors = (pd.read_csv(a.errors, index_col=0, parse_dates=True) if a.errors
          else prosumer_errors(df, fc))
e = errors.to_numpy()

jobs = {
    "regimes": lambda: X.regimes(e, p),
    "channels": lambda: X.channels(e, p),
    "decomposition": lambda: X.decomposition(e, p),
    "flexibility": lambda: X.flexibility(e, p),
    "pricing_rules": lambda: X.pricing_rules(e, p),
    "sensitivity": lambda: X.sensitivity(e, p),
    "error_scale": lambda: X.error_scale(e, p),
    "error_sources": lambda: X.error_sources(df, fc, p),
    "state_of_charge": lambda: X.state_of_charge(errors, p),
    "day_ahead": lambda: X.day_ahead(df, p),
    "misinformed_leader": lambda: X.misinformed_leader(e, p),
    "imbalance_prices": lambda: X.imbalance_prices(e, p),
    "price_caps": lambda: X.price_caps(e, p),
    "deviations": lambda: X.deviations(e, p),
}
if not a.quick:
    jobs["composition"] = lambda: X.composition(df, fc, p)
for name, job in jobs.items():
    t = time.time()
    job().to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    print(f"{name:15s} {time.time() - t:6.1f} s")

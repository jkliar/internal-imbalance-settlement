"""Experiments reported in the article. Each function returns a DataFrame."""
from dataclasses import replace

import numpy as np
import pandas as pd

from .model import Market, Params, autarky, optimise
from .portfolio import day_ahead_forecasts, prosumer_errors


def _rows(items):
    return pd.DataFrame(items)


def _both(m, r, planner=False, **label):
    return [dict(label, closure=c, **m.totals(r, c, planner)) for c in (False, True)]


def regimes(e, p):
    m = Market(e, p)
    out = {"unregulated": optimise(m), "retail-price cap": optimise(m, cap=p.pi_grid),
           "welfare-optimal": optimise(m, "W")}
    rows = []
    for name, r in out.items():
        sb, ss = m.role_slacks(r)
        rebate = np.maximum(-sb, 0).sum()
        for x in _both(m, r, planner=name == "welfare-optimal", regime=name):
            rows.append(dict(x, min_buyer_slack=sb.min(), min_seller_slack=ss.min(),
                             individual_rebates=rebate, max_residual_MWh=r["residual"].max()))
    return _rows(rows)


def channels(e, p, scales=(1, 8)):
    rows = []
    for s in scales:
        m = Market(e * s, p)
        r = optimise(m, cap=p.pi_grid)
        B, S = m.B.sum(), m.S.sum()
        rows.append(dict(scale=s, buyer_matched=r["M"].sum() / B,
                         buyer_reduction=r["reduction"].sum() / B,
                         buyer_retail=(r["QB"] - r["M"]).sum() / B,
                         seller_matched=r["M"].sum() / S, seller_storage=r["charge"].sum() / S,
                         seller_unmatched_export=r["unmatched_export"].sum() / S,
                         seller_direct_export=r["direct_export"].sum() / S,
                         fill_buyer=r["M"].sum() / r["QB"].sum(),
                         fill_seller=r["M"].sum() / r["QS"].sum()))
    return _rows(rows)


def decomposition(e, p):
    m = Market(e, p)
    r = optimise(m, cap=p.pi_grid)
    alt = np.full(m.hours, p.pi_alt)
    b0, b1 = m.charge(alt), m.charge(r["eff_s"])
    qb0 = m.buyer_orders(p.pi_grid)
    disc = lambda price: 0.5 * p.dr_slope * price ** 2 * m.B
    items = dict(
        retail_saving=(p.pi_grid * (qb0 - r["QB"] + r["M"])).sum(),
        export_revenue_change=(p.pi_alt * ((m.S - b1.sum(1) - r["M"]) - (m.S - b0.sum(1)))).sum(),
        storage_value_change=(m.charge_value(b1) - m.charge_value(b0)).sum(),
        discomfort_change=-(disc(r["eff_b"]) - disc(p.pi_grid)).sum(),
        processing_cost=-r["cost"].sum())
    items["net_gain"] = sum(items.values())
    items["matched_from_storage_kWh"] = 1e3 * (b0 - b1).sum()
    items["matched_kWh"] = 1e3 * r["M"].sum()
    return _rows([dict(item=k, value=v) for k, v in items.items()])


def flexibility(e, p):
    rows = []
    for name, q in (("full", p), ("no storage", p.without_storage()),
                    ("no demand response", p.without_dr())):
        m = Market(e, q)
        r = optimise(m, cap=q.pi_grid)
        for x in _both(m, r, case=name):
            rows.append(dict(x, W_grid=m.grid_welfare.sum()))
    a = autarky(Market(e, p))
    rows.append(dict(case="autarky", closure=False, W=a["W"], fund=a["fund"],
                     residual_kWh=a["residual_kWh"]))
    return _rows(rows)


def pricing_rules(e, p, scales=(1, 8)):
    mid, d = 0.5 * (p.pi_grid + p.pi_alt), p.price_margin
    fixed = {"pass-through": (p.pi_grid, p.pi_alt), "midpoint": (mid, mid),
             "midpoint +/- delta": (mid + d, mid - d)}
    rows = []
    for s in scales:
        m = Market(e * s, p)
        for name, pair in fixed.items():
            rows += _both(m, m.solve(*pair), scale=s, rule=name)
        for closure in (False, True):  # best time-invariant pair for welfare
            best, arg = -np.inf, None
            for lb in np.linspace(p.pi_alt, p.pi_grid, 27):
                for ls in np.linspace(p.pi_alt, lb, 41):
                    v = m.totals(m.solve(lb, ls), closure)["dW"]
                    if v > best:
                        best, arg = v, (lb, ls)
            rows.append(dict(scale=s, rule="best fixed pair", closure=closure,
                             **m.totals(m.solve(*arg), closure)))
        rows += _both(m, optimise(m, cap=p.pi_grid), scale=s, rule="hourly Stackelberg, cap")
        rows += _both(m, optimise(m, "W"), planner=True, scale=s, rule="hourly welfare-optimal")
    return _rows(rows)


def sensitivity(e, p):
    cases = {"baseline": p}
    for k in (0.0, 0.5, 2.0):
        cases[f"processing cost x{k:g}"] = replace(p, c_b=p.c_b * k, c_s=p.c_s * k)
    for k in (0.0, 0.25, 0.5, 2.0):
        cases[f"order-book coefficient x{k:g}"] = replace(p, psi=p.psi * k)
    for k in (0.25, 0.5, 2.0):
        cases[f"storage curvature x{k:g}"] = replace(p, rho_ch=p.rho_ch * k, alpha_ch=p.alpha_ch * k)
    for k in (0.75, 0.85, 0.95, 0.98):
        cases[f"net storage value {k:g} of retail"] = replace(p, theta_ch=k * p.pi_grid + p.c_ch)
    for sp in (30, 40, 50, 80, 90, 100):
        cases[f"spread {sp} USD/MWh"] = replace(p, pi_alt=p.pi_grid - sp)
    rows = []
    for name, q in cases.items():
        m = Market(e, q)
        rows += _both(m, optimise(m, cap=q.pi_grid), case=name)
    return _rows(rows)


def error_scale(e, p, scales=(1, 2, 4, 6, 8, 10)):
    rows = []
    for s in scales:
        m = Market(e * s, p)
        r = optimise(m, cap=p.pi_grid)
        rows += _both(m, r, scale=s, share_surplus=r["M"].sum() / m.S.sum(),
                      share_shortage=r["M"].sum() / m.B.sum())
    return _rows(rows)


def error_sources(df, fc, p):
    """Remove prosumer bias and idiosyncratic noise from the construction."""
    rows = []
    for name, b, k in (("bias and noise", 1, 1), ("noise only", 0, 1),
                       ("bias only", 1, 0), ("neither", 0, 0)):
        e = prosumer_errors(df, fc, bias=b, noise=k).to_numpy()
        m = Market(e, p)
        off = ~np.eye(e.shape[1], dtype=bool)
        rows += _both(m, optimise(m, cap=p.pi_grid), case=name,
                      two_sided_hours=m.hours, active_hours=len(e),
                      mean_correlation=np.corrcoef(e.T)[off].mean())
    return _rows(rows)


def composition(df, fc, p, sizes=(10, 20, 50, 100), seeds=(1, 2, 3, 4, 5),
                mults=(0.5, 1, 2), scale=8):
    rows = []
    for n in sizes:
        for seed in seeds:
            for k in mults:
                e = prosumer_errors(df, fc, n=n, seed=seed, bias=k, noise=k).to_numpy() * scale
                m = Market(e, p)
                r = optimise(m, cap=p.pi_grid, n_b=3, n_s=121)
                off = ~np.eye(n, dtype=bool)
                rows.append(dict(n=n, seed=seed, multiplier=k,
                                 mean_correlation=np.corrcoef(e.T)[off].mean(),
                                 share_surplus=r["M"].sum() / m.S.sum(),
                                 share_shortage=r["M"].sum() / m.B.sum(),
                                 share_feasible=r["M"].sum() / np.minimum(m.S, m.B).sum(),
                                 **m.totals(r)))
    return _rows(rows)


def state_of_charge(errors, p, scales=(1, 8), capacities_kWh=(5, 10, 20, None)):
    """Internal and grid-only settlement when charge accumulates within a day.

    Storage starts each day empty and a full battery cannot charge further. The two
    cases follow their own charging paths, so welfare is compared over all active
    hours. Hours with the same clock time are solved together because days are
    independent. Prices remain hourly optima and do not anticipate later hours.
    """
    rows = []
    e = errors.to_numpy()
    hour, day = errors.index.hour.to_numpy(), pd.factorize(errors.index.normalize())[0]
    for s in scales:
        for cap in capacities_kWh:
            store = {k: np.zeros((day.max() + 1, e.shape[1])) for k in ("internal", "grid")}
            welfare = dict(internal=0.0, grid=0.0)
            total = dict(UA=0.0, M_kWh=0.0, charge_kWh=0.0)
            for h in np.unique(hour):
                on = np.flatnonzero(hour == h)
                x, d = e[on] * s, day[on]
                y = np.where(x > 1e-6, x, 0.0)
                for case in ("internal", "grid"):
                    room = (np.full(x.shape, np.inf) if cap is None
                            else np.maximum(cap / 1e3 - store[case][d], 0.0))
                    limit = np.minimum(p.b_ch_max, room)
                    b = np.clip((p.storage_value - p.pi_alt) / p.storage_curvature,
                                0.0, np.minimum(limit, y))
                    w = (p.pi_alt * (y - b) + p.storage_value * b
                         - 0.5 * p.storage_curvature * b ** 2).sum(1)
                    if case == "internal":
                        m = Market(x, p, limit)
                        if m.hours:
                            r = optimise(m, cap=p.pi_grid, n_b=3)
                            b[m.active] = m.charge(r["eff_s"])
                            # buyer payoffs relative to grid-only, plus margin and sellers
                            w[m.active] = r["W"] - m.grid_buyer
                            total["UA"] += r["UA"].sum()
                            total["M_kWh"] += 1e3 * r["M"].sum()
                        total["charge_kWh"] += 1e3 * b.sum()
                    welfare[case] += w.sum()
                    store[case][d] += b
            rows.append(dict(scale=s, capacity_kWh="none" if cap is None else cap,
                             dW=welfare["internal"] - welfare["grid"], **total))
    return _rows(rows)


def day_ahead(df, p):
    """Portfolio built from chronological day-ahead forecasts."""
    b, fc = day_ahead_forecasts(df)
    rows = []
    for name, k in (("bias and noise", 1), ("neither", 0)):
        x = prosumer_errors(b, fc, bias=k, noise=k)
        e, g = x.to_numpy(), b.loc[x.index, "gen_total"].mean() / 10
        m = Market(e, p)
        off = ~np.eye(e.shape[1], dtype=bool)
        rows += _both(m, optimise(m, cap=p.pi_grid), case=name, active_hours=len(e),
                      two_sided_hours=m.hours, error_share=1e3 * np.abs(e).mean() / g,
                      mean_correlation=np.corrcoef(e.T)[off].mean(),
                      imbalance_MWh=(m.S + m.B).sum())
    return _rows(rows)


def misinformed_leader(e, p):
    """Prices optimised under wrong follower parameters, evaluated at the true ones."""
    cases = {"true parameters": p}
    for k in (0.90, 0.95, 0.98, 1.02, 1.05):
        cases[f"net storage value x{k:g}"] = replace(p, theta_ch=k * p.storage_value + p.c_ch)
    for k in (0.5, 0.8, 1.25, 2):
        cases[f"storage curvature x{k:g}"] = replace(p, rho_ch=p.rho_ch * k, alpha_ch=p.alpha_ch * k)
    true = Market(e, p)
    rows = []
    for name, q in cases.items():
        r = optimise(Market(e, q), cap=p.pi_grid)
        planned_open = r["UA"] > 0
        s = true.solve(r["lam_b"], r["lam_s"])
        gain = s["W"] - true.grid_welfare
        rows.append(dict(belief=name, dW=gain.sum(), UA=s["UA"].sum(),
                         dW_closure=gain[planned_open].sum(), UA_closure=s["UA"][planned_open].sum(),
                         M_kWh=1e3 * s["M"].sum()))
    return _rows(rows)


def imbalance_prices(e, p, markups=(0.2, 0.5, 0.7)):
    """Dual imbalance prices around the export price instead of retail and export."""
    rows = []
    for k in markups:
        q = replace(p, pi_grid=p.pi_alt * (1 + k), pi_alt=p.pi_alt * (1 - k),
                    lam_b_min=0.0)
        for anchor in ("retail", "shortage price"):
            z = q if anchor == "retail" else replace(
                q, theta_ch=p.storage_value / p.pi_grid * q.pi_grid + p.c_ch)
            m = Market(e, z)
            rows += _both(m, optimise(m, cap=z.pi_grid), markup=k, storage_anchor=anchor)
    return _rows(rows)


def price_caps(e, p):
    m = Market(e, p)
    rows = []
    for d in np.linspace(0, p.price_margin, 4):
        rows += _both(m, optimise(m, cap=p.pi_grid + d), relaxation=d)
    # dual bound on the profit attainable under horizon-level buyer participation
    r = optimise(m, "UAB")
    bound = (r["UA"] + r["UB"] - m.grid_buyer).sum()
    rows.append(dict(relaxation=np.nan, closure=False, UA=bound))
    return _rows(rows)


def net_position(e, generation_kWh, load_shapes, p, ratios=(0, 0.5, 1, 1.5, 2, 3)):
    """Matchable volume that still carries the retail-export spread when each
    prosumer is billed on its net position.

    generation_kWh: portfolio generation per hour; load_shapes: (hours, prosumers),
    each column with mean one over the hours supplied.
    """
    x = e * 1e3
    g = generation_kWh[:, None] / e.shape[1]
    pos = lambda v: np.clip(v, 0, None)
    base = np.minimum(pos(x).sum(1), pos(-x).sum(1)).sum()
    rows = []
    for k in ratios:
        z = g - k * g.mean() * load_shapes
        long = pos(pos(z) - pos(z - x)).sum(1)    # deviation sold at the export price
        short = pos(pos(-z) - pos(x - z)).sum(1)  # deviation bought at the retail price
        v = np.minimum(long, short).sum()
        rows.append(dict(load_to_pv=k, spread_bearing_kWh=v, share_of_baseline=v / base))
    return _rows(rows)


def deviations(e, p, points=2001, width=0.05):
    """Gain from one follower changing its order while internalising the fill rate."""
    m = Market(e, p)
    # one grid step below the cap: at the cap itself buyers are indifferent
    lb = p.pi_grid - 2.0
    r = optimise(m, cap=lb)
    steps = np.linspace(1 - width, 1 + width, points)
    gains = {"buyer": 0.0, "seller": 0.0}
    k = p.dr_slope
    for i in range(e.shape[1]):
        x = m.shortage[:, i]
        on = x > 0
        x, QB, QS, lam = x[on], r["QB"][on], r["QS"][on], r["lam_b"][on]
        red = k * r["eff_b"][on] * x
        others = QB - (x - red)

        def cost(l):
            q = x - l
            fill = np.minimum(1, QS / np.maximum(others + q, 1e-300))
            return (fill * lam + (1 - fill) * p.pi_grid) * q + l ** 2 / (2 * k * x)
        gains["buyer"] = max(gains["buyer"], max((cost(red) - cost(red * s)).max() for s in steps))

        y = m.surplus[:, i]
        on = (y > 0) & (r["lam_s"] >= p.pi_alt - 1e-9)
        y, QB, QS, lam = y[on], r["QB"][on], r["QS"][on], r["lam_s"][on]
        b = m.charge(r["eff_s"])[on, i]
        others = QS - (y - b)
        top = np.minimum(p.b_ch_max, y)

        def pay(c):
            q = y - c
            fill = np.minimum(1, QB / np.maximum(others + q, 1e-300))
            return (fill * lam + (1 - fill) * p.pi_alt) * q + m.charge_value(c)
        gains["seller"] = max(gains["seller"], max(
            (pay(np.clip(b + a * top, 0, top)) - pay(b)).max() for a in np.linspace(-1, 1, points)))
    return _rows([dict(role=a, max_hourly_gain_USD=g) for a, g in gains.items()])

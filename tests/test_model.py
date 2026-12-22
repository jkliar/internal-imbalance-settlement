"""Checks against calculations that do not use the closed forms in the package."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import minimize

from settlement import Market, Params, optimise
from settlement.model import autarky

P = Params()


@pytest.fixture(scope="module")
def errors():
    rng = np.random.default_rng(7)
    common = rng.normal(0, 1.2e-3, (120, 1))
    return common + rng.normal(0, 1.2e-3, (120, 6))


@pytest.fixture(scope="module", params=[1, 8])
def market(request, errors):
    return Market(errors * request.param, P)


def random_pairs(n, seed=0):
    rng = np.random.default_rng(seed)
    lb = rng.uniform(100, P.pi_grid + P.price_margin, n)
    return np.column_stack([lb, rng.uniform(86, lb)])


def test_orders_are_consistent_with_fill_rates(market):
    for lb, ls in random_pairs(60):
        r = market.solve(lb, ls)
        assert r["residual"].max() < 1e-12
        assert np.allclose(r["M"], np.minimum(r["QB"], r["QS"]))
        assert (r["phi_b"] <= 1 + 1e-12).all() and (r["phi_s"] <= 1 + 1e-12).all()


def test_energy_balance(market):
    for lb, ls in random_pairs(30, 1):
        r = market.solve(lb, ls)
        assert np.allclose(r["QB"] + r["reduction"], market.B, atol=1e-13)
        assert np.allclose(r["QS"] + r["charge"] + r["direct_export"], market.S, atol=1e-12)


def test_welfare_equals_external_flows_minus_resource_costs(market):
    for lb, ls in random_pairs(30, 2):
        r = market.solve(lb, ls)
        assert np.allclose(r["W"], market.welfare_from_flows(r), atol=1e-10)


def test_equilibrium_matches_scan_of_fixed_points(market):
    """Locate every fixed point on a fine scan of Q_S / Q_B, without the closed form."""
    for lb, ls in random_pairs(12, 3):
        r = market.solve(lb, ls)
        if ls < P.pi_alt:
            continue
        ratio = np.geomspace(1e-4, 1e4, 4001)
        gap = np.empty((len(ratio), market.hours))
        for a, x in enumerate(ratio):
            fb, fs = min(1, x), min(1, 1 / x)
            qb = market.buyer_orders(np.full(market.hours, fb * lb + (1 - fb) * P.pi_grid))
            qs = market.seller_orders(np.full(market.hours, fs * ls + (1 - fs) * P.pi_alt))
            gap[a] = qs - x * qb
        crossings = (np.sign(gap[1:]) != np.sign(gap[:-1])).sum(0)
        inside = (r["QS"] > 2e-4 * r["QB"]) & (r["QS"] < 5e3 * r["QB"])
        assert (crossings[inside] == 1).all()
        first = np.argmax(np.sign(gap[1:]) != np.sign(gap[:-1]), axis=0)
        x = r["QS"] / r["QB"]
        assert (x[inside] >= ratio[first][inside] * (1 - 1e-6)).all()
        assert (x[inside] <= ratio[first + 1][inside] * (1 + 1e-6)).all()


def test_follower_choices_match_numerical_optimisation(market):
    """Full follower problems, including discharge and residual quantities."""
    r = market.solve(150.0, 130.0)
    kb, ks = P.kappa_b_mult * P.pi_grid, P.kappa_s_mult * P.pi_alt
    opts = dict(method="SLSQP", options=dict(ftol=1e-14, maxiter=500))
    for t in range(0, market.hours, 17):
        i = int(np.argmax(market.shortage[t]))
        x = market.shortage[t, i]
        beta = P.m_red * P.pi_grid / (2 * P.dr_share * x)

        def cost(v):  # shares of the shortage: reduction, discharge, residual
            l, b, R = v * x
            return (r["eff_b"][t] * (x - l - b - R) + beta * l * l + P.theta_dis * b
                    + 0.5 * P.alpha_dis * b * b + kb * R + 0.5 * P.nu_b * R * R) / x
        s = minimize(cost, [0.1, 0.1, 0.1],
                     bounds=[(0, P.dr_share), (0, min(1, P.b_dis_max / x)), (0, 1)],
                     constraints=dict(type="ineq", fun=lambda v: 1 - v.sum()), **opts)
        assert s.x[0] == pytest.approx(P.dr_slope * r["eff_b"][t], abs=1e-4)
        assert s.x[1:].max() < 1e-4

        j = int(np.argmax(market.surplus[t]))
        y = market.surplus[t, j]

        def loss(v):
            b, R = v * y
            return -(r["eff_s"][t] * (y - b - R) + market.charge_value(b)
                     - ks * R - 0.5 * P.nu_s * R * R) / y
        s = minimize(loss, [0.1, 0.1], bounds=[(0, min(1, P.b_ch_max / y)), (0, 1)],
                     constraints=dict(type="ineq", fun=lambda v: 1 - v.sum()), **opts)
        assert s.x[0] * y == pytest.approx(market.charge(r["eff_s"])[t, j], abs=2e-4 * y)
        assert s.x[1] < 1e-4


def test_price_search_matches_dense_grid(errors):
    m = Market(errors[:40], P)
    found = optimise(m, cap=P.pi_grid)["UA"]
    dense = np.max([m.solve(P.pi_grid, ls)["UA"] for ls in np.linspace(86.4, P.pi_grid, 6000)], 0)
    assert (found >= dense - 1e-5).all()


@pytest.mark.parametrize("objective", ["UA", "W"])
def test_refinement_never_lowers_the_objective(market, objective):
    coarse = optimise(market, objective, cap=P.pi_grid, refine=0)[objective]
    fine = optimise(market, objective, cap=P.pi_grid)[objective]
    assert (fine >= coarse - 1e-12).all()


def test_cap_binds_and_buyers_keep_their_outside_option(market):
    r = optimise(market, cap=P.pi_grid)
    traded = r["M"] > 1e-9
    assert np.allclose(r["lam_b"][traded], P.pi_grid)
    assert np.allclose(r["UB"], market.grid_buyer, atol=1e-10)


def test_welfare_optimum_dominates(market):
    w = optimise(market, "W")["W"]
    for r in (optimise(market), optimise(market, cap=P.pi_grid)):
        assert (w >= r["W"] - 1e-5).all()


def test_no_trade_when_sellers_stay_out(market):
    r = market.solve(P.pi_grid, P.pi_alt - 1)
    assert (r["M"] == 0).all()
    assert np.allclose(r["W"], market.grid_welfare - r["cost"])


def test_closure_removes_only_losses(market):
    r = market.solve(P.pi_grid, P.pi_alt)
    assert market.totals(r, True)["UA"] >= max(market.totals(r)["UA"], 0)


def test_planner_closure_is_an_upper_bound(market):
    best = market.totals(optimise(market, "W"), True, planner=True)["dW"]
    for cap in (None, P.pi_grid):
        assert best >= market.totals(optimise(market, cap=cap), True)["dW"] - 1e-3


def test_ablations(market):
    m = Market(np.where(market.surplus > 0, market.surplus, -market.shortage), P.without_dr())
    assert np.allclose(m.solve(150, 130)["QB"], m.B)
    m = Market(np.where(market.surplus > 0, market.surplus, -market.shortage), P.without_storage())
    assert m.solve(150, 130)["charge"].max() == 0


def test_autarky_allocation_is_optimal():
    m = Market(np.array([[0.02, -0.03]]), P)
    a = autarky(m)
    kb, ks, x, y = P.kappa_b_mult * P.pi_grid, P.kappa_s_mult * P.pi_alt, 0.03, 0.02
    l = np.linspace(0, P.dr_share * x, 801)[:, None]
    b = np.linspace(0, P.b_dis_max, 801)[None, :]
    R = x - l - b
    ub = (P.pi_grid * x - l ** 2 / (2 * P.dr_slope * x) - P.theta_dis * b
          - .5 * P.alpha_dis * b ** 2 - kb * R - .5 * P.nu_b * R ** 2)
    c = np.linspace(0, P.b_ch_max, 20001)
    us = m.charge_value(c) - ks * (y - c) - .5 * P.nu_s * (y - c) ** 2
    assert a["UB"] == pytest.approx(ub.max(), rel=1e-4)
    assert a["US"] == pytest.approx(us.max(), rel=1e-4)


def test_invalid_input_is_rejected(errors):
    with pytest.raises(ValueError):
        Market(errors, P).solve(120, 130)
    with pytest.raises(ValueError):
        Market(errors, replace(P, theta_dis=140.0)).solve(150, 130)
    bad = errors.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        Market(bad, P)

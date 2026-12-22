"""Order--fill-rate equilibrium and aggregator pricing.

Units: energy in MWh, prices in USD/MWh, quadratic coefficients in USD/MWh^2.

For a posted pair (lam_b, lam_s) the hourly equilibrium falls into one of two
regimes, and each has one solution, so no damped iteration is needed.

  Sellers filled (phi_S = 1): Q_S follows from the posted price and Q_B is the
      positive root of a quadratic equation.
  Buyers filled (phi_B = 1): Q_B follows from the posted price and Q_S is the
      root of a strictly decreasing scalar function, found by bisection.

The first regime applies if and only if the seller orders at the posted price do
not exceed the buyer orders at the posted price.
"""
from dataclasses import dataclass, replace

import numpy as np

KRW_PER_USD = 1350.0


@dataclass(frozen=True)
class Params:
    pi_grid: float = 214_600 / KRW_PER_USD      # retail tariff
    pi_alt: float = 126_620 / KRW_PER_USD       # export price
    price_margin: float = 10_000 / KRW_PER_USD  # administrative price band
    lam_b_min: float = 100_000 / KRW_PER_USD
    c_b: float = 5_000 / KRW_PER_USD            # order-processing costs
    c_s: float = 5_000 / KRW_PER_USD
    psi: float = 30_000 / KRW_PER_USD           # order-book imbalance cost
    # storage, charging side
    theta_ch: float = 261_205 / KRW_PER_USD
    c_ch: float = 64_500 / KRW_PER_USD
    rho_ch: float = 36_694_939 / KRW_PER_USD
    alpha_ch: float = 7_433_258 / KRW_PER_USD
    b_ch_max: float = 0.00434
    # storage, discharging side
    theta_dis: float = 225_136 / KRW_PER_USD
    alpha_dis: float = 30_524_349 / KRW_PER_USD
    b_dis_max: float = 0.00369
    # demand response: limit as a share of the shortage, and discomfort steepness
    dr_share: float = 0.3
    m_red: float = 2.5
    # residual penalties
    kappa_b_mult: float = 1.5
    kappa_s_mult: float = 1.2
    nu_b: float = 2_339_050_000 / KRW_PER_USD
    nu_s: float = 18_993_000 / KRW_PER_USD

    @property
    def storage_value(self):
        return self.theta_ch - self.c_ch

    @property
    def storage_curvature(self):
        return self.rho_ch + self.alpha_ch

    @property
    def dr_slope(self):
        """Load reduction per unit of shortage and per USD/MWh."""
        return self.dr_share / (self.m_red * self.pi_grid)

    def without_storage(self):
        return replace(self, b_ch_max=0.0)

    def without_dr(self):
        return replace(self, dr_share=0.0)


THRESHOLD = 1e-6  # MWh; smaller deviations do not create a role


class Market:
    """Two-sided settlement hours of one portfolio.

    errors: array (hours, prosumers) of signed forecast errors in MWh, where a
    positive value is a surplus. One-sided hours are dropped because the internal
    market is not activated there; `active` marks the hours that are kept.
    charge_limit: optional array like errors with the feasible charge per seller.
    """

    def __init__(self, errors, params=Params(), charge_limit=None):
        errors = np.asarray(errors, dtype=float)
        if np.isnan(errors).any():
            raise ValueError("errors contain NaN")
        self.active = (errors > THRESHOLD).any(1) & (errors < -THRESHOLD).any(1)
        e = errors[self.active]
        self.p = params
        self.surplus = np.where(e > THRESHOLD, e, 0.0)
        self.shortage = np.where(e < -THRESHOLD, -e, 0.0)
        self.limit = np.minimum(
            params.b_ch_max if charge_limit is None else charge_limit[self.active], self.surplus)
        self.S = self.surplus.sum(1)
        self.B = self.shortage.sum(1)
        self.hours = len(e)
        k = params.dr_slope
        self.grid_buyer = 0.5 * k * params.pi_grid ** 2 * self.B
        b = self.charge(np.full(self.hours, params.pi_alt))
        self.grid_seller = params.pi_alt * (self.S - b.sum(1)) + self.charge_value(b).sum(1)
        self.grid_welfare = self.grid_buyer + self.grid_seller

    # -- follower best responses -------------------------------------------
    def charge(self, price):
        """Charging of each seller when a unit of surplus earns `price`."""
        p = self.p
        b = (p.storage_value - np.asarray(price)) / p.storage_curvature
        return np.clip(b[:, None], 0.0, self.limit)

    def charge_value(self, b):
        return self.p.storage_value * b - 0.5 * self.p.storage_curvature * b ** 2

    def seller_orders(self, price):
        return self.S - self.charge(price).sum(1)

    def buyer_orders(self, price):
        return self.B * (1.0 - self.p.dr_slope * np.asarray(price))

    # -- equilibrium --------------------------------------------------------
    def solve(self, lam_b, lam_s):
        """Equilibrium for posted prices (scalars or one value per hour)."""
        p = self.p
        lam_b = np.broadcast_to(np.asarray(lam_b, float), (self.hours,))
        lam_s = np.broadcast_to(np.asarray(lam_s, float), (self.hours,))
        if (lam_s > lam_b + 1e-9).any():
            raise ValueError("lam_s must not exceed lam_b")
        if max(lam_b.max(initial=0), p.pi_grid) > min(p.theta_dis, p.kappa_b_mult * p.pi_grid):
            raise ValueError("price range activates discharge or residuals, "
                             "which this closed form does not cover")
        joins = lam_s >= p.pi_alt - 1e-9
        qs_post = np.where(joins, self.seller_orders(lam_s), 0.0)
        qb_post = self.buyer_orders(lam_b)
        sellers_filled = qs_post <= qb_post

        # sellers filled: Q_B^2 - a Q_B - d = 0
        a = self.B * (1.0 - p.dr_slope * p.pi_grid)
        d = self.B * p.dr_slope * qs_post * (p.pi_grid - lam_b)
        qb_root = 0.5 * (a + np.sqrt(np.maximum(a * a + 4.0 * d, 0.0)))

        # buyers filled: Q_S = seller_orders(blended price), bisection
        qs_blend = qs_post.copy()
        h = np.flatnonzero(~sellers_filled)
        if len(h):
            top, total, qb = self.limit[h], self.S[h], qb_post[h]
            lo, hi = qb.copy(), qs_post[h].copy()
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                price = p.pi_alt + qb / mid * (lam_s[h] - p.pi_alt)
                b = np.clip(((p.storage_value - price) / p.storage_curvature)[:, None], 0.0, top)
                up = total - b.sum(1) > mid
                lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
            qs_blend[h] = 0.5 * (lo + hi)

        QB = np.where(sellers_filled, qb_root, qb_post)
        QS = np.where(sellers_filled, qs_post, qs_blend)
        M = np.minimum(QB, QS)
        phi_b = np.where(QB > 0, M / np.maximum(QB, 1e-300), 1.0)
        phi_s = np.where(QS > 0, M / np.maximum(QS, 1e-300), 1.0)
        eff_b = phi_b * lam_b + (1.0 - phi_b) * p.pi_grid
        eff_s = np.where(joins, phi_s * lam_s + (1.0 - phi_s) * p.pi_alt, p.pi_alt)
        b = self.charge(eff_s)
        residual = np.maximum(
            np.abs(QB - self.buyer_orders(eff_b)),
            np.where(joins, np.abs(QS - (self.S - b.sum(1))), 0.0))

        cost = p.c_b * QB + p.c_s * QS + 0.5 * p.psi * (QB - QS) ** 2
        UA = (lam_b - lam_s) * M - cost
        discomfort = 0.5 * p.dr_slope * eff_b ** 2 * self.B
        UB = p.pi_grid * self.B - (eff_b * QB + discomfort)
        US = eff_s * (self.S - b.sum(1)) + self.charge_value(b).sum(1)
        direct = np.where(joins, 0.0, self.S - b.sum(1))
        return dict(lam_b=lam_b.copy(), lam_s=lam_s.copy(), QB=QB, QS=QS, M=M,
                    phi_b=phi_b, phi_s=phi_s, eff_b=eff_b, eff_s=eff_s, cost=cost,
                    UA=UA, UB=UB, US=US, W=UA + UB + US, UAB=UA + UB, charge=b.sum(1),
                    reduction=self.B - QB, unmatched_export=QS - M,
                    direct_export=direct, residual=residual)

    # -- reporting ----------------------------------------------------------
    def totals(self, r, closure=False, planner=False):
        """Horizon totals. With closure, an hour settles externally if the operating
        margin (or, for a planner, the welfare gain) is not positive."""
        gain = r["W"] - self.grid_welfare if planner else r["UA"]
        o = gain > 0 if closure else np.ones(self.hours, bool)
        s = lambda k: float(r[k][o].sum())
        return dict(
            dW=float((r["W"] - self.grid_welfare)[o].sum()),
            W=float(self.grid_welfare.sum() + (r["W"] - self.grid_welfare)[o].sum()),
            UA=s("UA"),
            dUB=float((r["UB"] - self.grid_buyer)[o].sum()),
            dUS=float((r["US"] - self.grid_seller)[o].sum()),
            M_kWh=1e3 * s("M"), cost=s("cost"), open_hours=int(o.sum()),
            lam_b=float(r["lam_b"][o].mean()) if o.any() else np.nan,
            lam_s=float(r["lam_s"][o].mean()) if o.any() else np.nan)

    def welfare_from_flows(self, r):
        """Welfare from external flows and resource costs only (no transfers)."""
        p = self.p
        b = self.charge(r["eff_s"])
        disc = 0.5 * p.dr_slope * r["eff_b"] ** 2 * self.B
        return (p.pi_grid * self.B - p.pi_grid * (r["QB"] - r["M"])
                + p.pi_alt * (self.S - b.sum(1) - r["M"])
                + self.charge_value(b).sum(1) - disc - r["cost"])

    def role_slacks(self, r):
        """Per-prosumer gain over the outside option, by role."""
        p = self.p
        per_unit = np.where(self.B > 0, (r["UB"] - self.grid_buyer) / self.B, 0.0)
        buyer = (self.shortage * per_unit[:, None]).sum(0)

        def pay(price):
            b = self.charge(price)
            return price[:, None] * (self.surplus - b) + self.charge_value(b)
        seller = (pay(r["eff_s"]) - pay(np.full(self.hours, p.pi_alt))).sum(0)
        return buyer, seller


def optimise(market, objective="UA", cap=None, n_b=9, n_s=241, refine=6, cap_node=True):
    """Hourly leader optimum over (lam_b, lam_s).

    Enumeration on an n_b x n_s grid followed by `refine` rounds of local
    enumeration around the incumbent of each hour. The payoff has a kink at every
    price at which one more seller starts to order, so the seller grid is dense.
    cap: upper limit on lam_b. n_b=41, n_s=41, refine=0, cap_node=False gives a
    fixed 41 x 41 grid on which the cap is not a node.
    """
    p = market.p
    top = p.pi_grid + p.price_margin
    ub = top if cap is None else min(cap, top)
    gb = np.linspace(p.lam_b_min, ub if cap_node else top, n_b)
    gb = gb[gb <= ub + 1e-9]
    lo_s = p.pi_alt - p.price_margin
    gs = np.linspace(lo_s, top, n_s)
    best = None

    def consider(lb, ls):
        nonlocal best
        r = market.solve(lb, ls)
        if best is None:
            best = r
            return
        better = r[objective] > best[objective] + 1e-13
        for key in best:
            best[key] = np.where(better, r[key], best[key])

    for lb in gb[::-1]:
        for ls in gs[gs <= lb + 1e-9]:
            consider(lb, ls)
    step_b, step_s = gb[1] - gb[0], gs[1] - gs[0]
    for _ in range(refine):
        cb, cs = best["lam_b"].copy(), best["lam_s"].copy()
        for i in np.linspace(-1, 1, 5):
            lb = np.clip(cb + i * step_b, p.lam_b_min, ub)
            for j in np.linspace(-1, 1, 9):
                consider(lb, np.minimum(np.clip(cs + j * step_s, lo_s, top), lb))
        step_b, step_s = step_b / 2, step_s / 3
    return best


def autarky(market):
    """Each prosumer absorbs its own deviation; penalties go to the neutral fund."""
    p = market.p
    kb, ks = p.kappa_b_mult * p.pi_grid, p.kappa_s_mult * p.pi_alt
    x = market.shortage
    k = p.dr_slope
    lo, hi = np.zeros_like(x), np.full_like(x, kb + p.nu_b * x.max() + 1.0)

    def alloc(mu):
        return (np.minimum(k * mu, p.dr_share) * x,
                np.clip((mu - p.theta_dis) / p.alpha_dis, 0, p.b_dis_max),
                np.maximum(mu - kb, 0) / p.nu_b)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        over = sum(alloc(mid)) > x
        lo, hi = np.where(over, lo, mid), np.where(over, mid, hi)
    red, dis, _ = alloc(0.5 * (lo + hi))
    red, dis = np.minimum(red, x), np.minimum(dis, x)
    rb = np.maximum(x - red - dis, 0.0)
    disc = np.divide(red ** 2, 2 * k * x, out=np.zeros_like(x), where=(x > 0) & (k > 0))
    UB = (p.pi_grid * x - disc - p.theta_dis * dis - 0.5 * p.alpha_dis * dis ** 2
          - kb * rb - 0.5 * p.nu_b * rb ** 2).sum()
    # charging against the residual penalty
    y = market.surplus
    b = np.clip((p.storage_value + ks + p.nu_s * y) / (p.storage_curvature + p.nu_s),
                0, np.minimum(p.b_ch_max, y))
    rs = y - b
    US = (market.charge_value(b) - ks * rs - 0.5 * p.nu_s * rs ** 2).sum()
    fund = kb * rb.sum() + ks * rs.sum()
    return dict(W=UB + US + fund, UB=UB, US=US, fund=fund,
                residual_kWh=1e3 * (rb.sum() + rs.sum()))

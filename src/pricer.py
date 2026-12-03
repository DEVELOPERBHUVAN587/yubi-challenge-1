from __future__ import annotations

from datetime import date
import numpy as np

from src.curve import discount_factor
from src.daycount import year_fraction
from src.kernels import (
    analytics_from_yield_jit,
    price_batch_jit,
    price_from_yield_jit,
    solve_ytm_jit,
)
from src.models import BondTermSheet, DayCountConvention, PricingResult, YieldCurve
from src.schedule import generate_cash_flow_schedule


class BondPricingEngine:
    """Deterministic institutional fixed-income pricing and risk engine."""

    def __init__(self, holidays: frozenset[date] = frozenset()) -> None:
        self.holidays = holidays

    def _prepare_bond_arrays(
        self,
        bond: BondTermSheet,
        curve: YieldCurve,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        future_flows, accrued, first_w = generate_cash_flow_schedule(bond, self.holidays)
        m = len(future_flows)
        cfs = np.empty(m, dtype=np.float64)
        taus = np.empty(m, dtype=np.float64)
        dfs = np.empty(m, dtype=np.float64)

        for i, cf in enumerate(future_flows):
            cfs[i] = cf.total_cash_flow
            t_act = year_fraction(bond.settlement_date, cf.payment_date, DayCountConvention.ACT_365F)
            dfs[i] = discount_factor(curve, t_act, bond.credit_spread)
            if bond.frequency == 0:
                taus[i] = year_fraction(bond.settlement_date, cf.payment_date, bond.day_count)
            else:
                taus[i] = first_w + float(i)

        return cfs, taus, dfs, accrued

    def price_bond(
        self,
        bond: BondTermSheet,
        curve: YieldCurve,
        market_clean_price: float | None = None,
    ) -> PricingResult:
        """Price a single bond from either a benchmark yield curve or an observed clean price."""
        cfs, taus, dfs, accrued = self._prepare_bond_arrays(bond, curve)

        if market_clean_price is not None:
            clean_price = float(market_clean_price)
            dirty_price = clean_price + accrued
        else:
            dirty_price = float(np.dot(cfs, dfs))
            clean_price = dirty_price - accrued

        ytm = float(solve_ytm_jit(dirty_price, cfs, taus, bond.frequency, 0.06))
        _, mac_dur, mod_dur, convexity, dv01 = analytics_from_yield_jit(
            cfs, taus, bond.frequency, ytm
        )

        eta = bond.demand_elasticity_param
        point_elasticity = -eta
        demand_qty = bond.base_demand_units * ((max(clean_price, 1e-6) / bond.reference_price) ** (-eta))

        dy = 0.0010
        p_up = float(price_from_yield_jit(cfs, taus, bond.frequency, ytm + dy)) - accrued
        p_dn = float(price_from_yield_jit(cfs, taus, bond.frequency, ytm - dy)) - accrued
        q_up = bond.base_demand_units * ((max(p_up, 1e-6) / bond.reference_price) ** (-eta))
        q_dn = bond.base_demand_units * ((max(p_dn, 1e-6) / bond.reference_price) ** (-eta))

        dq_pct = (q_up - q_dn) / (0.5 * (q_up + q_dn))
        dp_pct = (p_up - p_dn) / (0.5 * (p_up + p_dn))
        arc_elasticity = dq_pct / dp_pct if abs(dp_pct) > 1e-15 else point_elasticity
        yield_elasticity_of_price = -float(mod_dur) * ytm

        return PricingResult(
            bond_id=bond.bond_id,
            clean_price=clean_price,
            accrued_interest=accrued,
            dirty_price=dirty_price,
            ytm=ytm,
            macaulay_duration=float(mac_dur),
            modified_duration=float(mod_dur),
            convexity=float(convexity),
            dv01=float(dv01),
            price_elasticity_of_demand=point_elasticity,
            arc_price_elasticity_of_demand=float(arc_elasticity),
            yield_elasticity_of_price=yield_elasticity_of_price,
            demand_quantity=float(demand_qty),
        )

    def price_portfolio_batch(
        self,
        bonds: list[BondTermSheet],
        curve: YieldCurve,
    ) -> np.ndarray:
        """Vectorized batch pricing returning an (N, 9) float64 analytics matrix."""
        n = len(bonds)
        prepared = [self._prepare_bond_arrays(b, curve) for b in bonds]
        max_cf = max(item[0].shape[0] for item in prepared)

        cf_matrix = np.zeros((n, max_cf), dtype=np.float64)
        tau_matrix = np.zeros((n, max_cf), dtype=np.float64)
        df_matrix = np.zeros((n, max_cf), dtype=np.float64)
        counts = np.empty(n, dtype=np.int64)
        freqs = np.empty(n, dtype=np.int64)
        accrued = np.empty(n, dtype=np.float64)
        q0 = np.empty(n, dtype=np.float64)
        p0 = np.empty(n, dtype=np.float64)
        eta = np.empty(n, dtype=np.float64)

        for idx, (bond, (cfs, taus, dfs, acc)) in enumerate(zip(bonds, prepared)):
            m = cfs.shape[0]
            cf_matrix[idx, :m] = cfs
            tau_matrix[idx, :m] = taus
            df_matrix[idx, :m] = dfs
            counts[idx] = m
            freqs[idx] = bond.frequency
            accrued[idx] = acc
            q0[idx] = bond.base_demand_units
            p0[idx] = bond.reference_price
            eta[idx] = bond.demand_elasticity_param

        return price_batch_jit(
            cf_matrix, tau_matrix, df_matrix, counts, freqs, accrued, q0, p0, eta
        )

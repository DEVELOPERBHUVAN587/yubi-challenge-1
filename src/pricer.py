from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta
import math
import numpy as np

from src.curve import discount_factor
from src.daycount import year_fraction
from src.kernels import (
    analytics_from_yield_jit,
    effective_duration_convexity_jit,
    price_batch_csr_parallel_jit,
    price_batch_csr_serial_jit,
    price_from_yield_jit,
    price_from_z_spread_jit,
    solve_ytm_jit,
    solve_z_spread_jit,
)
from src.models import (
    AuctionClearingReport,
    CarryRollDownReport,
    BondTermSheet,
    DayCountConvention,
    DemandBid,
    DemandElasticityReport,
    PricingResult,
    YieldCurve,
)
from src.schedule import generate_cash_flow_schedule

_T_CRIT_95: tuple[float, ...] = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)


def _clean_zero(val: float, tol: float = 1e-14) -> float:
    return 0.0 if abs(val) < tol else float(val) + 0.0


def _student_t_95(dof: int) -> float:
    if dof <= 0:
        return 1.96
    if dof <= len(_T_CRIT_95):
        return _T_CRIT_95[dof - 1]
    return 1.96


class BondPricingEngine:
    """Deterministic institutional fixed-income pricing and risk engine."""

    def __init__(self, holidays: frozenset[date] = frozenset()) -> None:
        self.holidays = holidays

    def _prepare_bond_arrays(
        self,
        bond: BondTermSheet,
        curve: YieldCurve,
        use_decimal: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        future_flows, accrued, first_w = generate_cash_flow_schedule(
            bond, self.holidays, use_decimal=use_decimal
        )
        m = len(future_flows)
        cfs = np.empty(m, dtype=np.float64)
        taus = np.empty(m, dtype=np.float64)
        t_years = np.empty(m, dtype=np.float64)
        rf_dfs = np.empty(m, dtype=np.float64)

        for i, cf in enumerate(future_flows):
            cfs[i] = cf.total_cash_flow
            t_act = year_fraction(bond.settlement_date, cf.payment_date, DayCountConvention.ACT_365F)
            t_years[i] = t_act
            rf_dfs[i] = discount_factor(curve, t_act, 0.0)
            if bond.frequency == 0:
                taus[i] = year_fraction(bond.settlement_date, cf.payment_date, bond.day_count)
            else:
                taus[i] = first_w + float(i)

        return cfs, taus, t_years, rf_dfs, accrued

    def _compute_yield_to_worst(
        self,
        bond: BondTermSheet,
        dirty_price: float,
        ytm: float,
    ) -> float:
        if not bond.call_schedule:
            return ytm

        worst = ytm
        for call_dt, call_px in bond.call_schedule:
            if call_dt <= bond.settlement_date or call_dt >= bond.maturity_date:
                continue
            call_bond = BondTermSheet(
                bond_id=bond.bond_id,
                face_value=call_px,
                coupon_rate=bond.coupon_rate,
                issue_date=bond.issue_date,
                maturity_date=call_dt,
                settlement_date=bond.settlement_date,
                frequency=bond.frequency,
                day_count=bond.day_count,
                bdc=bond.bdc,
                stub_type=bond.stub_type,
                step_up_schedule=bond.step_up_schedule,
                ex_interest_days=bond.ex_interest_days,
            )
            flows, _, first_w = generate_cash_flow_schedule(call_bond, self.holidays, use_decimal=False)
            if not flows:
                continue
            m = len(flows)
            cfs = np.array([cf.total_cash_flow for cf in flows], dtype=np.float64)
            if bond.frequency == 0:
                taus = np.array(
                    [year_fraction(bond.settlement_date, cf.payment_date, bond.day_count) for cf in flows],
                    dtype=np.float64,
                )
            else:
                taus = np.array([first_w + float(i) for i in range(m)], dtype=np.float64)
            ytc = float(solve_ytm_jit(dirty_price, cfs, taus, bond.frequency, ytm))
            if ytc < worst:
                worst = ytc
        return worst

    def price_bond(
        self,
        bond: BondTermSheet,
        curve: YieldCurve,
        market_clean_price: float | None = None,
    ) -> PricingResult:
        """Price a single bond from either a benchmark yield curve or an observed clean price."""
        cfs, taus, t_years, rf_dfs, accrued = self._prepare_bond_arrays(bond, curve, use_decimal=True)

        if market_clean_price is not None:
            clean_price = float(market_clean_price)
            dirty_price = clean_price + accrued
            z_spread = float(solve_z_spread_jit(dirty_price, cfs, t_years, rf_dfs, bond.credit_spread))
        else:
            dirty_price = float(price_from_z_spread_jit(cfs, t_years, rf_dfs, bond.credit_spread))
            clean_price = dirty_price - accrued
            z_spread = float(bond.credit_spread)

        ytm = float(solve_ytm_jit(dirty_price, cfs, taus, bond.frequency, 0.06))
        ytw = self._compute_yield_to_worst(bond, dirty_price, ytm)
        _, mac_dur, mod_dur, convexity, dv01 = analytics_from_yield_jit(
            cfs, taus, bond.frequency, ytm
        )
        eff_dur, eff_conv = effective_duration_convexity_jit(cfs, t_years, rf_dfs, z_spread, 1.0)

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
            accrued_interest=_clean_zero(accrued),
            dirty_price=dirty_price,
            ytm=_clean_zero(ytm),
            z_spread=_clean_zero(z_spread),
            macaulay_duration=float(mac_dur),
            modified_duration=float(mod_dur),
            effective_duration=float(eff_dur),
            convexity=float(convexity),
            effective_convexity=float(eff_conv),
            dv01=float(dv01),
            price_elasticity_of_demand=point_elasticity,
            arc_price_elasticity_of_demand=float(arc_elasticity),
            yield_elasticity_of_price=yield_elasticity_of_price,
            demand_quantity=float(demand_qty),
            yield_to_worst=_clean_zero(ytw),
            g_spread=_clean_zero(ytm - (-math.log(max(float(rf_dfs[-1]), 1e-12)) / max(float(t_years[-1]), 1e-4))),
        )

    def compute_key_rate_durations(
        self,
        bond: BondTermSheet,
        curve: YieldCurve,
        bump_bp: float = 1.0,
    ) -> dict[str, float]:
        """Compute partial effective durations at each benchmark spot-curve tenor node."""
        cfs, _, t_years, rf_dfs, _ = self._prepare_bond_arrays(bond, curve, use_decimal=True)
        p0 = float(price_from_z_spread_jit(cfs, t_years, rf_dfs, bond.credit_spread))
        if p0 <= 1e-15:
            return {f"{t:g}Y": 0.0 for t in curve.tenors}

        dr = bump_bp * 1e-4
        krds: dict[str, float] = {}
        base_rates = list(curve.spot_rates)

        for idx, tenor in enumerate(curve.tenors):
            up_rates = list(base_rates)
            dn_rates = list(base_rates)
            up_rates[idx] += dr
            dn_rates[idx] -= dr
            up_curve = YieldCurve(curve.tenors, tuple(up_rates))
            dn_curve = YieldCurve(curve.tenors, tuple(dn_rates))

            up_dfs = np.array([discount_factor(up_curve, float(t), 0.0) for t in t_years], dtype=np.float64)
            dn_dfs = np.array([discount_factor(dn_curve, float(t), 0.0) for t in t_years], dtype=np.float64)

            p_up = float(price_from_z_spread_jit(cfs, t_years, up_dfs, bond.credit_spread))
            p_dn = float(price_from_z_spread_jit(cfs, t_years, dn_dfs, bond.credit_spread))
            krds[f"{tenor:g}Y"] = (p_dn - p_up) / (2.0 * p0 * dr)

        return krds

    def calibrate_demand_curve(
        self,
        bids: list[DemandBid],
        issue_size: float,
    ) -> DemandElasticityReport:
        """
        Calibrate isoelastic log-log demand curve ln(Q) = a + b * ln(P) via OLS,
        compute 95% Student-t confidence interval for b, and solve for issue clearing price.
        """
        if issue_size <= 0.0:
            raise ValueError("issue_size must be strictly positive.")
        if len(bids) < 2:
            raise ValueError("At least 2 DemandBid observations are required.")

        prices = np.array([b.price for b in bids], dtype=np.float64)
        quantities = np.array([b.quantity for b in bids], dtype=np.float64)
        ln_p = np.log(prices)
        ln_q = np.log(quantities)

        mean_p = float(np.mean(ln_p))
        mean_q = float(np.mean(ln_q))
        dp = ln_p - mean_p
        dq = ln_q - mean_q
        sxx = float(np.dot(dp, dp))
        if sxx <= 1e-18:
            raise ValueError("DemandBid prices must have non-zero variance.")

        b_hat = float(np.dot(dp, dq) / sxx)
        if abs(b_hat) <= 1e-12:
            raise ValueError("Estimated demand elasticity is zero; clearing price is undefined.")

        a_hat = mean_q - b_hat * mean_p
        residuals = ln_q - (a_hat + b_hat * ln_p)
        sse = float(np.dot(residuals, residuals))
        sst = float(np.dot(dq, dq))
        r_squared = 1.0 - (sse / sst) if sst > 1e-18 else 1.0

        dof = max(len(bids) - 2, 1)
        std_err = math.sqrt((sse / dof) / sxx) if len(bids) > 2 else 0.0
        t_crit = _student_t_95(dof)
        ci_low = b_hat - t_crit * std_err
        ci_high = b_hat + t_crit * std_err

        clearing_price = math.exp((math.log(issue_size) - a_hat) / b_hat)
        predicted_at_par = math.exp(a_hat + b_hat * math.log(100.0))

        return DemandElasticityReport(
            intercept_a=a_hat,
            elasticity_b=b_hat,
            r_squared=r_squared,
            issue_size=float(issue_size),
            clearing_price=clearing_price,
            predicted_demand_at_par=predicted_at_par,
            std_error=std_err,
            ci_95_low=ci_low,
            ci_95_high=ci_high,
        )

    def clear_order_book(
        self,
        bids: list[DemandBid],
        issue_size: float,
    ) -> AuctionClearingReport:
        """
        Clear a discrete primary-issuance / EBP Dutch auction order book descending by price,
        computing pro-rata marginal fill ratio, bid-to-cover, and local arc elasticity.
        """
        if issue_size <= 0.0:
            raise ValueError("issue_size must be strictly positive.")
        if not bids:
            raise ValueError("Order book must contain at least one DemandBid.")

        sorted_bids = sorted(bids, key=lambda b: b.price, reverse=True)
        total_demand = sum(b.quantity for b in sorted_bids)
        bid_to_cover = total_demand / issue_size

        levels: list[tuple[float, float]] = []
        for b in sorted_bids:
            if levels and math.isclose(levels[-1][0], b.price, rel_tol=0.0, abs_tol=1e-12):
                levels[-1] = (levels[-1][0], levels[-1][1] + b.quantity)
            else:
                levels.append((b.price, b.quantity))

        cum_qty = 0.0
        clearing_price = levels[-1][0]
        marginal_ratio = 1.0
        clearing_idx = len(levels) - 1

        for idx, (px, qty) in enumerate(levels):
            if cum_qty + qty >= issue_size:
                clearing_price = px
                clearing_idx = idx
                remaining = issue_size - cum_qty
                marginal_ratio = remaining / qty
                break
            cum_qty += qty

        if len(levels) >= 2:
            i0 = max(0, clearing_idx - 1)
            i1 = min(len(levels) - 1, i0 + 1)
            p_hi = levels[i0][0]
            p_lo = levels[i1][0]
            q_at_hi = sum(q for p, q in levels if p >= p_hi)
            q_at_lo = sum(q for p, q in levels if p >= p_lo)
            dp_pct = (p_hi - p_lo) / (0.5 * (p_hi + p_lo))
            dq_pct = (q_at_hi - q_at_lo) / (0.5 * (q_at_hi + q_at_lo))
            arc_elast = dq_pct / dp_pct if abs(dp_pct) > 1e-15 else 0.0
        else:
            arc_elast = 0.0

        return AuctionClearingReport(
            clearing_price=clearing_price,
            total_demand=total_demand,
            issue_size=float(issue_size),
            bid_to_cover=bid_to_cover,
            marginal_allocation_ratio=marginal_ratio,
            local_arc_elasticity=arc_elast,
        )

    def price_portfolio_batch(
        self,
        bonds: list[BondTermSheet],
        curve: YieldCurve,
        parallel: bool = False,
    ) -> np.ndarray:
        """Zero-padding CSR batch pricing returning an (N, 12) float64 analytics matrix."""
        n = len(bonds)
        if n == 0:
            return np.empty((0, 12), dtype=np.float64)

        prepared = [self._prepare_bond_arrays(b, curve, use_decimal=False) for b in bonds]
        offsets = np.empty(n + 1, dtype=np.int64)
        offsets[0] = 0
        for idx, item in enumerate(prepared):
            offsets[idx + 1] = offsets[idx] + item[0].shape[0]

        total_flows = int(offsets[n])
        cfs_flat = np.empty(total_flows, dtype=np.float64)
        taus_flat = np.empty(total_flows, dtype=np.float64)
        ts_flat = np.empty(total_flows, dtype=np.float64)
        rf_dfs_flat = np.empty(total_flows, dtype=np.float64)

        spreads = np.empty(n, dtype=np.float64)
        freqs = np.empty(n, dtype=np.int64)
        accrued = np.empty(n, dtype=np.float64)
        q0 = np.empty(n, dtype=np.float64)
        p0 = np.empty(n, dtype=np.float64)
        eta = np.empty(n, dtype=np.float64)

        for idx, (bond, (cfs, taus, ts, rf_dfs, acc)) in enumerate(zip(bonds, prepared)):
            s, e = int(offsets[idx]), int(offsets[idx + 1])
            cfs_flat[s:e] = cfs
            taus_flat[s:e] = taus
            ts_flat[s:e] = ts
            rf_dfs_flat[s:e] = rf_dfs
            spreads[idx] = bond.credit_spread
            freqs[idx] = bond.frequency
            accrued[idx] = acc
            q0[idx] = bond.base_demand_units
            p0[idx] = bond.reference_price
            eta[idx] = bond.demand_elasticity_param

        kernel = price_batch_csr_parallel_jit if parallel else price_batch_csr_serial_jit
        return kernel(
            offsets, cfs_flat, taus_flat, ts_flat, rf_dfs_flat, spreads, freqs, accrued, q0, p0, eta
        )



    def compute_carry_and_rolldown(
        self,
        bond: BondTermSheet,
        curve: YieldCurve,
        horizon_days: int = 90,
        market_clean_price: float | None = None,
    ) -> CarryRollDownReport:
        """Decompose horizon P&L into coupon income, pull-to-par carry, and curve roll-down."""
        if horizon_days <= 0:
            raise ValueError("horizon_days must be positive.")

        base_res = self.price_bond(bond, curve, market_clean_price=market_clean_price)
        max_days = (bond.maturity_date - bond.settlement_date).days - 1
        if max_days < 1:
            raise ValueError("Bond matures too soon for horizon carry analysis.")
        eff_days = min(horizon_days, max_days)
        horizon_dt = bond.settlement_date + timedelta(days=eff_days)

        all_flows, _, _ = generate_cash_flow_schedule(bond, self.holidays, use_decimal=True)
        coupon_income = sum(
            cf.coupon_amount for cf in all_flows
            if bond.settlement_date < cf.payment_date <= horizon_dt
        )

        horizon_bond = replace(
            bond,
            settlement_date=horizon_dt,
            credit_spread=base_res.z_spread,
        )
        cfs_h, taus_h, _, _, _ = self._prepare_bond_arrays(horizon_bond, curve, use_decimal=True)
        p_unchanged_yield = float(
            price_from_yield_jit(cfs_h, taus_h, horizon_bond.frequency, base_res.ytm)
        )
        rolled_res = self.price_bond(horizon_bond, curve)
        p_rolled_curve = rolled_res.dirty_price

        total_carry = (p_unchanged_yield + coupon_income) - base_res.dirty_price
        pull_to_par = total_carry - coupon_income
        roll_down = p_rolled_curve - p_unchanged_yield
        total_pnl = total_carry + roll_down
        ann_bps = (total_pnl / base_res.dirty_price) * (365.0 / float(eff_days)) * 10000.0

        return CarryRollDownReport(
            bond_id=bond.bond_id,
            horizon_days=eff_days,
            initial_dirty_price=base_res.dirty_price,
            horizon_dirty_price_unchanged_yield=p_unchanged_yield,
            horizon_dirty_price_rolled_curve=p_rolled_curve,
            coupon_income=_clean_zero(coupon_income),
            pull_to_par_carry=_clean_zero(pull_to_par),
            total_carry=_clean_zero(total_carry),
            roll_down_pnl=_clean_zero(roll_down),
            total_expected_pnl=_clean_zero(total_pnl),
            annualized_carry_and_roll_bps=_clean_zero(ann_bps),
        )



    def optimize_offering_price(
        self,
        bids: Sequence[DemandBid],
        min_price: float,
        max_price: float,
        modified_duration: float = 5.0,
    ) -> dict[str, float]:
        """Compute revenue-maximizing offering price in [min_price, max_price] and demand % move per 1bp yield."""
        if max_price < min_price or min_price <= 0.0:
            raise ValueError("Require 0 < min_price <= max_price.")
        rep = self.calibrate_demand_curve(bids, min(b.quantity for b in bids))
        b = rep.elasticity_b
        opt_price = max_price if b >= -1.0 else min_price
        opt_qty = math.exp(rep.intercept_a + b * math.log(opt_price))
        demand_pct_per_bp = -b * modified_duration * 1e-4 * 100.0
        return {
            "elasticity_b": b,
            "optimal_offering_price": opt_price,
            "expected_demand_at_optimal": opt_qty,
            "max_expected_proceeds": opt_price * opt_qty,
            "demand_pct_change_per_bp_yield": demand_pct_per_bp,
        }

from __future__ import annotations

from datetime import date
import math
from hypothesis import given, settings, strategies as st

from src.daycount import year_fraction
from src.kernels import price_from_yield_jit
from src.models import (
    BondTermSheet,
    BusinessDayConvention,
    DayCountConvention,
    YieldCurve,
)
from src.pricer import BondPricingEngine
from src.schedule import adjust_business_day, generate_cash_flow_schedule

CURVE = YieldCurve(
    tenors=(0.5, 1.0, 2.0, 5.0, 10.0, 30.0),
    spot_rates=(0.060, 0.062, 0.065, 0.070, 0.073, 0.075),
)


def test_dirty_clean_accrued_identity() -> None:
    engine = BondPricingEngine()
    bond = BondTermSheet(
        bond_id="INV-01",
        face_value=100.0,
        coupon_rate=0.075,
        issue_date=date(2024, 3, 15),
        maturity_date=date(2030, 3, 15),
        settlement_date=date(2026, 6, 10),
        frequency=2,
        day_count=DayCountConvention.THIRTY_360_US,
    )
    res = engine.price_bond(bond, CURVE)
    assert math.isclose(res.dirty_price, res.clean_price + res.accrued_interest, abs_tol=1e-12)


def test_par_bond_identity_on_coupon_date() -> None:
    engine = BondPricingEngine()
    coupon = 0.0725
    flat_r = 2.0 * math.log(1.0 + coupon / 2.0)
    flat_curve = YieldCurve(tenors=(1.0, 5.0, 10.0), spot_rates=(flat_r, flat_r, flat_r))

    bond = BondTermSheet(
        bond_id="PAR-01",
        face_value=100.0,
        coupon_rate=coupon,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        settlement_date=date(2026, 1, 15),
        frequency=2,
        day_count=DayCountConvention.THIRTY_360_US,
        bdc=BusinessDayConvention.UNADJUSTED,
    )
    # 1. Pricing at par (clean_price = 100.0) on a coupon date yields YTM == coupon_rate
    par_res = engine.price_bond(bond, flat_curve, market_clean_price=100.0)
    assert math.isclose(par_res.accrued_interest, 0.0, abs_tol=1e-13)
    assert math.isclose(par_res.dirty_price, 100.0, abs_tol=1e-13)
    assert math.isclose(par_res.ytm, coupon, abs_tol=1e-12)

    # 2. Curve discounting with ACT/365F tenors tracks par within the 30/360 vs ACT/365F basis
    curve_res = engine.price_bond(bond, flat_curve)
    assert math.isclose(curve_res.clean_price, 100.0, abs_tol=0.02)


def test_ytm_round_trip_and_negative_yield_convergence() -> None:
    engine = BondPricingEngine()
    bond = BondTermSheet(
        bond_id="NEG-YTM-01",
        face_value=100.0,
        coupon_rate=0.04,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
        settlement_date=date(2026, 7, 1),
        frequency=2,
        day_count=DayCountConvention.ACT_365F,
    )
    res = engine.price_bond(bond, CURVE, market_clean_price=118.50)
    assert res.ytm < 0.0
    cfs, taus, _, _ = engine._prepare_bond_arrays(bond, CURVE)
    recomputed_dirty = float(price_from_yield_jit(cfs, taus, bond.frequency, res.ytm))
    assert math.isclose(recomputed_dirty, res.dirty_price, abs_tol=1e-11)


def test_price_yield_monotonicity_and_positive_convexity() -> None:
    engine = BondPricingEngine()
    bond = BondTermSheet(
        bond_id="MONO-01",
        face_value=100.0,
        coupon_rate=0.08,
        issue_date=date(2024, 5, 1),
        maturity_date=date(2034, 5, 1),
        settlement_date=date(2026, 11, 15),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    p_low_y = engine.price_bond(bond, YieldCurve((1.0, 10.0), (0.04, 0.04)))
    p_mid_y = engine.price_bond(bond, YieldCurve((1.0, 10.0), (0.07, 0.07)))
    p_high_y = engine.price_bond(bond, YieldCurve((1.0, 10.0), (0.11, 0.11)))

    assert p_low_y.dirty_price > p_mid_y.dirty_price > p_high_y.dirty_price
    assert p_mid_y.convexity > 0.0
    assert p_mid_y.macaulay_duration > p_mid_y.modified_duration > 0.0


def test_thirty_360_february_leap_year_edge_case() -> None:
    # Under ISDA 30/360 US, Feb 29 (leap EOM) to Feb 28 (non-leap EOM) maps both to day 30 -> 1.0 yr
    yf_eom = year_fraction(date(2024, 2, 29), date(2025, 2, 28), DayCountConvention.THIRTY_360_US)
    assert math.isclose(yf_eom, 1.0, abs_tol=1e-14)

    # Feb 29 (leap EOM -> 30) to Feb 27 (non-EOM -> 27) equals 357/360
    yf_partial = year_fraction(date(2024, 2, 29), date(2025, 2, 27), DayCountConvention.THIRTY_360_US)
    assert math.isclose(yf_partial, 357.0 / 360.0, abs_tol=1e-14)


def test_modified_following_month_end_roll() -> None:
    rolled = adjust_business_day(date(2026, 10, 31), BusinessDayConvention.MODIFIED_FOLLOWING)
    assert rolled == date(2026, 10, 30)


def test_step_up_and_amortizing_principal_conservation() -> None:
    bond = BondTermSheet(
        bond_id="AMORT-STEP-01",
        face_value=100.0,
        coupon_rate=0.05,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2028, 1, 15),
        settlement_date=date(2025, 1, 15),
        frequency=1,
        bdc=BusinessDayConvention.UNADJUSTED,
        step_up_schedule=((date(2027, 1, 15), 0.075),),
        amortization_schedule=((date(2026, 1, 15), 0.25), (date(2027, 1, 15), 0.25)),
    )
    flows, _, _ = generate_cash_flow_schedule(bond)
    assert len(flows) == 3
    assert math.isclose(sum(cf.principal_amount for cf in flows), 100.0, abs_tol=1e-12)
    assert math.isclose(flows[2].coupon_rate, 0.075, abs_tol=1e-12)


def test_price_elasticity_of_demand_consistency() -> None:
    engine = BondPricingEngine()
    bond = BondTermSheet(
        bond_id="ELAST-01",
        face_value=100.0,
        coupon_rate=0.068,
        issue_date=date(2024, 6, 1),
        maturity_date=date(2031, 6, 1),
        settlement_date=date(2026, 12, 1),
        frequency=2,
        demand_elasticity_param=2.10,
    )
    res = engine.price_bond(bond, CURVE)
    assert math.isclose(res.price_elasticity_of_demand, -2.10, abs_tol=1e-12)
    assert math.isclose(res.arc_price_elasticity_of_demand, -2.10, rel_tol=1e-3)
    assert res.yield_elasticity_of_price < 0.0


@settings(max_examples=150, deadline=None)
@given(
    coupon=st.floats(min_value=0.0, max_value=0.18),
    years=st.integers(min_value=1, max_value=25),
    freq=st.sampled_from([0, 1, 2, 4]),
    conv=st.sampled_from(list(DayCountConvention)),
    spread=st.floats(min_value=0.0, max_value=0.08),
)
def test_property_based_pricing_invariants(
    coupon: float,
    years: int,
    freq: int,
    conv: DayCountConvention,
    spread: float,
) -> None:
    engine = BondPricingEngine()
    bond = BondTermSheet(
        bond_id="PROP-BOND",
        face_value=100.0,
        coupon_rate=0.0 if freq == 0 else coupon,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026 + years, 1, 15),
        settlement_date=date(2026, 6, 15),
        frequency=freq,
        day_count=conv,
        credit_spread=spread,
    )
    res = engine.price_bond(bond, CURVE)
    assert math.isclose(res.dirty_price, res.clean_price + res.accrued_interest, abs_tol=1e-11)
    assert res.convexity > 0.0
    assert res.dirty_price > 0.0
    assert math.isfinite(res.ytm)

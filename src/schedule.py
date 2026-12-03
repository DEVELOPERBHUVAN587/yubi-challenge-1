from __future__ import annotations

import calendar
from datetime import date, timedelta

from src.daycount import year_fraction
from src.models import (
    BondTermSheet,
    BusinessDayConvention,
    CashFlow,
    StubType,
)


def add_months(base_date: date, months: int) -> date:
    """Add signed integer months while clamping to valid month-end dates."""
    total_months = (base_date.year * 12 + (base_date.month - 1)) + months
    year = total_months // 12
    month = (total_months % 12) + 1
    max_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(base_date.day, max_day))


def adjust_business_day(
    dt: date,
    bdc: BusinessDayConvention,
    holidays: frozenset[date] = frozenset(),
) -> date:
    """Roll non-business dates according to ISDA business-day conventions."""
    if bdc == BusinessDayConvention.UNADJUSTED:
        return dt

    def is_non_business(d: date) -> bool:
        return d.weekday() >= 5 or d in holidays

    if bdc == BusinessDayConvention.FOLLOWING:
        cur = dt
        while is_non_business(cur):
            cur += timedelta(days=1)
        return cur

    if bdc == BusinessDayConvention.PRECEDING:
        cur = dt
        while is_non_business(cur):
            cur -= timedelta(days=1)
        return cur

    if bdc == BusinessDayConvention.MODIFIED_FOLLOWING:
        cur = dt
        while is_non_business(cur):
            cur += timedelta(days=1)
        if cur.month != dt.month:
            cur = dt
            while is_non_business(cur):
                cur -= timedelta(days=1)
        return cur

    raise ValueError(f"Unsupported business-day convention: {bdc}")


def _build_unadjusted_periods(bond: BondTermSheet) -> list[tuple[date, date, date, date]]:
    """Return list of (accrual_start, accrual_end, ref_start, ref_end) tuples."""
    if bond.frequency == 0:
        return [(bond.issue_date, bond.maturity_date, bond.issue_date, bond.maturity_date)]

    step_months = 12 // bond.frequency

    if bond.stub_type in (StubType.LAST_SHORT, StubType.LAST_LONG):
        dates = [bond.issue_date]
        k = 1
        while True:
            nxt = add_months(bond.issue_date, k * step_months)
            if nxt >= bond.maturity_date:
                break
            dates.append(nxt)
            k += 1

        if dates[-1] != bond.maturity_date:
            if bond.stub_type == StubType.LAST_LONG and len(dates) >= 2:
                dates[-1] = bond.maturity_date
            else:
                dates.append(bond.maturity_date)

        periods: list[tuple[date, date, date, date]] = []
        for idx in range(len(dates) - 1):
            p_start, p_end = dates[idx], dates[idx + 1]
            r_start = p_start
            r_end = add_months(p_start, step_months) if idx == len(dates) - 2 else p_end
            periods.append((p_start, p_end, r_start, r_end))
        return periods

    rev_dates = [bond.maturity_date]
    k = 1
    while True:
        prev = add_months(bond.maturity_date, -k * step_months)
        if prev <= bond.issue_date:
            break
        rev_dates.append(prev)
        k += 1

    if rev_dates[-1] != bond.issue_date:
        if bond.stub_type == StubType.FIRST_LONG and len(rev_dates) >= 2:
            rev_dates[-1] = bond.issue_date
        else:
            rev_dates.append(bond.issue_date)

    dates = list(reversed(rev_dates))
    periods = []
    for idx in range(len(dates) - 1):
        p_start, p_end = dates[idx], dates[idx + 1]
        r_end = p_end
        r_start = add_months(p_end, -step_months) if idx == 0 else p_start
        periods.append((p_start, p_end, r_start, r_end))
    return periods


def generate_cash_flow_schedule(
    bond: BondTermSheet,
    holidays: frozenset[date] = frozenset(),
) -> tuple[list[CashFlow], float, float]:
    """
    Generate full cash-flow schedule, accrued interest at settlement, and fractional
    first-period exponent weight w in (0, 1] for street-convention discounting.
    """
    periods = _build_unadjusted_periods(bond)
    sorted_step_ups = sorted(bond.step_up_schedule, key=lambda item: item[0])
    amort_map = dict(bond.amortization_schedule)

    remaining_principal = bond.face_value
    all_flows: list[CashFlow] = []
    accrued_interest = 0.0
    first_period_weight = 1.0

    for idx, (u_start, u_end, r_start, r_end) in enumerate(periods):
        pay_date = adjust_business_day(u_end, bond.bdc, holidays)

        active_coupon = bond.coupon_rate
        for eff_date, new_rate in sorted_step_ups:
            if eff_date <= u_start:
                active_coupon = new_rate
            else:
                break

        yf = year_fraction(
            u_start,
            u_end,
            bond.day_count,
            ref_start=r_start,
            ref_end=r_end,
            frequency=max(bond.frequency, 1),
        )
        coupon_amt = remaining_principal * active_coupon * yf

        if idx == len(periods) - 1:
            principal_amt = remaining_principal
        else:
            amort_frac = amort_map.get(u_end, 0.0)
            principal_amt = min(remaining_principal, bond.face_value * amort_frac)

        if u_start <= bond.settlement_date < u_end:
            accrued_yf = year_fraction(
                u_start,
                bond.settlement_date,
                bond.day_count,
                ref_start=r_start,
                ref_end=r_end,
                frequency=max(bond.frequency, 1),
            )
            accrued_interest = remaining_principal * active_coupon * accrued_yf
            total_days = max((u_end - u_start).days, 1)
            rem_days = max((u_end - bond.settlement_date).days, 0)
            first_period_weight = rem_days / total_days

        remaining_principal = max(0.0, remaining_principal - principal_amt)
        all_flows.append(
            CashFlow(
                accrual_start=u_start,
                accrual_end=u_end,
                payment_date=pay_date,
                year_fraction=yf,
                coupon_rate=active_coupon,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                total_cash_flow=coupon_amt + principal_amt,
            )
        )

    future_flows = [cf for cf in all_flows if cf.payment_date > bond.settlement_date]
    return future_flows, accrued_interest, first_period_weight

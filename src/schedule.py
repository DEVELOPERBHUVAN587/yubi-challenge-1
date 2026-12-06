from __future__ import annotations

import calendar
from datetime import date, timedelta
from decimal import Decimal, getcontext
from functools import lru_cache

from src.daycount import year_fraction
from src.models import (
    BondTermSheet,
    BusinessDayConvention,
    CashFlow,
    StubType,
)

getcontext().prec = 28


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
    """Roll non-business dates according to ISDA / SEBI business-day conventions."""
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


@lru_cache(maxsize=8192)
def _cached_unadjusted_periods(
    issue_date: date,
    maturity_date: date,
    frequency: int,
    stub_type: StubType,
) -> tuple[tuple[date, date, date, date], ...]:
    """Memoized unadjusted (accrual_start, accrual_end, ref_start, ref_end) generator."""
    if frequency == 0:
        return ((issue_date, maturity_date, issue_date, maturity_date),)

    step_months = 12 // frequency

    if stub_type in (StubType.LAST_SHORT, StubType.LAST_LONG):
        dates = [issue_date]
        k = 1
        while True:
            nxt = add_months(issue_date, k * step_months)
            if nxt >= maturity_date:
                break
            dates.append(nxt)
            k += 1

        if dates[-1] != maturity_date:
            if stub_type == StubType.LAST_LONG and len(dates) >= 2:
                dates[-1] = maturity_date
            else:
                dates.append(maturity_date)

        periods: list[tuple[date, date, date, date]] = []
        for idx in range(len(dates) - 1):
            p_start, p_end = dates[idx], dates[idx + 1]
            r_start = p_start
            r_end = add_months(p_start, step_months) if idx == len(dates) - 2 else p_end
            periods.append((p_start, p_end, r_start, r_end))
        return tuple(periods)

    rev_dates = [maturity_date]
    k = 1
    while True:
        prev = add_months(maturity_date, -k * step_months)
        if prev <= issue_date:
            break
        rev_dates.append(prev)
        k += 1

    if rev_dates[-1] != issue_date:
        if stub_type == StubType.FIRST_LONG and len(rev_dates) >= 2:
            rev_dates[-1] = issue_date
        else:
            rev_dates.append(issue_date)

    dates = list(reversed(rev_dates))
    periods = []
    for idx in range(len(dates) - 1):
        p_start, p_end = dates[idx], dates[idx + 1]
        r_end = p_end
        r_start = add_months(p_end, -step_months) if idx == 0 else p_start
        periods.append((p_start, p_end, r_start, r_end))
    return tuple(periods)


def generate_cash_flow_schedule(
    bond: BondTermSheet,
    holidays: frozenset[date] = frozenset(),
    use_decimal: bool = True,
) -> tuple[list[CashFlow], float, float]:
    """
    Generate future cash-flow schedule, accrued interest, and fractional first-period weight w.
    Uses 28-digit Decimal accounting by default, or fast IEEE-754 float64 for large batches.
    """
    periods = _cached_unadjusted_periods(
        bond.issue_date, bond.maturity_date, bond.frequency, bond.stub_type
    )
    sorted_step_ups = sorted(bond.step_up_schedule, key=lambda item: item[0])
    maturity_bdc = bond.maturity_bdc if bond.maturity_bdc is not None else bond.bdc
    freq_norm = max(bond.frequency, 1)

    if not use_decimal:
        amort_f = dict(bond.amortization_schedule)
        rem_p = bond.face_value
        future_flows: list[CashFlow] = []
        accrued_f = 0.0
        first_w = 1.0
        last_idx = len(periods) - 1

        for idx, (u_start, u_end, r_start, r_end) in enumerate(periods):
            is_last = idx == last_idx
            eff_bdc = maturity_bdc if is_last else bond.bdc
            pay_date = adjust_business_day(u_end, eff_bdc, holidays)

            active_c = bond.coupon_rate
            for eff_date, new_rate in sorted_step_ups:
                if eff_date <= u_start:
                    active_c = new_rate
                else:
                    break

            yf = year_fraction(u_start, u_end, bond.day_count, r_start, r_end, freq_norm)
            c_amt = rem_p * active_c * yf
            p_amt = rem_p if is_last else min(rem_p, bond.face_value * amort_f.get(u_end, 0.0))

            is_ex = False
            if u_start <= bond.settlement_date < u_end:
                rem_yf = year_fraction(bond.settlement_date, u_end, bond.day_count, r_start, r_end, freq_norm)
                first_w = (rem_yf / yf) if yf > 0.0 else 0.0
                if bond.ex_interest_days > 0 and (u_end - bond.settlement_date).days <= bond.ex_interest_days:
                    is_ex = True
                    accrued_f = -rem_p * active_c * rem_yf
                else:
                    acc_yf = year_fraction(u_start, bond.settlement_date, bond.day_count, r_start, r_end, freq_norm)
                    accrued_f = rem_p * active_c * acc_yf

            rem_p = max(0.0, rem_p - p_amt)
            eff_c = 0.0 if is_ex else c_amt
            if u_end > bond.settlement_date and pay_date > bond.settlement_date:
                future_flows.append(
                    CashFlow(u_start, u_end, pay_date, yf, active_c, eff_c, p_amt, eff_c + p_amt)
                )

        return future_flows, accrued_f, first_w

    amort_map = {dt: Decimal(str(frac)) for dt, frac in bond.amortization_schedule}
    face_dec = Decimal(str(bond.face_value))
    remaining_principal = face_dec
    all_flows: list[CashFlow] = []
    accrued_interest_dec = Decimal("0")
    first_period_weight = 1.0

    for idx, (u_start, u_end, r_start, r_end) in enumerate(periods):
        is_last = idx == len(periods) - 1
        effective_bdc = maturity_bdc if is_last else bond.bdc
        pay_date = adjust_business_day(u_end, effective_bdc, holidays)

        active_coupon = bond.coupon_rate
        for eff_date, new_rate in sorted_step_ups:
            if eff_date <= u_start:
                active_coupon = new_rate
            else:
                break
        coupon_dec = Decimal(str(active_coupon))

        yf = year_fraction(u_start, u_end, bond.day_count, r_start, r_end, freq_norm)
        yf_dec = Decimal(str(yf))
        coupon_amt_dec = remaining_principal * coupon_dec * yf_dec

        if is_last:
            principal_amt_dec = remaining_principal
        else:
            amort_frac = amort_map.get(u_end, Decimal("0"))
            principal_amt_dec = min(remaining_principal, face_dec * amort_frac)

        is_ex_interest = False
        if u_start <= bond.settlement_date < u_end:
            rem_yf = year_fraction(bond.settlement_date, u_end, bond.day_count, r_start, r_end, freq_norm)
            first_period_weight = (rem_yf / yf) if yf > 0.0 else 0.0

            if bond.ex_interest_days > 0 and (u_end - bond.settlement_date).days <= bond.ex_interest_days:
                is_ex_interest = True
                accrued_interest_dec = -remaining_principal * coupon_dec * Decimal(str(rem_yf))
            else:
                accrued_yf = year_fraction(u_start, bond.settlement_date, bond.day_count, r_start, r_end, freq_norm)
                accrued_interest_dec = remaining_principal * coupon_dec * Decimal(str(accrued_yf))

        remaining_principal = max(Decimal("0"), remaining_principal - principal_amt_dec)
        eff_coupon_amt_dec = Decimal("0") if is_ex_interest else coupon_amt_dec
        total_cf_dec = eff_coupon_amt_dec + principal_amt_dec

        all_flows.append(
            CashFlow(
                accrual_start=u_start,
                accrual_end=u_end,
                payment_date=pay_date,
                year_fraction=yf,
                coupon_rate=active_coupon,
                coupon_amount=float(eff_coupon_amt_dec),
                principal_amount=float(principal_amt_dec),
                total_cash_flow=float(total_cf_dec),
            )
        )

    future_flows = [
        cf
        for cf in all_flows
        if cf.accrual_end > bond.settlement_date and cf.payment_date > bond.settlement_date
    ]
    return future_flows, float(accrued_interest_dec), float(first_period_weight)


def load_holiday_calendar(csv_path: str) -> frozenset[date]:
    """Load ISO-8601 settlement holidays from a CSV file with a 'date' column."""
    import csv
    from pathlib import Path

    path = Path(csv_path)
    if not path.exists():
        return frozenset()
    holidays: set[date] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            raw_dt = (row.get("date") or "").strip()
            if raw_dt:
                holidays.add(date.fromisoformat(raw_dt[:10]))
    return frozenset(holidays)


def is_indian_banking_weekend(d: date) -> bool:
    """Return True if date is a Sunday or a 2nd/4th Saturday under RBI clearing rules."""
    wd = d.weekday()
    if wd == 6:
        return True
    if wd == 5 and ((8 <= d.day <= 14) or (22 <= d.day <= 28)):
        return True
    return False


def build_indian_banking_holidays(
    years: list[int] | tuple[int, ...] | range,
    csv_path: str | None = None,
) -> frozenset[date]:
    """Merge gazetted RBI/NSE CSV holidays with Sundays and 2nd/4th Saturdays."""
    from datetime import timedelta

    cal: set[date] = set(load_holiday_calendar(csv_path)) if csv_path else set()
    for yr in years:
        cur = date(int(yr), 1, 1)
        end = date(int(yr), 12, 31)
        while cur <= end:
            if is_indian_banking_weekend(cur):
                cal.add(cur)
            cur += timedelta(days=1)
    return frozenset(cal)

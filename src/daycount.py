from __future__ import annotations

import calendar
from datetime import date

from src.models import DayCountConvention


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == calendar.monthrange(d.year, 2)[1]


def _contains_feb_29(period_start: date, period_end: date) -> bool:
    for year in range(period_start.year, period_end.year + 1):
        if calendar.isleap(year):
            feb29 = date(year, 2, 29)
            if period_start < feb29 <= period_end:
                return True
    return False


def _act_act_isda(start: date, end: date) -> float:
    if start == end:
        return 0.0
    total = 0.0
    for year in range(start.year, end.year + 1):
        period_start = max(start, date(year, 1, 1))
        period_end = min(end, date(year + 1, 1, 1))
        if period_end > period_start:
            denom = 366.0 if calendar.isleap(year) else 365.0
            total += (period_end - period_start).days / denom
    return total


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int = 2,
) -> float:
    """Compute exact year fraction between two dates under institutional conventions."""
    if end < start:
        raise ValueError(f"end date {end} precedes start date {start}")
    if end == start:
        return 0.0

    if convention == DayCountConvention.ACT_360:
        return (end - start).days / 360.0

    if convention == DayCountConvention.ACT_365F:
        return (end - start).days / 365.0

    if convention == DayCountConvention.ACT_ACT_SEBI:
        p_start = ref_start if ref_start is not None else start
        p_end = ref_end if ref_end is not None else end
        denom = 366.0 if _contains_feb_29(p_start, p_end) else 365.0
        return (end - start).days / denom

    if convention == DayCountConvention.THIRTY_360_US:
        d1, m1, y1 = start.day, start.month, start.year
        d2, m2, y2 = end.day, end.month, end.year

        if _is_last_day_of_feb(start) and _is_last_day_of_feb(end):
            d2 = 30
        if _is_last_day_of_feb(start):
            d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
        if d1 == 31:
            d1 = 30

        return (360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)) / 360.0

    if convention == DayCountConvention.THIRTY_E_360:
        d1, m1, y1 = min(start.day, 30), start.month, start.year
        d2, m2, y2 = min(end.day, 30), end.month, end.year
        return (360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)) / 360.0

    if convention == DayCountConvention.ACT_ACT_ICMA:
        if ref_start is not None and ref_end is not None and ref_end > ref_start and frequency > 0:
            ref_days = (ref_end - ref_start).days
            return (end - start).days / (frequency * ref_days)
        return _act_act_isda(start, end)

    raise ValueError(f"Unsupported day-count convention: {convention}")

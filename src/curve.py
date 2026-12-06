from __future__ import annotations

from datetime import date
import math
from typing import Sequence

from src.daycount import year_fraction
from src.models import DayCountConvention, StubType, YieldCurve
from src.schedule import _cached_unadjusted_periods


def discount_factor(curve: YieldCurve, t: float, credit_spread: float = 0.0) -> float:
    """
    Compute risk-adjusted discount factor DF(t) = exp(-(r(t) + spread) * t)
    using log-linear discount interpolation and flat-forward extrapolation.
    """
    if t <= 0.0:
        return 1.0

    tenors = curve.tenors
    rates = curve.spot_rates

    if t <= tenors[0]:
        rf_rate = rates[0]
    elif t >= tenors[-1]:
        if len(tenors) == 1:
            rf_rate = rates[-1]
        else:
            t1, t2 = tenors[-2], tenors[-1]
            r1, r2 = rates[-2], rates[-1]
            fwd = (r2 * t2 - r1 * t1) / (t2 - t1)
            rf_rate = (r2 * t2 + fwd * (t - t2)) / t
    else:
        lo, hi = 0, len(tenors) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if tenors[mid] <= t:
                lo = mid
            else:
                hi = mid
        t1, t2 = tenors[lo], tenors[hi]
        r1, r2 = rates[lo], rates[hi]
        w = (t - t1) / (t2 - t1)
        rt = (1.0 - w) * (r1 * t1) + w * (r2 * t2)
        rf_rate = rt / t

    return math.exp(-(rf_rate + credit_spread) * t)


def bootstrap_spot_curve_from_par_yields(
    tenors: Sequence[float],
    par_yields: Sequence[float],
    frequency: int = 2,
    settlement_date: date | None = None,
    maturity_dates: Sequence[date] | None = None,
) -> YieldCurve:
    """
    Bootstrap a continuously compounded zero-rate YieldCurve from benchmark par yields
    using log-linear discount interpolation on intermediate coupon dates.
    """
    if len(tenors) == 0 or len(tenors) != len(par_yields):
        raise ValueError("tenors and par_yields must be non-empty and equal length.")
    if frequency <= 0:
        raise ValueError("frequency must be positive for par-yield bootstrapping.")

    if settlement_date is not None and maturity_dates is not None:
        if len(maturity_dates) != len(par_yields):
            raise ValueError("maturity_dates must match par_yields length.")
        t_list = [
            year_fraction(settlement_date, m_dt, DayCountConvention.ACT_365F)
            for m_dt in maturity_dates
        ]
    else:
        t_list = [float(t) for t in tenors]

    p_list = [float(p) for p in par_yields]
    if t_list != sorted(set(t_list)) or any(t <= 0.0 for t in t_list):
        raise ValueError("tenors must be strictly positive and strictly increasing.")

    dt = 1.0 / float(frequency)
    boot_tenors: list[float] = []
    boot_spots: list[float] = []

    for idx, (T, par_y) in enumerate(zip(t_list, p_list)):
        c_per_period = par_y / float(frequency)
        if settlement_date is not None and maturity_dates is not None:
            periods = _cached_unadjusted_periods(
                settlement_date, maturity_dates[idx], frequency, StubType.REGULAR
            )
            coupon_times = [
                year_fraction(settlement_date, p_end, DayCountConvention.ACT_365F)
                for _, p_end, _, _ in periods[:-1]
            ]
        else:
            steps = max(1, int(round(T * frequency)))
            coupon_times = [k * dt for k in range(1, steps)]

        def par_price_given_df(df_T: float) -> float:
            spot_T = -math.log(df_T) / T
            partial_curve = YieldCurve(
                tuple(boot_tenors + [T]),
                tuple(boot_spots + [spot_T]),
            )
            pv = sum(c_per_period * discount_factor(partial_curve, ti) for ti in coupon_times)
            pv += (1.0 + c_per_period) * df_T
            return pv

        lo, hi = 1e-6, 1.5
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if par_price_given_df(mid) < 1.0:
                lo = mid
            else:
                hi = mid

        df_sol = 0.5 * (lo + hi)
        boot_tenors.append(T)
        boot_spots.append(-math.log(df_sol) / T)

    return YieldCurve(tuple(boot_tenors), tuple(boot_spots))

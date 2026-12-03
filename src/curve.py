from __future__ import annotations

import math
from src.models import YieldCurve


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

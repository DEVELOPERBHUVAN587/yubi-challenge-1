from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, fastmath=False)
def price_from_yield_jit(cash_flows: np.ndarray, taus: np.ndarray, freq: int, ytm: float) -> float:
    """Compute dirty price given periodic yield ytm and period exponents taus = f * t_i."""
    f = float(freq) if freq > 0 else 1.0
    base = 1.0 + ytm / f
    if base <= 1e-12:
        return 1e18
    dirty = 0.0
    for i in range(cash_flows.shape[0]):
        dirty += cash_flows[i] * (base ** (-taus[i]))
    return dirty


@njit(cache=True, fastmath=False)
def analytics_from_yield_jit(
    cash_flows: np.ndarray,
    taus: np.ndarray,
    freq: int,
    ytm: float,
) -> tuple[float, float, float, float, float]:
    """
    Single-pass computation of (dirty_price, macaulay_dur, modified_dur, convexity, dv01).
    """
    f = float(freq) if freq > 0 else 1.0
    base = 1.0 + ytm / f
    inv_base = 1.0 / base
    inv_base2 = inv_base * inv_base

    dirty = 0.0
    weighted_time = 0.0
    d1 = 0.0
    d2 = 0.0

    for i in range(cash_flows.shape[0]):
        cf = cash_flows[i]
        tau = taus[i]
        t_years = tau / f
        pv = cf * (base ** (-tau))

        dirty += pv
        weighted_time += t_years * pv
        d1 -= (tau / f) * pv * inv_base
        d2 += (tau * (tau + 1.0) / (f * f)) * pv * inv_base2

    if dirty <= 1e-15:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    mac_dur = weighted_time / dirty
    mod_dur = -d1 / dirty
    convexity = d2 / dirty
    dv01 = -d1 * 1e-4
    return dirty, mac_dur, mod_dur, convexity, dv01


@njit(cache=True, fastmath=False)
def solve_ytm_jit(
    target_dirty_price: float,
    cash_flows: np.ndarray,
    taus: np.ndarray,
    freq: int,
    initial_guess: float = 0.06,
) -> float:
    """
    Safeguarded Newton-Raphson with strict bracket fallback (bisection)
    guaranteed to converge to 1e-12 precision across negative, zero, and distressed yields.
    """
    f = float(freq) if freq > 0 else 1.0
    min_y = -f + 1e-5
    low = min_y
    high = 5.0

    while price_from_yield_jit(cash_flows, taus, freq, high) > target_dirty_price and high < 100.0:
        low = high
        high *= 2.0

    y = min(max(initial_guess, low + 1e-6), high - 1e-6)

    for _ in range(80):
        base = 1.0 + y / f
        inv_base = 1.0 / base
        price = 0.0
        deriv = 0.0

        for i in range(cash_flows.shape[0]):
            tau = taus[i]
            pv = cash_flows[i] * (base ** (-tau))
            price += pv
            deriv -= (tau / f) * pv * inv_base

        diff = price - target_dirty_price
        if abs(diff) < 1e-13 or abs(high - low) < 1e-14:
            return y

        if diff > 0.0:
            low = y
        else:
            high = y

        if abs(deriv) > 1e-14:
            candidate = y - diff / deriv
            if low < candidate < high:
                y = candidate
                continue

        y = 0.5 * (low + high)

    return y


@njit(cache=True, fastmath=False)
def price_batch_jit(
    cf_matrix: np.ndarray,
    tau_matrix: np.ndarray,
    df_matrix: np.ndarray,
    counts: np.ndarray,
    freqs: np.ndarray,
    accrued: np.ndarray,
    q0: np.ndarray,
    p0: np.ndarray,
    eta: np.ndarray,
) -> np.ndarray:
    """
    High-throughput batch kernel pricing N bonds in contiguous memory.
    Returns (N, 9) float64 array:
    [clean, accrued, dirty, ytm, mac_dur, mod_dur, convexity, dv01, demand_elasticity]
    """
    n = cf_matrix.shape[0]
    out = np.empty((n, 9), dtype=np.float64)

    for b in range(n):
        m = counts[b]
        freq = int(freqs[b])
        acc = accrued[b]
        cfs = cf_matrix[b, :m]
        taus = tau_matrix[b, :m]

        dirty = 0.0
        for i in range(m):
            dirty += cfs[i] * df_matrix[b, i]

        clean = dirty - acc
        ytm = solve_ytm_jit(dirty, cfs, taus, freq, 0.06)
        _, mac_dur, mod_dur, conv, dv01 = analytics_from_yield_jit(cfs, taus, freq, ytm)

        dy = 0.0010
        p_up = price_from_yield_jit(cfs, taus, freq, ytm + dy) - acc
        p_dn = price_from_yield_jit(cfs, taus, freq, ytm - dy) - acc
        e_param = eta[b]
        ref_p = p0[b]
        base_q = q0[b]

        q_up = base_q * ((max(p_up, 1e-6) / ref_p) ** (-e_param))
        q_dn = base_q * ((max(p_dn, 1e-6) / ref_p) ** (-e_param))

        dq_pct = (q_up - q_dn) / (0.5 * (q_up + q_dn))
        dp_pct = (p_up - p_dn) / (0.5 * (p_up + p_dn))
        arc_elast = dq_pct / dp_pct if abs(dp_pct) > 1e-15 else -e_param

        out[b, 0] = clean
        out[b, 1] = acc
        out[b, 2] = dirty
        out[b, 3] = ytm
        out[b, 4] = mac_dur
        out[b, 5] = mod_dur
        out[b, 6] = conv
        out[b, 7] = dv01
        out[b, 8] = arc_elast

    return out

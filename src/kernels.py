from __future__ import annotations

import math
import numpy as np
from numba import njit, prange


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
    if base <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0, 0.0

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
    Safeguarded Newton-Raphson with overflow-bounded bracket fallback (bisection)
    and O(1) closed-form single-cash-flow fast path.
    """
    m = cash_flows.shape[0]
    if m == 0 or target_dirty_price <= 0.0:
        return 0.0

    f = float(freq) if freq > 0 else 1.0

    if m == 1:
        tau0 = taus[0]
        cf0 = cash_flows[0]
        if tau0 <= 1e-14 or cf0 <= 0.0:
            return 0.0
        return f * ((cf0 / target_dirty_price) ** (1.0 / tau0) - 1.0)

    max_tau = 1.0
    for i in range(m):
        if taus[i] > max_tau:
            max_tau = taus[i]

    # Bound base ** (-max_tau) <= 1e280 so float64 never overflows on long tenors
    min_base = max(1e-6, 10.0 ** (-280.0 / max_tau))
    low = -f * (1.0 - min_base)
    high = 5.0

    while price_from_yield_jit(cash_flows, taus, freq, high) > target_dirty_price and high < 100.0:
        low = high
        high *= 2.0

    y = min(max(initial_guess, low + 1e-8), high - 1e-8)

    for _ in range(80):
        base = 1.0 + y / f
        inv_base = 1.0 / base
        price = 0.0
        deriv = 0.0

        for i in range(m):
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
def price_from_z_spread_jit(
    cash_flows: np.ndarray,
    t_years: np.ndarray,
    rf_dfs: np.ndarray,
    z_spread: float,
) -> float:
    """Compute dirty price by shifting continuously compounded spot curve by z_spread."""
    dirty = 0.0
    for i in range(cash_flows.shape[0]):
        dirty += cash_flows[i] * rf_dfs[i] * math.exp(-z_spread * t_years[i])
    return dirty


@njit(cache=True, fastmath=False)
def solve_z_spread_jit(
    target_dirty_price: float,
    cash_flows: np.ndarray,
    t_years: np.ndarray,
    rf_dfs: np.ndarray,
    initial_guess: float = 0.0,
) -> float:
    """
    Safeguarded Newton-Raphson + bisection solver for constant zero-volatility spread (Z-spread).
    """
    m = cash_flows.shape[0]
    if m == 0 or target_dirty_price <= 0.0:
        return 0.0

    if m == 1:
        t0 = t_years[0]
        base_pv = cash_flows[0] * rf_dfs[0]
        if t0 <= 1e-14 or base_pv <= 0.0:
            return 0.0
        return -math.log(target_dirty_price / base_pv) / t0

    max_t = 1.0
    for i in range(m):
        if t_years[i] > max_t:
            max_t = t_years[i]

    low = -min(0.95, 500.0 / max_t)
    high = min(5.0, 500.0 / max_t)

    while price_from_z_spread_jit(cash_flows, t_years, rf_dfs, low) < target_dirty_price and low > -20.0:
        high = low
        low *= 2.0
    while price_from_z_spread_jit(cash_flows, t_years, rf_dfs, high) > target_dirty_price and high < 20.0:
        low = high
        high *= 2.0

    z = min(max(initial_guess, low + 1e-8), high - 1e-8)

    for _ in range(80):
        price = 0.0
        deriv = 0.0
        for i in range(m):
            t = t_years[i]
            pv = cash_flows[i] * rf_dfs[i] * math.exp(-z * t)
            price += pv
            deriv -= t * pv

        diff = price - target_dirty_price
        if abs(diff) < 1e-13 or abs(high - low) < 1e-14:
            return z

        if diff > 0.0:
            low = z
        else:
            high = z

        if abs(deriv) > 1e-14:
            candidate = z - diff / deriv
            if low < candidate < high:
                z = candidate
                continue

        z = 0.5 * (low + high)

    return z


@njit(cache=True, fastmath=False)
def effective_duration_convexity_jit(
    cash_flows: np.ndarray,
    t_years: np.ndarray,
    rf_dfs: np.ndarray,
    z_spread: float,
    bump_bp: float = 1.0,
) -> tuple[float, float]:
    """Central finite-difference effective duration and effective convexity under +/- bump_bp."""
    dr = bump_bp * 1e-4
    p0 = 0.0
    p_up = 0.0
    p_dn = 0.0

    for i in range(cash_flows.shape[0]):
        t = t_years[i]
        base_pv = cash_flows[i] * rf_dfs[i] * math.exp(-z_spread * t)
        p0 += base_pv
        p_up += base_pv * math.exp(-dr * t)
        p_dn += base_pv * math.exp(dr * t)

    if p0 <= 1e-15:
        return 0.0, 0.0

    eff_dur = (p_dn - p_up) / (2.0 * p0 * dr)
    eff_conv = (p_dn + p_up - 2.0 * p0) / (p0 * dr * dr)
    return eff_dur, eff_conv


@njit(cache=True, fastmath=False)
def _price_single_bond_row(
    cfs: np.ndarray,
    taus: np.ndarray,
    ts: np.ndarray,
    rf_dfs: np.ndarray,
    spread: float,
    freq: int,
    acc: float,
    base_q: float,
    ref_p: float,
    e_param: float,
    out_row: np.ndarray,
) -> None:
    dirty = 0.0
    for i in range(cfs.shape[0]):
        dirty += cfs[i] * rf_dfs[i] * math.exp(-spread * ts[i])

    clean = dirty - acc
    ytm = solve_ytm_jit(dirty, cfs, taus, freq, 0.06)
    z_spread = solve_z_spread_jit(dirty, cfs, ts, rf_dfs, spread)
    _, mac_dur, mod_dur, conv, dv01 = analytics_from_yield_jit(cfs, taus, freq, ytm)
    eff_dur, eff_conv = effective_duration_convexity_jit(cfs, ts, rf_dfs, z_spread, 1.0)

    dy = 0.0010
    p_up = price_from_yield_jit(cfs, taus, freq, ytm + dy) - acc
    p_dn = price_from_yield_jit(cfs, taus, freq, ytm - dy) - acc

    q_up = base_q * ((max(p_up, 1e-6) / ref_p) ** (-e_param))
    q_dn = base_q * ((max(p_dn, 1e-6) / ref_p) ** (-e_param))

    dq_pct = (q_up - q_dn) / (0.5 * (q_up + q_dn))
    dp_pct = (p_up - p_dn) / (0.5 * (p_up + p_dn))
    arc_elast = dq_pct / dp_pct if abs(dp_pct) > 1e-15 else -e_param

    out_row[0] = clean
    out_row[1] = acc
    out_row[2] = dirty
    out_row[3] = ytm
    out_row[4] = z_spread
    out_row[5] = mac_dur
    out_row[6] = mod_dur
    out_row[7] = eff_dur
    out_row[8] = conv
    out_row[9] = eff_conv
    out_row[10] = dv01
    out_row[11] = arc_elast


@njit(cache=True, fastmath=False)
def price_batch_serial_jit(
    cf_matrix: np.ndarray,
    tau_matrix: np.ndarray,
    t_matrix: np.ndarray,
    rf_df_matrix: np.ndarray,
    spreads: np.ndarray,
    counts: np.ndarray,
    freqs: np.ndarray,
    accrued: np.ndarray,
    q0: np.ndarray,
    p0: np.ndarray,
    eta: np.ndarray,
) -> np.ndarray:
    """Single-threaded deterministic dense-matrix batch kernel returning (N, 12) float64."""
    n = cf_matrix.shape[0]
    out = np.empty((n, 12), dtype=np.float64)

    for b in range(n):
        m = counts[b]
        _price_single_bond_row(
            cf_matrix[b, :m],
            tau_matrix[b, :m],
            t_matrix[b, :m],
            rf_df_matrix[b, :m],
            spreads[b],
            int(freqs[b]),
            accrued[b],
            q0[b],
            p0[b],
            eta[b],
            out[b],
        )

    return out


@njit(cache=True, parallel=True, fastmath=False)
def price_batch_parallel_jit(
    cf_matrix: np.ndarray,
    tau_matrix: np.ndarray,
    t_matrix: np.ndarray,
    rf_df_matrix: np.ndarray,
    spreads: np.ndarray,
    counts: np.ndarray,
    freqs: np.ndarray,
    accrued: np.ndarray,
    q0: np.ndarray,
    p0: np.ndarray,
    eta: np.ndarray,
) -> np.ndarray:
    """Multi-core deterministic dense-matrix batch kernel returning (N, 12) float64."""
    n = cf_matrix.shape[0]
    out = np.empty((n, 12), dtype=np.float64)

    for b in prange(n):
        m = counts[b]
        _price_single_bond_row(
            cf_matrix[b, :m],
            tau_matrix[b, :m],
            t_matrix[b, :m],
            rf_df_matrix[b, :m],
            spreads[b],
            int(freqs[b]),
            accrued[b],
            q0[b],
            p0[b],
            eta[b],
            out[b],
        )

    return out


@njit(cache=True, fastmath=False)
def price_batch_csr_serial_jit(
    offsets: np.ndarray,
    cfs_flat: np.ndarray,
    taus_flat: np.ndarray,
    ts_flat: np.ndarray,
    rf_dfs_flat: np.ndarray,
    spreads: np.ndarray,
    freqs: np.ndarray,
    accrued: np.ndarray,
    q0: np.ndarray,
    p0: np.ndarray,
    eta: np.ndarray,
) -> np.ndarray:
    """Zero-padding ragged CSR serial batch kernel returning (N, 12) float64."""
    n = freqs.shape[0]
    out = np.empty((n, 12), dtype=np.float64)

    for b in range(n):
        s, e = offsets[b], offsets[b + 1]
        _price_single_bond_row(
            cfs_flat[s:e],
            taus_flat[s:e],
            ts_flat[s:e],
            rf_dfs_flat[s:e],
            spreads[b],
            int(freqs[b]),
            accrued[b],
            q0[b],
            p0[b],
            eta[b],
            out[b],
        )

    return out


@njit(cache=True, parallel=True, fastmath=False)
def price_batch_csr_parallel_jit(
    offsets: np.ndarray,
    cfs_flat: np.ndarray,
    taus_flat: np.ndarray,
    ts_flat: np.ndarray,
    rf_dfs_flat: np.ndarray,
    spreads: np.ndarray,
    freqs: np.ndarray,
    accrued: np.ndarray,
    q0: np.ndarray,
    p0: np.ndarray,
    eta: np.ndarray,
) -> np.ndarray:
    """Zero-padding ragged CSR parallel batch kernel returning (N, 12) float64."""
    n = freqs.shape[0]
    out = np.empty((n, 12), dtype=np.float64)

    for b in prange(n):
        s, e = offsets[b], offsets[b + 1]
        _price_single_bond_row(
            cfs_flat[s:e],
            taus_flat[s:e],
            ts_flat[s:e],
            rf_dfs_flat[s:e],
            spreads[b],
            int(freqs[b]),
            accrued[b],
            q0[b],
            p0[b],
            eta[b],
            out[b],
        )

    return out

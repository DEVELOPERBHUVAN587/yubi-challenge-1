from __future__ import annotations

import argparse
import json
import time
from datetime import date
import numpy as np

from src.kernels import price_batch_jit
from src.models import (
    BondTermSheet,
    BusinessDayConvention,
    DayCountConvention,
    StubType,
    YieldCurve,
)
from src.pricer import BondPricingEngine


def build_sample_portfolio(count: int) -> list[BondTermSheet]:
    """Generate diverse out-of-sample institutional bond structures."""
    conventions = list(DayCountConvention)
    frequencies = [1, 2, 4, 12, 0]
    stubs = [StubType.REGULAR, StubType.FIRST_SHORT, StubType.LAST_SHORT]
    portfolio: list[BondTermSheet] = []

    for i in range(count):
        conv = conventions[i % len(conventions)]
        freq = frequencies[i % len(frequencies)]
        stub = stubs[i % len(stubs)]
        coupon = 0.0 if freq == 0 else 0.045 + (i % 15) * 0.003
        mat_year = 2028 + (i % 12)
        spread = (i % 25) * 0.0005

        portfolio.append(
            BondTermSheet(
                bond_id=f"YUBI-BOND-{i:06d}",
                face_value=100.0,
                coupon_rate=coupon,
                issue_date=date(2024, 1, 15),
                maturity_date=date(mat_year, 7, 15),
                settlement_date=date(2026, 12, 7),
                frequency=freq,
                day_count=conv,
                bdc=BusinessDayConvention.MODIFIED_FOLLOWING,
                stub_type=stub,
                credit_spread=spread,
                demand_elasticity_param=1.5 + (i % 10) * 0.1,
            )
        )
    return portfolio


def main() -> None:
    parser = argparse.ArgumentParser(description="Yubi Bond Pricing Engine Benchmark")
    parser.add_argument("--bonds", type=int, default=100_000, help="Number of bonds to price")
    args = parser.parse_args()

    curve = YieldCurve(
        tenors=(0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0),
        spot_rates=(0.0640, 0.0652, 0.0665, 0.0680, 0.0692, 0.0710, 0.0722, 0.0735, 0.0748, 0.0755),
    )
    engine = BondPricingEngine()

    # Warm up JIT compilation before timing
    warmup_bonds = build_sample_portfolio(16)
    _ = engine.price_portfolio_batch(warmup_bonds, curve)

    # Single-bond latency percentiles (1,000 individual evaluations)
    single_samples = build_sample_portfolio(1_000)
    latencies_us: list[float] = []
    for b in single_samples:
        t0 = time.perf_counter_ns()
        _ = engine.price_bond(b, curve)
        latencies_us.append((time.perf_counter_ns() - t0) / 1_000.0)

    lat_arr = np.array(latencies_us, dtype=np.float64)

    # Full batch throughput benchmark
    portfolio = build_sample_portfolio(args.bonds)
    t_prep_start = time.perf_counter()
    _ = engine.price_portfolio_batch(portfolio, curve)
    total_elapsed = time.perf_counter() - t_prep_start

    # Pure kernel throughput (excluding Python object instantiation)
    prepared = [engine._prepare_bond_arrays(b, curve) for b in portfolio]
    max_cf = max(item[0].shape[0] for item in prepared)
    n = len(portfolio)
    cf_m = np.zeros((n, max_cf), dtype=np.float64)
    tau_m = np.zeros((n, max_cf), dtype=np.float64)
    df_m = np.zeros((n, max_cf), dtype=np.float64)
    counts = np.empty(n, dtype=np.int64)
    freqs = np.empty(n, dtype=np.int64)
    acc = np.empty(n, dtype=np.float64)
    q0 = np.full(n, 1_000_000.0, dtype=np.float64)
    p0 = np.full(n, 100.0, dtype=np.float64)
    eta = np.full(n, 1.85, dtype=np.float64)
    for idx, (b, (cfs, taus, dfs, a)) in enumerate(zip(portfolio, prepared)):
        m = cfs.shape[0]
        cf_m[idx, :m] = cfs
        tau_m[idx, :m] = taus
        df_m[idx, :m] = dfs
        counts[idx] = m
        freqs[idx] = b.frequency
        acc[idx] = a

    t_jit_start = time.perf_counter()
    jit_out = price_batch_jit(cf_m, tau_m, df_m, counts, freqs, acc, q0, p0, eta)
    jit_elapsed = time.perf_counter() - t_jit_start

    # Empirical Invariant Verification across all N bonds
    max_dirty_parity_err = float(np.max(np.abs(jit_out[:, 2] - (jit_out[:, 0] + jit_out[:, 1]))))
    assert max_dirty_parity_err < 1e-12, f"Dirty parity violated: {max_dirty_parity_err}"
    assert np.all(jit_out[:, 6] > 0.0), "Convexity must be strictly positive"

    report = {
        "status": "PASS",
        "bonds_evaluated": args.bonds,
        "jit_kernel_seconds": round(jit_elapsed, 6),
        "jit_throughput_bonds_per_sec": int(args.bonds / jit_elapsed),
        "end_to_end_seconds": round(total_elapsed, 4),
        "single_bond_latency_us": {
            "p50": round(float(np.percentile(lat_arr, 50)), 2),
            "p95": round(float(np.percentile(lat_arr, 95)), 2),
            "p99": round(float(np.percentile(lat_arr, 99)), 2),
        },
        "invariants": {
            "max_dirty_clean_accrued_error": max_dirty_parity_err,
            "all_positive_convexity": bool(np.all(jit_out[:, 6] > 0.0)),
            "all_finite_ytm": bool(np.all(np.isfinite(jit_out[:, 3]))),
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

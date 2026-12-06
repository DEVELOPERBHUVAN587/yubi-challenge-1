from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time
from datetime import date
import numpy as np

from src.kernels import price_batch_parallel_jit, price_batch_serial_jit
from src.models import (
    BondTermSheet,
    BusinessDayConvention,
    DayCountConvention,
    DemandBid,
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


def run_csv_pipeline(csv_dir: Path, output_dir: Path, curve: YieldCurve, engine: BondPricingEngine) -> dict:
    """Load sample CSV term sheets, validate rows, price deterministically, and write CSV output."""
    bonds_file = csv_dir / "bonds.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    out_csv = output_dir / "pricing_results.csv"

    priced_rows: list[dict[str, object]] = []
    skipped_errors: list[str] = []

    with bonds_file.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for line_no, row in enumerate(reader, start=2):
            try:
                bond = BondTermSheet(
                    bond_id=row["bond_id"].strip(),
                    face_value=float(row["face_value"]),
                    coupon_rate=float(row["coupon_rate"]),
                    issue_date=date.fromisoformat(row["issue_date"].strip()),
                    maturity_date=date.fromisoformat(row["maturity_date"].strip()),
                    settlement_date=date.fromisoformat(row["settlement_date"].strip()),
                    frequency=int(row["frequency"]),
                    day_count=DayCountConvention(row["day_count"].strip()),
                    bdc=BusinessDayConvention(row["bdc"].strip()),
                    stub_type=StubType(row["stub_type"].strip()),
                    credit_spread=float(row.get("credit_spread", 0.0)),
                )
                mkt_px_str = row.get("market_clean_price", "").strip()
                mkt_px = float(mkt_px_str) if mkt_px_str else None
                res = engine.price_bond(bond, curve, market_clean_price=mkt_px)
                priced_rows.append(
                    {
                        "bond_id": res.bond_id,
                        "clean_price": round(res.clean_price, 6),
                        "accrued_interest": round(res.accrued_interest, 6),
                        "dirty_price": round(res.dirty_price, 6),
                        "ytm": round(res.ytm, 8),
                        "z_spread": round(res.z_spread, 8),
                        "macaulay_duration": round(res.macaulay_duration, 6),
                        "modified_duration": round(res.modified_duration, 6),
                        "effective_duration": round(res.effective_duration, 6),
                        "convexity": round(res.convexity, 6),
                        "dv01": round(res.dv01, 6),
                        "arc_price_elasticity": round(res.arc_price_elasticity_of_demand, 6),
                    }
                )
            except Exception as exc:
                skipped_errors.append(f"{bonds_file.name}:{line_no}: {exc}")

    if priced_rows:
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(priced_rows[0].keys()))
            writer.writeheader()
            writer.writerows(priced_rows)

    return {
        "csv_quotes_priced": len(priced_rows),
        "csv_invalid_rows_skipped": len(skipped_errors),
        "output_file": str(out_csv),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Yubi Bond Pricing Engine Benchmark")
    parser.add_argument("--bonds", type=int, default=100_000, help="Number of bonds to price")
    parser.add_argument("--csv-dir", type=str, default="data/sample", help="Sample CSV directory")
    parser.add_argument("--output-dir", type=str, default="output", help="Output CSV directory")
    args = parser.parse_args()

    curve = YieldCurve(
        tenors=(0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0),
        spot_rates=(0.0640, 0.0652, 0.0665, 0.0680, 0.0692, 0.0710, 0.0722, 0.0735, 0.0748, 0.0755),
    )
    engine = BondPricingEngine()

    warmup_bonds = build_sample_portfolio(16)
    _ = engine.price_portfolio_batch(warmup_bonds, curve, parallel=False)
    _ = engine.price_portfolio_batch(warmup_bonds, curve, parallel=True)

    single_samples = build_sample_portfolio(1_000)
    latencies_us: list[float] = []
    for b in single_samples:
        t0 = time.perf_counter_ns()
        _ = engine.price_bond(b, curve)
        latencies_us.append((time.perf_counter_ns() - t0) / 1_000.0)
    lat_arr = np.array(latencies_us, dtype=np.float64)

    portfolio = build_sample_portfolio(args.bonds)
    t_prep_start = time.perf_counter()
    _ = engine.price_portfolio_batch(portfolio, curve, parallel=True)
    total_elapsed = time.perf_counter() - t_prep_start

    prepared = [engine._prepare_bond_arrays(b, curve) for b in portfolio]
    max_cf = max(item[0].shape[0] for item in prepared)
    n = len(portfolio)
    cf_m = np.zeros((n, max_cf), dtype=np.float64)
    tau_m = np.zeros((n, max_cf), dtype=np.float64)
    t_m = np.zeros((n, max_cf), dtype=np.float64)
    rf_df_m = np.zeros((n, max_cf), dtype=np.float64)
    spreads = np.empty(n, dtype=np.float64)
    counts = np.empty(n, dtype=np.int64)
    freqs = np.empty(n, dtype=np.int64)
    acc = np.empty(n, dtype=np.float64)
    q0 = np.full(n, 1_000_000.0, dtype=np.float64)
    p0 = np.full(n, 100.0, dtype=np.float64)
    eta = np.full(n, 1.85, dtype=np.float64)

    for idx, (b, (cfs, taus, ts, rf_dfs, a)) in enumerate(zip(portfolio, prepared)):
        m = cfs.shape[0]
        cf_m[idx, :m] = cfs
        tau_m[idx, :m] = taus
        t_m[idx, :m] = ts
        rf_df_m[idx, :m] = rf_dfs
        spreads[idx] = b.credit_spread
        counts[idx] = m
        freqs[idx] = b.frequency
        acc[idx] = a

    t_ser_start = time.perf_counter()
    serial_out = price_batch_serial_jit(
        cf_m, tau_m, t_m, rf_df_m, spreads, counts, freqs, acc, q0, p0, eta
    )
    serial_elapsed = time.perf_counter() - t_ser_start

    t_par_start = time.perf_counter()
    parallel_out = price_batch_parallel_jit(
        cf_m, tau_m, t_m, rf_df_m, spreads, counts, freqs, acc, q0, p0, eta
    )
    parallel_elapsed = time.perf_counter() - t_par_start

    max_dirty_parity_err = float(np.max(np.abs(parallel_out[:, 2] - (parallel_out[:, 0] + parallel_out[:, 1]))))
    max_thread_diff = float(np.max(np.abs(parallel_out - serial_out)))
    assert max_dirty_parity_err < 1e-12, f"Dirty parity violated: {max_dirty_parity_err}"
    assert max_thread_diff < 1e-14, f"Serial vs Parallel mismatch: {max_thread_diff}"
    assert np.all(parallel_out[:, 8] > 0.0), "Convexity must be strictly positive"

    demand_fit = engine.calibrate_demand_curve(
        [DemandBid(99.0, 6100.0), DemandBid(100.0, 5080.0), DemandBid(101.0, 4150.0)],
        issue_size=5000.0,
    )

    csv_summary = {}
    csv_path = Path(args.csv_dir)
    if (csv_path / "bonds.csv").exists():
        csv_summary = run_csv_pipeline(csv_path, Path(args.output_dir), curve, engine)

    report = {
        "status": "PASS",
        "bonds_evaluated": args.bonds,
        "serial_jit_seconds": round(serial_elapsed, 6),
        "serial_throughput_bonds_per_sec": int(args.bonds / serial_elapsed),
        "parallel_jit_seconds": round(parallel_elapsed, 6),
        "parallel_throughput_bonds_per_sec": int(args.bonds / parallel_elapsed),
        "end_to_end_seconds": round(total_elapsed, 4),
        "single_bond_latency_us": {
            "p50": round(float(np.percentile(lat_arr, 50)), 2),
            "p95": round(float(np.percentile(lat_arr, 95)), 2),
            "p99": round(float(np.percentile(lat_arr, 99)), 2),
        },
        "demand_clearing_sample": {
            "elasticity_b": round(demand_fit.elasticity_b, 4),
            "r_squared": round(demand_fit.r_squared, 6),
            "clearing_price": round(demand_fit.clearing_price, 4),
        },
        "csv_pipeline": csv_summary,
        "invariants": {
            "max_dirty_clean_accrued_error": max_dirty_parity_err,
            "serial_vs_parallel_max_diff": max_thread_diff,
            "all_positive_convexity": bool(np.all(parallel_out[:, 8] > 0.0)),
            "all_finite_ytm": bool(np.all(np.isfinite(parallel_out[:, 3]))),
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
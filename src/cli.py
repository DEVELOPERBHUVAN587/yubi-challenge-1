from __future__ import annotations

import argparse
from datetime import date
import json
import sys

from src.api import DEFAULT_CURVE
from src.kernels import price_from_yield_jit
from src.models import BondTermSheet, BusinessDayConvention, DayCountConvention
from src.pricer import BondPricingEngine
from src.schedule import generate_cash_flow_schedule


def _add_bond_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--bond-id", default="YUBI-CLI-01")
    p.add_argument("--face-value", type=float, default=100.0)
    p.add_argument("--coupon", type=float, default=0.075)
    p.add_argument("--issue", default="2024-01-15")
    p.add_argument("--maturity", default="2031-01-15")
    p.add_argument("--settlement", default="2026-12-07")
    p.add_argument("--frequency", type=int, default=2)
    p.add_argument("--day-count", default="30/360")
    p.add_argument("--bdc", default="MODIFIED_FOLLOWING")
    p.add_argument("--spread", type=float, default=0.0045)


def _bond_from_args(args: argparse.Namespace) -> BondTermSheet:
    return BondTermSheet(
        bond_id=args.bond_id,
        face_value=args.face_value,
        coupon_rate=args.coupon,
        issue_date=date.fromisoformat(args.issue),
        maturity_date=date.fromisoformat(args.maturity),
        settlement_date=date.fromisoformat(args.settlement),
        frequency=args.frequency,
        day_count=DayCountConvention(args.day_count),
        bdc=BusinessDayConvention(args.bdc),
        credit_spread=args.spread,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="yubi-bond", description="Yubi High-Precision Bond Engine CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_price = sub.add_parser("price", help="Price a bond from benchmark curve")
    _add_bond_args(p_price)

    p_yield = sub.add_parser("yield", help="Solve YTM, Z-spread, and Greeks from observed clean price")
    _add_bond_args(p_yield)
    p_yield.add_argument("--clean-price", type=float, required=True)

    p_sched = sub.add_parser("schedule", help="Generate deterministic cash-flow schedule")
    _add_bond_args(p_sched)

    p_stress = sub.add_parser("stress", help="Run parallel yield-shift stress ladder (-200..+200 bps)")
    _add_bond_args(p_stress)

    p_batch = sub.add_parser("batch", help="Normalize and price a CSV bond file with two-pass Z-spread imputation")
    p_batch.add_argument("--input", required=True)
    p_batch.add_argument("--output", default="output/cli_batch_priced.csv")

    p_bench = sub.add_parser("benchmark", help="Run high-throughput batch benchmark")
    p_bench.add_argument("--bonds", type=int, default=20_000)

    p_serve = sub.add_parser("serve", help="Launch interactive Web Workstation & REST API")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    engine = BondPricingEngine()

    if args.command == "price":
        res = engine.price_bond(_bond_from_args(args), DEFAULT_CURVE)
        print(json.dumps(res.__dict__, indent=2))
        return 0

    if args.command == "yield":
        res = engine.price_bond(_bond_from_args(args), DEFAULT_CURVE, market_clean_price=args.clean_price)
        print(json.dumps(res.__dict__, indent=2))
        return 0

    if args.command == "schedule":
        bond = _bond_from_args(args)
        flows, acc, w = generate_cash_flow_schedule(bond)
        payload = {
            "bond_id": bond.bond_id,
            "accrued_interest": acc,
            "first_period_weight": w,
            "cash_flows": [
                {
                    "accrual_start": cf.accrual_start.isoformat(),
                    "accrual_end": cf.accrual_end.isoformat(),
                    "payment_date": cf.payment_date.isoformat(),
                    "year_fraction": cf.year_fraction,
                    "coupon_amount": cf.coupon_amount,
                    "principal_amount": cf.principal_amount,
                    "total_cash_flow": cf.total_cash_flow,
                }
                for cf in flows
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "stress":
        bond = _bond_from_args(args)
        base = engine.price_bond(bond, DEFAULT_CURVE)
        cfs, taus, _, _, acc = engine._prepare_bond_arrays(bond, DEFAULT_CURVE)
        shocks = [-200, -100, -50, 0, 50, 100, 200]
        ladder = []
        for bps in shocks:
            y_shock = base.ytm + bps * 1e-4
            dirty_s = float(price_from_yield_jit(cfs, taus, bond.frequency, y_shock))
            ladder.append(
                {
                    "shock_bps": bps,
                    "ytm": round(y_shock, 8),
                    "clean_price": round(dirty_s - acc, 6),
                    "dirty_price": round(dirty_s, 6),
                    "pnl": round(dirty_s - base.dirty_price, 6),
                }
            )
        print(json.dumps({"bond_id": bond.bond_id, "base_ytm": base.ytm, "ladder": ladder}, indent=2))
        return 0

    if args.command == "batch":
        import csv
        from pathlib import Path
        from scripts.import_real_dataset import normalize_external_row, run_adapter_rows

        with Path(args.input).open("r", encoding="utf-8-sig", newline="") as f:
            rows = [normalize_external_row(r) for r in csv.DictReader(f)]
        summary = run_adapter_rows(rows, Path(args.output))
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "benchmark":
        from src.benchmark import main as bench_main

        sys.argv = ["src.benchmark", "--bonds", str(args.bonds)]
        bench_main()
        return 0

    if args.command == "serve":
        import uvicorn

        uvicorn.run("src.api:app", host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())


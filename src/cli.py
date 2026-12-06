from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import date
import json
from pathlib import Path
import subprocess
import sys

from src.api import DEFAULT_CURVE
from src.curve import bootstrap_spot_curve_from_par_yields
from src.models import (
    BondTermSheet,
    BusinessDayConvention,
    DayCountConvention,
)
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
    p.add_argument("--ex-interest-days", type=int, default=0)
    p.add_argument("--market-clean-price", type=float, default=None)


def _build_bond(args: argparse.Namespace) -> BondTermSheet:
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
        ex_interest_days=args.ex_interest_days,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="yubi-bond-engine",
        description="Deterministic JIT-accelerated fixed-income pricing & risk CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_price = sub.add_parser("price", help="Compute full clean/dirty price, yields, spreads, Greeks, and elasticity")
    _add_bond_args(p_price)

    p_yield = sub.add_parser("yield", help="Solve YTM, YTW, Z-spread, and G-spread from clean price or curve")
    _add_bond_args(p_yield)

    p_sched = sub.add_parser("schedule", help="Generate future coupon and principal cash-flow schedule")
    _add_bond_args(p_sched)

    p_stress = sub.add_parser("stress", help="Run +/- 200 bps parallel yield-shift P&L ladder")
    _add_bond_args(p_stress)

    p_carry = sub.add_parser("carry", help="Compute horizon carry and curve roll-down attribution")
    _add_bond_args(p_carry)
    p_carry.add_argument("--horizon-days", type=int, default=90)

    p_boot = sub.add_parser("bootstrap", help="Bootstrap continuous spot curve from benchmark par yields")
    p_boot.add_argument("--tenors", default="0.5,1,2,3,5,7,10")
    p_boot.add_argument("--par-yields", default="0.064,0.0655,0.0675,0.069,0.071,0.0725,0.074")
    p_boot.add_argument("--frequency", type=int, default=2)

    p_batch = sub.add_parser("batch", help="Normalize and price a CSV bond file with two-pass Z-spread imputation")
    p_batch.add_argument("--input", required=True)
    p_batch.add_argument("--output", default="output/cli_batch_priced.csv")

    p_bench = sub.add_parser("benchmark", help="Run multi-core CSR JIT throughput and invariant benchmark")
    p_bench.add_argument("--bonds", type=int, default=20000)

    p_serve = sub.add_parser("serve", help="Launch FastAPI REST service and interactive Web Workstation")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    engine = BondPricingEngine()

    if args.command == "price":
        bond = _build_bond(args)
        res = engine.price_bond(bond, DEFAULT_CURVE, market_clean_price=args.market_clean_price)
        print(json.dumps(asdict(res), indent=2))
        return 0

    if args.command == "yield":
        bond = _build_bond(args)
        res = engine.price_bond(bond, DEFAULT_CURVE, market_clean_price=args.market_clean_price)
        print(json.dumps({
            "bond_id": res.bond_id,
            "clean_price": res.clean_price,
            "dirty_price": res.dirty_price,
            "ytm": res.ytm,
            "yield_to_worst": res.yield_to_worst,
            "z_spread": res.z_spread,
            "g_spread": res.g_spread,
        }, indent=2))
        return 0

    if args.command == "schedule":
        bond = _build_bond(args)
        flows, accrued, first_w = generate_cash_flow_schedule(bond)
        print(json.dumps({
            "bond_id": bond.bond_id,
            "accrued_interest": accrued,
            "first_period_weight": first_w,
            "cash_flows": [
                {
                    "accrual_start": cf.accrual_start.isoformat(),
                    "accrual_end": cf.accrual_end.isoformat(),
                    "payment_date": cf.payment_date.isoformat(),
                    "year_fraction": cf.year_fraction,
                    "coupon_rate": cf.coupon_rate,
                    "coupon_amount": cf.coupon_amount,
                    "principal_amount": cf.principal_amount,
                    "total_cash_flow": cf.total_cash_flow,
                }
                for cf in flows
            ],
        }, indent=2))
        return 0

    if args.command == "stress":
        bond = _build_bond(args)
        base = engine.price_bond(bond, DEFAULT_CURVE, market_clean_price=args.market_clean_price)
        ladder = []
        for bps in (-200, -100, -50, -25, 0, 25, 50, 100, 200):
            shocked_bond = BondTermSheet(
                bond_id=bond.bond_id,
                face_value=bond.face_value,
                coupon_rate=bond.coupon_rate,
                issue_date=bond.issue_date,
                maturity_date=bond.maturity_date,
                settlement_date=bond.settlement_date,
                frequency=bond.frequency,
                day_count=bond.day_count,
                bdc=bond.bdc,
                credit_spread=base.z_spread + bps * 1e-4,
                ex_interest_days=bond.ex_interest_days,
            )
            s_res = engine.price_bond(shocked_bond, DEFAULT_CURVE)
            ladder.append({
                "shift_bps": bps,
                "dirty_price": s_res.dirty_price,
                "clean_price": s_res.clean_price,
                "ytm": s_res.ytm,
                "pnl": s_res.dirty_price - base.dirty_price,
            })
        print(json.dumps({"bond_id": bond.bond_id, "base_dirty_price": base.dirty_price, "ladder": ladder}, indent=2))
        return 0

    if args.command == "carry":
        bond = _build_bond(args)
        rep = engine.compute_carry_and_rolldown(
            bond, DEFAULT_CURVE, horizon_days=args.horizon_days, market_clean_price=args.market_clean_price
        )
        print(json.dumps(asdict(rep), indent=2))
        return 0

    if args.command == "bootstrap":
        tenors = [float(x) for x in args.tenors.split(",")]
        pars = [float(x) for x in args.par_yields.split(",")]
        c = bootstrap_spot_curve_from_par_yields(tenors, pars, frequency=args.frequency)
        print(json.dumps({"tenors": list(c.tenors), "spot_rates": list(c.spot_rates)}, indent=2))
        return 0

    if args.command == "batch":
        from scripts.import_real_dataset import normalize_external_row, run_adapter_rows

        with Path(args.input).open("r", encoding="utf-8-sig", newline="") as f:
            rows = [normalize_external_row(r) for r in csv.DictReader(f)]
        summary = run_adapter_rows(rows, Path(args.output))
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "benchmark":
        res = subprocess.run([sys.executable, "-m", "src.benchmark", "--bonds", str(args.bonds)])
        return res.returncode

    if args.command == "serve":
        import uvicorn

        uvicorn.run("src.api:app", host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

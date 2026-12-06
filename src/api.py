from __future__ import annotations

from datetime import date
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from src.errors import InvalidTermSheetError
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from src.models import (
    BondTermSheet,
    BusinessDayConvention,
    DayCountConvention,
    DemandBid,
    StubType,
    YieldCurve,
)
from src.pricer import BondPricingEngine
from src.schedule import generate_cash_flow_schedule

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="Yubi Wealth High-Precision Bond Pricing Engine",
    version="1.3.0",
    description="Deterministic JIT-accelerated bond valuation, KRD, Z-spread, and demand elasticity API.",
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

DEFAULT_CURVE = YieldCurve(
    tenors=(0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0),
    spot_rates=(0.0640, 0.0652, 0.0665, 0.0680, 0.0692, 0.0710, 0.0722, 0.0735, 0.0748, 0.0755),
)
ENGINE = BondPricingEngine()


class CurvePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tenors: list[float] = Field(default_factory=lambda: list(DEFAULT_CURVE.tenors))
    spot_rates: list[float] = Field(default_factory=lambda: list(DEFAULT_CURVE.spot_rates))


class BondRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bond_id: str = "YUBI-CORP-2031"
    face_value: float = 100.0
    coupon_rate: float = 0.075
    issue_date: date = date(2024, 1, 15)
    maturity_date: date = date(2031, 1, 15)
    settlement_date: date = date(2026, 12, 7)
    frequency: int = 2
    day_count: DayCountConvention = DayCountConvention.THIRTY_360_US
    bdc: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    stub_type: StubType = StubType.REGULAR
    credit_spread: float = 0.0045
    market_clean_price: float | None = None
    demand_elasticity_param: float = 1.85
    ex_interest_days: int = 0
    call_schedule: list[tuple[date, float]] = Field(default_factory=list)
    curve: CurvePayload | None = None


class BidItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    price: float
    quantity: float


class DemandClearingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bids: list[BidItem]
    issue_size: float


def _build_bond_and_curve(req: BondRequest) -> tuple[BondTermSheet, YieldCurve]:
    curve = (
        YieldCurve(tuple(req.curve.tenors), tuple(req.curve.spot_rates))
        if req.curve is not None
        else DEFAULT_CURVE
    )
    bond = BondTermSheet(
        bond_id=req.bond_id,
        face_value=req.face_value,
        coupon_rate=req.coupon_rate,
        issue_date=req.issue_date,
        maturity_date=req.maturity_date,
        settlement_date=req.settlement_date,
        frequency=req.frequency,
        day_count=req.day_count,
        bdc=req.bdc,
        stub_type=req.stub_type,
        credit_spread=req.credit_spread,
        demand_elasticity_param=req.demand_elasticity_param,
        ex_interest_days=req.ex_interest_days,
        call_schedule=tuple(req.call_schedule),
    )
    return bond, curve


@app.get("/", include_in_schema=False)
def workstation_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "engine": "yubi-bond-pricing-engine"}


@app.post("/api/v1/price")
def price_bond_endpoint(req: BondRequest) -> dict[str, object]:
    try:
        bond, curve = _build_bond_and_curve(req)
        res = ENGINE.price_bond(bond, curve, market_clean_price=req.market_clean_price)
        return {
            "bond_id": res.bond_id,
            "clean_price": res.clean_price,
            "accrued_interest": res.accrued_interest,
            "dirty_price": res.dirty_price,
            "ytm": res.ytm,
            "yield_to_worst": res.yield_to_worst,
            "g_spread": res.g_spread,
            "z_spread": res.z_spread,
            "macaulay_duration": res.macaulay_duration,
            "modified_duration": res.modified_duration,
            "effective_duration": res.effective_duration,
            "convexity": res.convexity,
            "effective_convexity": res.effective_convexity,
            "dv01": res.dv01,
            "price_elasticity_of_demand": res.price_elasticity_of_demand,
            "arc_price_elasticity_of_demand": res.arc_price_elasticity_of_demand,
            "yield_elasticity_of_price": res.yield_elasticity_of_price,
            "demand_quantity": res.demand_quantity,
        }
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/schedule")
def schedule_endpoint(req: BondRequest) -> dict[str, object]:
    try:
        bond, curve = _build_bond_and_curve(req)
        flows, accrued, first_w = generate_cash_flow_schedule(bond)
        res = ENGINE.price_bond(bond, curve, market_clean_price=req.market_clean_price)
        return {
            "bond_id": bond.bond_id,
            "clean_price": res.clean_price,
            "accrued_interest": accrued,
            "dirty_price": res.dirty_price,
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
        }
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/risk/key-rate-duration")
def krd_endpoint(req: BondRequest) -> dict[str, object]:
    try:
        bond, curve = _build_bond_and_curve(req)
        krds = ENGINE.compute_key_rate_durations(bond, curve)
        return {
            "bond_id": bond.bond_id,
            "key_rate_durations": krds,
            "sum_krd": sum(krds.values()),
        }
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/demand/clearing-price")
def demand_clearing_endpoint(req: DemandClearingRequest) -> dict[str, float]:
    try:
        bids = [DemandBid(price=b.price, quantity=b.quantity) for b in req.bids]
        report = ENGINE.calibrate_demand_curve(bids, issue_size=req.issue_size)
        return {
            "intercept_a": report.intercept_a,
            "elasticity_b": report.elasticity_b,
            "r_squared": report.r_squared,
            "std_error": report.std_error,
            "ci_95_low": report.ci_95_low,
            "ci_95_high": report.ci_95_high,
            "issue_size": report.issue_size,
            "clearing_price": report.clearing_price,
            "predicted_demand_at_par": report.predicted_demand_at_par,
        }
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/demand/auction-clear")
def auction_clear_endpoint(req: DemandClearingRequest) -> dict[str, float]:
    try:
        bids = [DemandBid(price=b.price, quantity=b.quantity) for b in req.bids]
        report = ENGINE.clear_order_book(bids, issue_size=req.issue_size)
        return {
            "clearing_price": report.clearing_price,
            "total_demand": report.total_demand,
            "issue_size": report.issue_size,
            "bid_to_cover": report.bid_to_cover,
            "marginal_allocation_ratio": report.marginal_allocation_ratio,
            "local_arc_elasticity": report.local_arc_elasticity,
        }
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class ParBootstrapRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tenors: list[float]
    par_yields: list[float]
    frequency: int = 2
    settlement_date: date | None = None
    maturity_dates: list[date] | None = None


class BatchPriceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bonds: list[BondRequest]
    parallel: bool = True


@app.post("/api/v1/curve/bootstrap")
def bootstrap_curve_endpoint(req: ParBootstrapRequest) -> dict[str, object]:
    from src.curve import bootstrap_spot_curve_from_par_yields

    try:
        curve = bootstrap_spot_curve_from_par_yields(
            req.tenors,
            req.par_yields,
            frequency=req.frequency,
            settlement_date=req.settlement_date,
            maturity_dates=req.maturity_dates,
        )
        return {"tenors": list(curve.tenors), "spot_rates": list(curve.spot_rates)}
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/batch/price")
def batch_price_endpoint(req: BatchPriceRequest) -> dict[str, object]:
    try:
        items = [_build_bond_and_curve(b)[0] for b in req.bonds]
        mat = ENGINE.price_portfolio_batch(items, DEFAULT_CURVE, parallel=req.parallel)
        return {
            "count": len(items),
            "results": [
                {
                    "bond_id": b.bond_id,
                    "clean_price": 0.0 if abs(float(mat[i, 0])) < 1e-14 else float(mat[i, 0]),
                    "accrued_interest": 0.0 if abs(float(mat[i, 1])) < 1e-14 else float(mat[i, 1]),
                    "dirty_price": 0.0 if abs(float(mat[i, 2])) < 1e-14 else float(mat[i, 2]),
                    "ytm": 0.0 if abs(float(mat[i, 3])) < 1e-14 else float(mat[i, 3]),
                    "z_spread": 0.0 if abs(float(mat[i, 4])) < 1e-14 else float(mat[i, 4]),
                    "modified_duration": float(mat[i, 6]),
                    "convexity": float(mat[i, 8]),
                    "dv01": float(mat[i, 10]),
                }
                for i, b in enumerate(items)
            ],
        }
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class CarryRequest(BondRequest):
    horizon_days: int = 90


class CsvIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    csv_text: str


@app.get("/api/v1/curve/default")
def default_curve_endpoint() -> dict[str, object]:
    from src.curve import discount_factor

    tenors = list(DEFAULT_CURVE.tenors)
    spots = list(DEFAULT_CURVE.spot_rates)
    dfs = [discount_factor(DEFAULT_CURVE, t, 0.0) for t in tenors]
    fwds: list[float] = []
    for i, t in enumerate(tenors):
        if i == 0:
            fwds.append(spots[0])
        else:
            dt = tenors[i] - tenors[i - 1]
            fwds.append((spots[i] * tenors[i] - spots[i - 1] * tenors[i - 1]) / dt)
    return {"tenors": tenors, "spot_rates": spots, "forward_rates": fwds, "discount_factors": dfs}


@app.post("/api/v1/risk/carry-rolldown")
def carry_rolldown_endpoint(req: CarryRequest) -> dict[str, object]:
    try:
        bond, curve = _build_bond_and_curve(req)
        rep = ENGINE.compute_carry_and_rolldown(
            bond, curve, horizon_days=req.horizon_days, market_clean_price=req.market_clean_price
        )
        return {
            "bond_id": rep.bond_id,
            "horizon_days": rep.horizon_days,
            "initial_dirty_price": rep.initial_dirty_price,
            "coupon_income": rep.coupon_income,
            "pull_to_par_carry": rep.pull_to_par_carry,
            "total_carry": rep.total_carry,
            "roll_down_pnl": rep.roll_down_pnl,
            "total_expected_pnl": rep.total_expected_pnl,
            "annualized_carry_and_roll_bps": rep.annualized_carry_and_roll_bps,
        }
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/portfolio/ingest-csv")
def portfolio_ingest_csv_endpoint(req: CsvIngestRequest) -> dict[str, object]:
    import csv
    import io
    from scripts.import_real_dataset import normalize_external_row
    from src.ingest import price_records_two_pass

    try:
        reader = csv.DictReader(io.StringIO(req.csv_text))
        rows = [normalize_external_row(r) for r in reader]
        results, rejected, digest = price_records_two_pass(rows, DEFAULT_CURVE, ENGINE)
        quoted_ids = {r["bond_id"] for r in rows if str(r.get("market_clean_price", "")).strip() != ""}
        return {
            "priced_count": len(results),
            "rejected_count": len(rejected),
            "sha256_digest": digest,
            "rejected": rejected,
            "results": [
                {
                    "bond_id": r.bond_id,
                    "pricing_mode": "MARKET_QUOTE" if r.bond_id in quoted_ids else "PEER_IMPUTED_Z",
                    "clean_price": r.clean_price,
                    "accrued_interest": r.accrued_interest,
                    "dirty_price": r.dirty_price,
                    "ytm": r.ytm,
                    "z_spread": r.z_spread,
                    "modified_duration": r.modified_duration,
                    "dv01": r.dv01,
                }
                for r in results
            ],
        }
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except InvalidTermSheetError as exc:
        return JSONResponse(status_code=422, content={"detail": str(exc), "errors": list(exc.errors)})
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


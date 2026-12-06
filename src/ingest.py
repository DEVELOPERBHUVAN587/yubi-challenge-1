from __future__ import annotations

from datetime import date
import hashlib
import json
import math
import statistics
from typing import Any

from src.models import (
    BondTermSheet,
    BusinessDayConvention,
    DayCountConvention,
    PricingResult,
    StubType,
    YieldCurve,
)
from src.pricer import BondPricingEngine

_FREQ_ALIASES: dict[str, int] = {
    "0": 0,
    "ZERO": 0,
    "ZCB": 0,
    "1": 1,
    "ANNUAL": 1,
    "2": 2,
    "SEMI": 2,
    "SEMI-ANNUAL": 2,
    "SEMIANNUAL": 2,
    "4": 4,
    "QUARTERLY": 4,
    "12": 12,
    "MONTHLY": 12,
}

_DC_ALIASES: dict[str, DayCountConvention] = {
    "30/360": DayCountConvention.THIRTY_360_US,
    "30/360 US": DayCountConvention.THIRTY_360_US,
    "30E/360": DayCountConvention.THIRTY_E_360,
    "ACT/360": DayCountConvention.ACT_360,
    "ACT/365": DayCountConvention.ACT_365F,
    "ACT/365F": DayCountConvention.ACT_365F,
    "ACT/ACT": DayCountConvention.ACT_ACT_ICMA,
    "ACT/ACT-ICMA": DayCountConvention.ACT_ACT_ICMA,
    "ACT/ACT-SEBI": DayCountConvention.ACT_ACT_SEBI,
}


def _pick(row: dict[str, Any], *keys: str, default: Any = None) -> Any:
    lowered = {str(k).strip().lower(): v for k, v in row.items()}
    for key in keys:
        if key in lowered and lowered[key] not in (None, ""):
            return lowered[key]
    return default


def screen_market_quote(row: dict[str, Any], max_age_days: int = 5) -> tuple[float | None, str | None]:
    """
    Validate market quote fields (clean_price, bid/ask, quote_age_days).
    Returns (clean_price, rejection_reason). Unquoted rows return (None, None).
    """
    raw_bid = _pick(row, "bid_price", "bid", default=None)
    raw_ask = _pick(row, "ask_price", "ask", default=None)
    if raw_bid is not None and raw_ask is not None:
        bid_v, ask_v = float(raw_bid), float(raw_ask)
        if not (math.isfinite(bid_v) and math.isfinite(ask_v)) or bid_v <= 0.0 or ask_v <= 0.0:
            return None, "NON_POSITIVE_BID_ASK"
        if bid_v > ask_v:
            return None, "CROSSED_MARKET"

    raw_age = _pick(row, "quote_age_days", "age_days", default=None)
    if raw_age is not None and int(raw_age) > max_age_days:
        return None, "STALE_QUOTE"

    raw_mkt = _pick(row, "market_clean_price", "clean_price", "price", default=None)
    if raw_mkt is None:
        return None, None

    px = float(str(raw_mkt).strip())
    if not math.isfinite(px) or px <= 0.0:
        return None, "NON_POSITIVE_PRICE"
    if px < 5.0 or px > 500.0:
        return None, "OUTLIER_PRICE"
    return px, None


def normalize_bond_record(row: dict[str, Any]) -> tuple[BondTermSheet, float | None]:
    """
    Parse heterogeneous CSV/JSON bond records with header aliases, string frequency labels,
    and automatic percent-to-decimal / bps-to-decimal unit scaling.
    """
    bond_id = str(_pick(row, "bond_id", "isin", "id", "ticker")).strip()
    face_value = float(_pick(row, "face_value", "par", "notional", default=100.0))

    raw_coupon = float(_pick(row, "coupon_rate", "coupon"))
    coupon_rate = raw_coupon / 100.0 if abs(raw_coupon) > 1.0 else raw_coupon

    issue_date = date.fromisoformat(str(_pick(row, "issue_date", "issue")).strip())
    maturity_date = date.fromisoformat(str(_pick(row, "maturity_date", "maturity")).strip())
    settlement_date = date.fromisoformat(str(_pick(row, "settlement_date", "settlement")).strip())

    raw_freq = str(_pick(row, "frequency", "freq", default="2")).strip().upper()
    if raw_freq not in _FREQ_ALIASES:
        raise ValueError(f"Unrecognized coupon frequency: {raw_freq}")
    frequency = _FREQ_ALIASES[raw_freq]

    raw_dc = str(_pick(row, "day_count", "daycount", "convention", default="30/360")).strip().upper()
    day_count = _DC_ALIASES.get(raw_dc) or DayCountConvention(raw_dc)

    raw_bdc = str(_pick(row, "bdc", "business_day_convention", default="MODIFIED_FOLLOWING")).strip().upper()
    bdc = BusinessDayConvention(raw_bdc)

    raw_stub = str(_pick(row, "stub_type", "stub", default="REGULAR")).strip().upper()
    stub_type = StubType(raw_stub)

    raw_spread = float(_pick(row, "credit_spread", "spread", default=0.0))
    credit_spread = raw_spread / 10_000.0 if abs(raw_spread) > 1.0 else raw_spread

    market_clean_price, reject_reason = screen_market_quote(row)
    if reject_reason is not None:
        raise ValueError(f"Rejected quote ({reject_reason})")

    ex_days = int(_pick(row, "ex_interest_days", default=0))
    raw_mat_bdc = _pick(row, "maturity_bdc", default=None)
    maturity_bdc = BusinessDayConvention(str(raw_mat_bdc).strip().upper()) if raw_mat_bdc else None
    rating = str(_pick(row, "rating", "credit_rating", default="UNRATED")).strip().upper()

    bond = BondTermSheet(
        bond_id=bond_id,
        face_value=face_value,
        coupon_rate=coupon_rate,
        issue_date=issue_date,
        maturity_date=maturity_date,
        settlement_date=settlement_date,
        frequency=frequency,
        day_count=day_count,
        bdc=bdc,
        stub_type=stub_type,
        credit_spread=credit_spread,
        maturity_bdc=maturity_bdc,
        ex_interest_days=ex_days,
        rating=rating,
    )
    return bond, market_clean_price


def price_records_two_pass(
    records: list[dict[str, Any]],
    curve: YieldCurve,
    engine: BondPricingEngine,
) -> tuple[list[PricingResult], list[dict[str, str]], str]:
    """
    Two-pass institutional valuation pipeline:
      Pass 1: Screen quotes and price quoted instruments to extract peer-rating Z-spreads.
      Pass 2: Impute rating-peer median Z-spread for unquoted instruments and compute deterministic SHA-256 digest.
    """
    quoted_items: list[tuple[int, BondTermSheet, float]] = []
    unquoted_items: list[tuple[int, BondTermSheet]] = []
    rejected: list[dict[str, str]] = []

    for idx, row in enumerate(records):
        try:
            bond, mkt_px = normalize_bond_record(row)
            if mkt_px is not None:
                quoted_items.append((idx, bond, mkt_px))
            else:
                unquoted_items.append((idx, bond))
        except Exception as exc:
            rejected.append({"row": str(idx), "bond_id": str(row.get("bond_id", "")), "reason": str(exc)})

    results_by_idx: dict[int, PricingResult] = {}
    spreads_by_rating: dict[str, list[float]] = {}

    for idx, bond, mkt_px in quoted_items:
        res = engine.price_bond(bond, curve, market_clean_price=mkt_px)
        results_by_idx[idx] = res
        spreads_by_rating.setdefault(bond.rating, []).append(res.z_spread)

    peer_median_spread = {
        rating: float(statistics.median(vals))
        for rating, vals in spreads_by_rating.items()
        if vals
    }

    for idx, bond in unquoted_items:
        imputed_spread = peer_median_spread.get(bond.rating, bond.credit_spread)
        imputed_bond = BondTermSheet(
            bond_id=bond.bond_id,
            face_value=bond.face_value,
            coupon_rate=bond.coupon_rate,
            issue_date=bond.issue_date,
            maturity_date=bond.maturity_date,
            settlement_date=bond.settlement_date,
            frequency=bond.frequency,
            day_count=bond.day_count,
            bdc=bond.bdc,
            stub_type=bond.stub_type,
            step_up_schedule=bond.step_up_schedule,
            amortization_schedule=bond.amortization_schedule,
            credit_spread=imputed_spread,
            base_demand_units=bond.base_demand_units,
            reference_price=bond.reference_price,
            demand_elasticity_param=bond.demand_elasticity_param,
            maturity_bdc=bond.maturity_bdc,
            ex_interest_days=bond.ex_interest_days,
            rating=bond.rating,
        )
        results_by_idx[idx] = engine.price_bond(imputed_bond, curve)

    ordered_results = [results_by_idx[i] for i in sorted(results_by_idx)]
    canonical = json.dumps(
        [
            {
                "bond_id": r.bond_id,
                "clean": round(r.clean_price, 10),
                "dirty": round(r.dirty_price, 10),
                "ytm": round(r.ytm, 10),
                "z_spread": round(r.z_spread, 10),
            }
            for r in ordered_results
        ],
        sort_keys=True,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return ordered_results, rejected, digest

from __future__ import annotations

from datetime import date
import math
import numpy as np
from fastapi.testclient import TestClient
from hypothesis import given, settings, strategies as st

from src.api import app
from src.benchmark import build_sample_portfolio
from src.daycount import year_fraction
from src.kernels import price_batch_parallel_jit, price_from_yield_jit, price_from_z_spread_jit
from src.models import (
    BondTermSheet,
    BusinessDayConvention,
    DayCountConvention,
    DemandBid,
    YieldCurve,
)
from src.pricer import BondPricingEngine
from src.schedule import adjust_business_day, generate_cash_flow_schedule

CURVE = YieldCurve(
    tenors=(0.5, 1.0, 2.0, 5.0, 10.0, 30.0),
    spot_rates=(0.060, 0.062, 0.065, 0.070, 0.073, 0.075),
)


def test_dirty_clean_accrued_identity() -> None:
    engine = BondPricingEngine()
    bond = BondTermSheet(
        bond_id="INV-01",
        face_value=100.0,
        coupon_rate=0.075,
        issue_date=date(2024, 3, 15),
        maturity_date=date(2030, 3, 15),
        settlement_date=date(2026, 6, 10),
        frequency=2,
        day_count=DayCountConvention.THIRTY_360_US,
    )
    res = engine.price_bond(bond, CURVE)
    assert math.isclose(res.dirty_price, res.clean_price + res.accrued_interest, abs_tol=1e-12)


def test_par_bond_identity_on_coupon_date() -> None:
    engine = BondPricingEngine()
    coupon = 0.0725
    flat_r = 2.0 * math.log(1.0 + coupon / 2.0)
    flat_curve = YieldCurve(tenors=(1.0, 5.0, 10.0), spot_rates=(flat_r, flat_r, flat_r))

    bond = BondTermSheet(
        bond_id="PAR-01",
        face_value=100.0,
        coupon_rate=coupon,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        settlement_date=date(2026, 1, 15),
        frequency=2,
        day_count=DayCountConvention.THIRTY_360_US,
        bdc=BusinessDayConvention.UNADJUSTED,
    )
    par_res = engine.price_bond(bond, flat_curve, market_clean_price=100.0)
    assert math.isclose(par_res.accrued_interest, 0.0, abs_tol=1e-13)
    assert math.isclose(par_res.dirty_price, 100.0, abs_tol=1e-13)
    assert math.isclose(par_res.ytm, coupon, abs_tol=1e-12)


def test_ytm_and_z_spread_round_trip_parity() -> None:
    engine = BondPricingEngine()
    bond = BondTermSheet(
        bond_id="ZSPREAD-01",
        face_value=100.0,
        coupon_rate=0.0825,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2031, 1, 15),
        settlement_date=date(2026, 7, 15),
        frequency=2,
        day_count=DayCountConvention.ACT_365F,
    )
    res = engine.price_bond(bond, CURVE, market_clean_price=103.25)
    cfs, taus, t_years, rf_dfs, _ = engine._prepare_bond_arrays(bond, CURVE)

    recomputed_ytm_dirty = float(price_from_yield_jit(cfs, taus, bond.frequency, res.ytm))
    recomputed_z_dirty = float(price_from_z_spread_jit(cfs, t_years, rf_dfs, res.z_spread))

    assert math.isclose(recomputed_ytm_dirty, res.dirty_price, abs_tol=1e-11)
    assert math.isclose(recomputed_z_dirty, res.dirty_price, abs_tol=1e-11)


def test_negative_yield_convergence() -> None:
    engine = BondPricingEngine()
    bond = BondTermSheet(
        bond_id="NEG-YTM-01",
        face_value=100.0,
        coupon_rate=0.04,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
        settlement_date=date(2026, 7, 1),
        frequency=2,
        day_count=DayCountConvention.ACT_365F,
    )
    res = engine.price_bond(bond, CURVE, market_clean_price=118.50)
    assert res.ytm < 0.0
    assert res.z_spread < 0.0


def test_price_yield_monotonicity_and_positive_convexity() -> None:
    engine = BondPricingEngine()
    bond = BondTermSheet(
        bond_id="MONO-01",
        face_value=100.0,
        coupon_rate=0.08,
        issue_date=date(2024, 5, 1),
        maturity_date=date(2034, 5, 1),
        settlement_date=date(2026, 11, 15),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    p_low_y = engine.price_bond(bond, YieldCurve((1.0, 10.0), (0.04, 0.04)))
    p_mid_y = engine.price_bond(bond, YieldCurve((1.0, 10.0), (0.07, 0.07)))
    p_high_y = engine.price_bond(bond, YieldCurve((1.0, 10.0), (0.11, 0.11)))

    assert p_low_y.dirty_price > p_mid_y.dirty_price > p_high_y.dirty_price
    assert p_mid_y.convexity > 0.0
    assert p_mid_y.effective_convexity > 0.0
    assert math.isclose(p_mid_y.effective_duration, p_mid_y.macaulay_duration, rel_tol=5e-3)


def test_thirty_360_february_leap_year_edge_case() -> None:
    yf_eom = year_fraction(date(2024, 2, 29), date(2025, 2, 28), DayCountConvention.THIRTY_360_US)
    assert math.isclose(yf_eom, 1.0, abs_tol=1e-14)

    yf_partial = year_fraction(date(2024, 2, 29), date(2025, 2, 27), DayCountConvention.THIRTY_360_US)
    assert math.isclose(yf_partial, 357.0 / 360.0, abs_tol=1e-14)


def test_modified_following_month_end_roll() -> None:
    rolled = adjust_business_day(date(2026, 10, 31), BusinessDayConvention.MODIFIED_FOLLOWING)
    assert rolled == date(2026, 10, 30)


def test_step_up_and_amortizing_principal_conservation() -> None:
    bond = BondTermSheet(
        bond_id="AMORT-STEP-01",
        face_value=100.0,
        coupon_rate=0.05,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2028, 1, 15),
        settlement_date=date(2025, 1, 15),
        frequency=1,
        bdc=BusinessDayConvention.UNADJUSTED,
        step_up_schedule=((date(2027, 1, 15), 0.075),),
        amortization_schedule=((date(2026, 1, 15), 0.25), (date(2027, 1, 15), 0.25)),
    )
    flows, _, _ = generate_cash_flow_schedule(bond)
    assert len(flows) == 3
    assert math.isclose(sum(cf.principal_amount for cf in flows), 100.0, abs_tol=1e-12)
    assert math.isclose(flows[2].coupon_rate, 0.075, abs_tol=1e-12)


def test_empirical_demand_curve_and_clearing_price() -> None:
    engine = BondPricingEngine()
    bids = [
        DemandBid(price=98.0, quantity=7200.0),
        DemandBid(price=100.0, quantity=5000.0),
        DemandBid(price=102.0, quantity=3500.0),
    ]
    report = engine.calibrate_demand_curve(bids, issue_size=5000.0)
    assert report.elasticity_b < -1.0
    assert report.r_squared > 0.99
    assert math.isclose(report.clearing_price, 100.0, abs_tol=0.15)
    assert report.ci_95_low < report.elasticity_b < report.ci_95_high


def test_serial_vs_parallel_batch_exact_determinism() -> None:
    engine = BondPricingEngine()
    portfolio = build_sample_portfolio(250)
    serial_res = engine.price_portfolio_batch(portfolio, CURVE, parallel=False)
    parallel_res = engine.price_portfolio_batch(portfolio, CURVE, parallel=True)
    assert np.allclose(serial_res, parallel_res, rtol=0.0, atol=1e-14)


def test_csr_vs_dense_batch_parity() -> None:
    engine = BondPricingEngine()
    portfolio = build_sample_portfolio(120)
    csr_res = engine.price_portfolio_batch(portfolio, CURVE, parallel=True)

    prepared = [engine._prepare_bond_arrays(b, CURVE, use_decimal=False) for b in portfolio]
    max_cf = max(item[0].shape[0] for item in prepared)
    n = len(portfolio)
    cf_m = np.zeros((n, max_cf), dtype=np.float64)
    tau_m = np.zeros((n, max_cf), dtype=np.float64)
    t_m = np.zeros((n, max_cf), dtype=np.float64)
    rf_df_m = np.zeros((n, max_cf), dtype=np.float64)
    spreads = np.array([b.credit_spread for b in portfolio], dtype=np.float64)
    counts = np.array([item[0].shape[0] for item in prepared], dtype=np.int64)
    freqs = np.array([b.frequency for b in portfolio], dtype=np.int64)
    acc = np.array([item[4] for item in prepared], dtype=np.float64)
    q0 = np.array([b.base_demand_units for b in portfolio], dtype=np.float64)
    p0 = np.array([b.reference_price for b in portfolio], dtype=np.float64)
    eta = np.array([b.demand_elasticity_param for b in portfolio], dtype=np.float64)

    for idx, (cfs, taus, ts, rf_dfs, _) in enumerate(prepared):
        m = cfs.shape[0]
        cf_m[idx, :m] = cfs
        tau_m[idx, :m] = taus
        t_m[idx, :m] = ts
        rf_df_m[idx, :m] = rf_dfs

    dense_res = price_batch_parallel_jit(
        cf_m, tau_m, t_m, rf_df_m, spreads, counts, freqs, acc, q0, p0, eta
    )
    assert np.allclose(csr_res, dense_res, rtol=0.0, atol=1e-14)


def test_sebi_preceding_redemption_and_ex_interest_window() -> None:
    bond = BondTermSheet(
        bond_id="SEBI-EXINT-01",
        face_value=100.0,
        coupon_rate=0.08,
        issue_date=date(2025, 10, 31),
        maturity_date=date(2026, 10, 31),
        settlement_date=date(2026, 10, 20),
        frequency=2,
        day_count=DayCountConvention.ACT_365F,
        bdc=BusinessDayConvention.FOLLOWING,
        maturity_bdc=BusinessDayConvention.PRECEDING,
        ex_interest_days=15,
    )
    flows, accrued, _ = generate_cash_flow_schedule(bond)
    assert len(flows) == 1
    assert flows[0].payment_date == date(2026, 10, 30)
    assert accrued < 0.0
    assert math.isclose(flows[0].coupon_amount, 0.0, abs_tol=1e-14)
    assert math.isclose(flows[0].principal_amount, 100.0, abs_tol=1e-14)


def test_thirty_360_us_w_zero_stub_and_deep_discount_long_tenor() -> None:
    engine = BondPricingEngine()
    stub_bond = BondTermSheet(
        bond_id="W0-STUB-01",
        face_value=100.0,
        coupon_rate=0.07,
        issue_date=date(2026, 1, 31),
        maturity_date=date(2026, 7, 31),
        settlement_date=date(2026, 7, 30),
        frequency=2,
        day_count=DayCountConvention.THIRTY_360_US,
    )
    stub_res = engine.price_bond(stub_bond, CURVE)
    assert math.isfinite(stub_res.ytm)

    long_bond = BondTermSheet(
        bond_id="LONG-DISTRESSED-40Y",
        face_value=100.0,
        coupon_rate=0.01,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2064, 1, 15),
        settlement_date=date(2026, 7, 15),
        frequency=12,
        day_count=DayCountConvention.THIRTY_360_US,
    )
    long_res = engine.price_bond(long_bond, CURVE, market_clean_price=12.50)
    assert math.isfinite(long_res.ytm)
    assert long_res.ytm > 0.05


def test_fastapi_endpoints_and_validation() -> None:
    client = TestClient(app)
    health_resp = client.get("/health")
    assert health_resp.status_code == 200

    price_resp = client.post("/api/v1/price", json={"bond_id": "API-TEST-01", "coupon_rate": 0.075})
    assert price_resp.status_code == 200
    body = price_resp.json()
    assert math.isclose(body["dirty_price"], body["clean_price"] + body["accrued_interest"], abs_tol=1e-12)

    clear_resp = client.post(
        "/api/v1/demand/clearing-price",
        json={
            "bids": [{"price": 99.0, "quantity": 6100}, {"price": 101.0, "quantity": 4150}],
            "issue_size": 5000,
        },
    )
    assert clear_resp.status_code == 200
    assert 99.0 < clear_resp.json()["clearing_price"] < 101.0


@settings(max_examples=150, deadline=None)
@given(
    coupon=st.floats(min_value=0.0, max_value=0.18),
    years=st.integers(min_value=1, max_value=25),
    freq=st.sampled_from([0, 1, 2, 4]),
    conv=st.sampled_from(list(DayCountConvention)),
    spread=st.floats(min_value=0.0, max_value=0.08),
)
def test_property_based_pricing_invariants(
    coupon: float,
    years: int,
    freq: int,
    conv: DayCountConvention,
    spread: float,
) -> None:
    engine = BondPricingEngine()
    bond = BondTermSheet(
        bond_id="PROP-BOND",
        face_value=100.0,
        coupon_rate=0.0 if freq == 0 else coupon,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2026 + years, 1, 15),
        settlement_date=date(2026, 6, 15),
        frequency=freq,
        day_count=conv,
        credit_spread=spread,
    )
    res = engine.price_bond(bond, CURVE)
    cfs, taus, _, _, _ = engine._prepare_bond_arrays(bond, CURVE)
    recomputed_dirty = float(price_from_yield_jit(cfs, taus, bond.frequency, res.ytm))

    assert math.isclose(res.dirty_price, res.clean_price + res.accrued_interest, abs_tol=1e-11)
    assert math.isclose(recomputed_dirty, res.dirty_price, abs_tol=1e-11)
    assert math.isclose(res.z_spread, spread, abs_tol=1e-11)
    assert res.convexity > 0.0
    assert res.dirty_price > 0.0
    assert math.isfinite(res.ytm)

    dy = 1e-6
    p_up = float(price_from_yield_jit(cfs, taus, bond.frequency, res.ytm + dy))
    p_dn = float(price_from_yield_jit(cfs, taus, bond.frequency, res.ytm - dy))
    fd_mod_dur = (p_dn - p_up) / (2.0 * res.dirty_price * dy)
    assert math.isclose(res.modified_duration, fd_mod_dur, rel_tol=1e-6)


def test_sebi_corporate_act_act_leap_year_rule() -> None:
    from src.ingest import normalize_bond_record

    leap_yf = year_fraction(
        date(2024, 1, 15),
        date(2024, 4, 15),
        DayCountConvention.ACT_ACT_SEBI,
        ref_start=date(2024, 1, 15),
        ref_end=date(2024, 7, 15),
    )
    non_leap_yf = year_fraction(
        date(2025, 1, 15),
        date(2025, 4, 15),
        DayCountConvention.ACT_ACT_SEBI,
        ref_start=date(2025, 1, 15),
        ref_end=date(2025, 7, 15),
    )
    assert math.isclose(leap_yf, 91.0 / 366.0, abs_tol=1e-14)
    assert math.isclose(non_leap_yf, 90.0 / 365.0, abs_tol=1e-14)

    bond, mkt_px = normalize_bond_record(
        {
            "isin": "INE001A07011",
            "par": "1000",
            "coupon": "7.85",
            "issue": "2024-01-15",
            "maturity": "2029-01-15",
            "settlement": "2026-07-15",
            "freq": "SEMI-ANNUAL",
            "convention": "ACT/ACT-SEBI",
            "spread": "45",
            "clean_price": "101.25",
        }
    )
    assert bond.bond_id == "INE001A07011"
    assert math.isclose(bond.coupon_rate, 0.0785, abs_tol=1e-14)
    assert math.isclose(bond.credit_spread, 0.0045, abs_tol=1e-14)
    assert bond.day_count == DayCountConvention.ACT_ACT_SEBI
    assert math.isclose(mkt_px or 0.0, 101.25, abs_tol=1e-14)


def test_discrete_order_book_dutch_auction_clearing() -> None:
    engine = BondPricingEngine()
    bids = [
        DemandBid(price=100.50, quantity=2000.0),
        DemandBid(price=100.00, quantity=4000.0),
        DemandBid(price=99.50, quantity=4000.0),
    ]
    report = engine.clear_order_book(bids, issue_size=5000.0)
    assert math.isclose(report.clearing_price, 100.00, abs_tol=1e-12)
    assert math.isclose(report.bid_to_cover, 2.0, abs_tol=1e-12)
    assert math.isclose(report.marginal_allocation_ratio, 0.75, abs_tol=1e-12)
    assert report.local_arc_elasticity < 0.0


def test_two_pass_quote_screening_and_peer_z_spread_imputation() -> None:
    from src.ingest import price_records_two_pass

    engine = BondPricingEngine()
    records = [
        {"bond_id": "AAA-1", "rating": "AAA", "coupon": "7.50", "issue": "2024-01-15", "maturity": "2030-01-15", "settlement": "2026-07-15", "clean_price": "101.20"},
        {"bond_id": "AAA-2", "rating": "AAA", "coupon": "7.80", "issue": "2024-01-15", "maturity": "2031-01-15", "settlement": "2026-07-15"},
        {"bond_id": "BAD-3", "rating": "AA", "coupon": "8.00", "issue": "2024-01-15", "maturity": "2029-01-15", "settlement": "2026-07-15", "bid": "101.50", "ask": "101.00", "clean_price": "101.25"},
    ]
    results, rejected, digest = price_records_two_pass(records, CURVE, engine)
    assert len(results) == 2 and len(rejected) == 1
    assert "CROSSED_MARKET" in rejected[0]["reason"]
    assert math.isclose(results[1].z_spread, results[0].z_spread, abs_tol=1e-12)
    assert len(digest) == 64


def test_cli_subcommands_and_split_static_ui(capsys) -> None:
    from src.cli import main as cli_main

    assert cli_main(["price", "--coupon", "0.075"]) == 0
    assert '"clean_price"' in capsys.readouterr().out
    assert cli_main(["stress", "--coupon", "0.075"]) == 0
    assert '"ladder"' in capsys.readouterr().out

    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200


def test_decimal_vs_fast_float_schedule_parity() -> None:
    engine = BondPricingEngine()
    bond = BondTermSheet(
        bond_id="DEC-FLT-PARITY",
        face_value=100.0,
        coupon_rate=0.0785,
        issue_date=date(2023, 2, 28),
        maturity_date=date(2033, 2, 28),
        settlement_date=date(2026, 8, 17),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_SEBI,
        amortization_schedule=((date(2028, 2, 28), 0.25), (date(2030, 2, 28), 0.25)),
    )
    cfs_d, taus_d, _, _, acc_d = engine._prepare_bond_arrays(bond, CURVE, use_decimal=True)
    cfs_f, taus_f, _, _, acc_f = engine._prepare_bond_arrays(bond, CURVE, use_decimal=False)
    assert np.allclose(cfs_d, cfs_f, rtol=0.0, atol=1e-13)
    assert np.allclose(taus_d, taus_f, rtol=0.0, atol=1e-14)
    assert math.isclose(acc_d, acc_f, abs_tol=1e-13)


def test_key_rate_durations_sum_to_effective_duration() -> None:
    engine = BondPricingEngine()
    bond = BondTermSheet(
        bond_id="KRD-SUM-01",
        face_value=100.0,
        coupon_rate=0.075,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2032, 1, 15),
        settlement_date=date(2026, 7, 15),
        frequency=2,
        day_count=DayCountConvention.ACT_365F,
    )
    res = engine.price_bond(bond, CURVE)
    krds = engine.compute_key_rate_durations(bond, CURVE)
    assert math.isclose(sum(krds.values()), res.effective_duration, rel_tol=1e-3)


def test_callable_bond_yield_to_worst_and_new_endpoints() -> None:
    engine = BondPricingEngine()
    bond = BondTermSheet(
        bond_id="CALLABLE-NCD-01",
        face_value=100.0,
        coupon_rate=0.095,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2032, 1, 15),
        settlement_date=date(2026, 7, 15),
        frequency=2,
        call_schedule=((date(2028, 1, 15), 100.0), (date(2030, 1, 15), 100.0)),
    )
    res = engine.price_bond(bond, CURVE, market_clean_price=105.0)
    assert res.yield_to_worst < res.ytm

    client = TestClient(app)
    assert client.post("/api/v1/schedule", json={"coupon_rate": 0.075}).status_code == 200
    krd_resp = client.post("/api/v1/risk/key-rate-duration", json={"coupon_rate": 0.075})
    assert krd_resp.status_code == 200
    assert "5Y" in krd_resp.json()["key_rate_durations"]



def test_kaggle_and_nse_external_dataset_adapter(tmp_path) -> None:
    import csv
    from pathlib import Path
    from scripts.import_real_dataset import normalize_external_row, run_adapter_rows

    kaggle_row = normalize_external_row({
        "cusip": "037833AK6",
        "type": "Corporate",
        "coupon": "5.75%",
        "settlement_date": "2026-12-07",
        "maturity": "06/15/2031",
        "price": "98.40",
        "rating": "BBB",
    })
    assert kaggle_row["bond_id"] == "037833AK6"
    assert kaggle_row["day_count"] == "30/360"
    assert kaggle_row["coupon_rate"] == "5.75"
    assert float(kaggle_row["market_clean_price"]) == 98.4

    sample_csv = Path(__file__).resolve().parent.parent / "data" / "kaggle_fixedincome_sample.csv"
    with sample_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    summary = run_adapter_rows(rows, tmp_path / "kaggle_priced.csv")
    assert summary["input_rows"] == 15
    assert summary["priced_count"] == 15
    assert summary["rejected_count"] == 0


def test_quantlib_differential_parity_when_available() -> None:
    import pytest

    ql = pytest.importorskip("QuantLib")
    engine = BondPricingEngine()
    settlement = date(2026, 9, 20)
    ql.Settings.instance().evaluationDate = ql.Date(settlement.day, settlement.month, settlement.year)

    bond = BondTermSheet(
        bond_id="QL-PARITY-01",
        face_value=100.0,
        coupon_rate=0.075,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2031, 1, 15),
        settlement_date=settlement,
        frequency=2,
        day_count=DayCountConvention.THIRTY_360_US,
        bdc=BusinessDayConvention.UNADJUSTED,
    )
    ytm = 0.082
    ql_dc = ql.Thirty360(ql.Thirty360.BondBasis)
    ql_schedule = ql.Schedule(
        ql.Date(15, 1, 2024),
        ql.Date(15, 1, 2031),
        ql.Period(ql.Semiannual),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_bond = ql.FixedRateBond(0, 100.0, ql_schedule, [0.075], ql_dc)
    ql_clean = ql_bond.cleanPrice(ytm, ql_dc, ql.Compounded, ql.Semiannual)
    ql_accrued = ql_bond.accruedAmount()
    ql_mod_dur = ql.BondFunctions.duration(
        ql_bond, ytm, ql_dc, ql.Compounded, ql.Semiannual, ql.Duration.Modified
    )
    ql_conv = ql.BondFunctions.convexity(ql_bond, ytm, ql_dc, ql.Compounded, ql.Semiannual)

    our_res = engine.price_bond(bond, CURVE, market_clean_price=ql_clean)
    assert math.isclose(our_res.accrued_interest, ql_accrued, abs_tol=1e-12)
    assert math.isclose(our_res.ytm, ytm, abs_tol=1e-12)
    assert math.isclose(our_res.modified_duration, ql_mod_dur, abs_tol=1e-11)
    assert math.isclose(our_res.convexity, ql_conv, abs_tol=1e-10)


def test_par_yield_curve_bootstrapping_reprices_par_bonds() -> None:
    from src.curve import bootstrap_spot_curve_from_par_yields

    settle = date(2025, 1, 15)
    maturities = (
        date(2025, 7, 15),
        date(2026, 1, 15),
        date(2027, 1, 15),
        date(2030, 1, 15),
        date(2035, 1, 15),
    )
    tenors = (0.5, 1.0, 2.0, 5.0, 10.0)
    par_rates = (0.0620, 0.0640, 0.0675, 0.0710, 0.0740)
    boot_curve = bootstrap_spot_curve_from_par_yields(
        tenors, par_rates, frequency=2, settlement_date=settle, maturity_dates=maturities
    )

    engine = BondPricingEngine()
    bond_5y = BondTermSheet(
        bond_id="PAR-BOOT-5Y",
        face_value=100.0,
        coupon_rate=0.0710,
        issue_date=settle,
        maturity_date=date(2030, 1, 15),
        settlement_date=settle,
        frequency=2,
        day_count=DayCountConvention.THIRTY_360_US,
        bdc=BusinessDayConvention.UNADJUSTED,
    )
    res = engine.price_bond(bond_5y, boot_curve)
    assert math.isclose(res.clean_price, 100.0, abs_tol=1e-12)
    assert math.isclose(res.ytm, 0.0710, abs_tol=1e-12)


def test_public_api_signed_zero_sanitization_and_cross_os_lf_csv(tmp_path) -> None:
    import hashlib
    from pathlib import Path
    import src
    from scripts.import_real_dataset import build_kaggle_offline_sample, run_adapter_rows

    assert hasattr(src, "BondPricingEngine")
    assert issubclass(src.InvalidTermSheetError, ValueError)

    holidays = src.load_holiday_calendar(
        str(Path(__file__).resolve().parent.parent / "data" / "rbi_nse_holidays_2026_2027.csv")
    )
    assert date(2026, 1, 26) in holidays

    engine = src.BondPricingEngine(holidays=holidays)
    par_bond = src.BondTermSheet(
        bond_id="NO-NEG-ZERO",
        face_value=100.0,
        coupon_rate=0.0652,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2026, 7, 15),
        settlement_date=date(2026, 1, 15),
        frequency=2,
        day_count=src.DayCountConvention.ACT_365F,
        bdc=src.BusinessDayConvention.UNADJUSTED,
    )
    res = engine.price_bond(par_bond, CURVE, market_clean_price=100.0)
    assert str(res.accrued_interest) != "-0.0"
    assert str(res.z_spread) != "-0.0"

    out_csv = tmp_path / "lf_check.csv"
    run_adapter_rows(build_kaggle_offline_sample(), out_csv)
    raw_bytes = out_csv.read_bytes()
    assert b"\r\n" not in raw_bytes
    assert len(hashlib.sha256(raw_bytes).hexdigest()) == 64

    client = TestClient(app)
    boot_resp = client.post("/api/v1/curve/bootstrap", json={"tenors": [0.5, 1.0], "par_yields": [0.062, 0.065]})
    assert boot_resp.status_code == 200
    batch_resp = client.post("/api/v1/batch/price", json={"bonds": [{"coupon_rate": 0.075}, {"coupon_rate": 0.08}]})
    assert batch_resp.status_code == 200 and batch_resp.json()["count"] == 2


def test_carry_rolldown_g_spread_and_workstation_endpoints() -> None:
    from src.cli import main as cli_main

    engine = BondPricingEngine()
    bond = BondTermSheet(
        bond_id="CARRY-TEST-01",
        face_value=100.0,
        coupon_rate=0.0785,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2031, 1, 15),
        settlement_date=date(2026, 12, 7),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_SEBI,
    )
    res = engine.price_bond(bond, CURVE)
    assert res.g_spread > 0.0

    carry = engine.compute_carry_and_rolldown(bond, CURVE, horizon_days=90)
    assert math.isclose(carry.total_carry, carry.coupon_income + carry.pull_to_par_carry, abs_tol=1e-12)
    assert math.isclose(carry.total_expected_pnl, carry.total_carry + carry.roll_down_pnl, abs_tol=1e-12)

    assert cli_main(["carry", "--coupon", "0.0785", "--horizon-days", "90"]) == 0
    assert cli_main(["bootstrap"]) == 0

    client = TestClient(app)
    assert client.get("/api/v1/curve/default").status_code == 200
    assert client.post("/api/v1/risk/carry-rolldown", json={"coupon_rate": 0.0785, "horizon_days": 90}).status_code == 200
    csv_payload = "bond_id,rating,coupon_rate,issue_date,maturity_date,settlement_date,frequency,day_count,market_clean_price\nB1,AAA,0.075,2024-01-15,2031-01-15,2026-12-07,2,30/360,101.0\nB2,AAA,0.078,2024-01-15,2031-01-15,2026-12-07,2,30/360,\n"
    ing = client.post("/api/v1/portfolio/ingest-csv", json={"csv_text": csv_payload})
    assert ing.status_code == 200 and ing.json()["priced_count"] == 2


def test_indian_banking_calendar_and_multi_error_validation() -> None:
    from pathlib import Path
    import pytest
    from src.errors import InvalidTermSheetError
    from src.schedule import build_indian_banking_holidays

    csv_path = str(Path(__file__).resolve().parent.parent / "data" / "rbi_nse_holidays_2026_2027.csv")
    hols = build_indian_banking_holidays([2026], csv_path=csv_path)
    # 2026-01-10 is 2nd Saturday (holiday), 2026-01-17 is 3rd Saturday (working day), 2026-01-26 is Republic Day
    assert date(2026, 1, 10) in hols
    assert date(2026, 1, 17) not in hols
    assert date(2026, 1, 26) in hols

    with pytest.raises(InvalidTermSheetError) as exc_info:
        BondTermSheet(
            bond_id="MULTI-BAD",
            face_value=-100.0,
            coupon_rate=-0.05,
            issue_date=date(2026, 1, 15),
            maturity_date=date(2025, 1, 15),
            settlement_date=date(2026, 1, 15),
            frequency=3,
        )
    assert len(exc_info.value.errors) >= 4

    client = TestClient(app)
    resp = client.post("/api/v1/price", json={"face_value": -10, "coupon_rate": -0.02, "frequency": 3})
    assert resp.status_code == 422
    assert len(resp.json()["errors"]) >= 3


def test_issuer_revenue_maximizing_price_optimization() -> None:
    engine = BondPricingEngine()
    bids = [
        DemandBid(price=100.60, quantity=1200.0),
        DemandBid(price=100.35, quantity=1800.0),
        DemandBid(price=100.10, quantity=2500.0),
        DemandBid(price=99.85, quantity=3000.0),
    ]
    opt = engine.optimize_offering_price(bids, min_price=99.80, max_price=100.65, modified_duration=4.2)
    assert 99.80 <= opt["optimal_offering_price"] <= 100.65
    assert opt["max_expected_proceeds"] > 0.0
    assert opt["demand_pct_change_per_bp_yield"] > 0.0


def test_strict_unknown_api_fields_and_workstation_controls() -> None:
    from pathlib import Path
    client = TestClient(app)
    bad = client.post("/api/v1/price", json={"coupen_rate": 0.08})
    assert bad.status_code == 422
    root = Path(__file__).resolve().parent.parent / "src" / "static"
    html = (root / "index.html").read_text(encoding="utf-8")
    js = (root / "app.js").read_text(encoding="utf-8")
    assert "solveModePrice" in html and "shockTableBody" in html and "btnCopyJson" in html
    assert "curveHover" in js and "pyHover" in js and "renderShockLadder" in js

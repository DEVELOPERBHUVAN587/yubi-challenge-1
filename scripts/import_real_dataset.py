from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timedelta
import json
from pathlib import Path
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.api import DEFAULT_CURVE
from src.ingest import price_records_two_pass
from src.pricer import BondPricingEngine

NULL_TOKENS = {"", "-", "--", "na", "n/a", "nan", "null", "none"}


def _pick(row: dict[str, Any], *keys: str, default: str = "") -> str:
    for k in keys:
        val = row.get(k)
        if val is not None:
            s = str(val).strip()
            if s.lower() not in NULL_TOKENS:
                return s
    return default


def _parse_num(raw: str, default: float = 0.0) -> float:
    cleaned = raw.replace("%", "").replace(",", "").replace("$", "").strip()
    if cleaned.lower() in NULL_TOKENS:
        return default
    return float(cleaned)


def _parse_flex_date(raw: str) -> date:
    s = raw.strip()[:10]
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d-%m-%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return date.fromisoformat(s)


def _infer_market_conventions(
    bond_id: str,
    series: str,
    coupon_val: float,
) -> tuple[str, int, str, int, str]:
    """Infer (day_count, frequency, bdc, ex_interest_days, default_rating) from ISIN / asset class."""
    b_up = bond_id.upper()
    s_up = series.upper()

    if b_up.startswith("IN00") or s_up in ("GS", "SG", "GSEC", "G-SEC", "TB", "TBILL", "T-BILL"):
        if "Z" in b_up[6:9] or "Y" in b_up[6:9] or s_up in ("TB", "TBILL", "T-BILL") or coupon_val == 0.0:
            return ("ACT/365F", 0, "FOLLOWING", 0, "SOV")
        return ("30E/360", 2, "MODIFIED_FOLLOWING", 0, "SOV")

    if b_up.startswith("INE") or s_up in ("NCD", "NC", "DEB", "IN_CORP", "SEBI"):
        return ("ACT/ACT-SEBI", 2, "MODIFIED_FOLLOWING", 15, "AAA")

    if b_up.startswith("XS") or s_up in ("EUROBOND", "REGS", "144A"):
        return ("ACT/360", 2, "MODIFIED_FOLLOWING", 0, "BBB+")

    if "CD" in s_up or coupon_val == 0.0:
        return ("ACT/360", 0 if coupon_val == 0.0 else 2, "MODIFIED_FOLLOWING", 0, "AA")

    return ("30/360", 2, "MODIFIED_FOLLOWING", 0, "AA")


def normalize_external_row(
    raw: dict[str, Any],
    default_settlement: date = date(2026, 12, 7),
    source_tag: str = "",
) -> dict[str, Any]:
    """Normalize Kaggle (fixedincome-dataset, Benchmark Bond Challenge) or NSE CSV rows."""
    row = {str(k).strip().lower(): v for k, v in raw.items() if k is not None}
    bond_id = _pick(row, "bond_id", "isin", "cusip", "symbol", "security", "id", default="KAGGLE-BOND")
    series = _pick(row, "series", "asset_class", "type", "category", "market", default=source_tag)
    coupon_raw = _pick(row, "coupon_rate", "coupon", "coupon_pct", "cpn", "rate", default="0.0")
    coupon_val = _parse_num(coupon_raw, 0.0)

    inf_dc, inf_freq, inf_bdc, inf_ex, inf_rating = _infer_market_conventions(
        bond_id, series, coupon_val
    )

    settle_str = _pick(row, "settlement_date", "settlement", "trade_date", "val_date")
    settle_dt = _parse_flex_date(settle_str) if settle_str else default_settlement

    mat_str = _pick(row, "maturity_date", "maturity", "redemption_date", "mat_date")
    if mat_str:
        mat_dt = _parse_flex_date(mat_str)
    else:
        ttm_years = _parse_num(_pick(row, "time_to_maturity", "ttm", "tenor_years", default="5.0"), 5.0)
        mat_dt = settle_dt + timedelta(days=max(30, int(round(ttm_years * 365.25))))

    issue_str = _pick(row, "issue_date", "issue", "allotment_date", "dated_date")
    if issue_str:
        issue_dt = _parse_flex_date(issue_str)
    else:
        span_years = max(2, (mat_dt.year - settle_dt.year) + 2)
        issue_year = min(settle_dt.year - 1, mat_dt.year - span_years)
        issue_dt = date(issue_year, mat_dt.month, min(mat_dt.day, 28))

    clean_px_raw = _pick(
        row, "market_clean_price", "clean_price", "trade_price", "price", "last_price", "ltp", "close_price"
    )
    clean_px = str(_parse_num(clean_px_raw)) if clean_px_raw else ""
    rating = _pick(row, "rating", "credit_rating", "sp_rating", "s&p", "moodys_rating", default=inf_rating)
    spread = _pick(row, "credit_spread", "spread", "z_spread", default="0.0045" if rating not in ("SOV", "UST") else "0.0")

    return {
        "bond_id": bond_id,
        "rating": rating,
        "face_value": str(_parse_num(_pick(row, "face_value", "par_value", "notional", default="100.0"), 100.0)),
        "coupon_rate": str(coupon_val),
        "issue_date": issue_dt.isoformat(),
        "maturity_date": mat_dt.isoformat(),
        "settlement_date": settle_dt.isoformat(),
        "frequency": _pick(row, "frequency", "freq", "coupon_frequency", default=str(inf_freq)),
        "day_count": _pick(row, "day_count", "daycount", "basis", default=inf_dc),
        "bdc": _pick(row, "bdc", "business_day_convention", default=inf_bdc),
        "credit_spread": spread,
        "ex_interest_days": _pick(row, "ex_interest_days", "shut_days", default=str(inf_ex)),
        "market_clean_price": clean_px,
        "bid": _pick(row, "bid", "bid_price"),
        "ask": _pick(row, "ask", "ask_price"),
    }


def download_and_collect_kaggle_rows(
    dataset_slug: str,
    max_rows: int = 500,
    settlement_override: date | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Download a public Kaggle dataset via kagglehub and normalize its CSV rows."""
    import kagglehub

    dataset_dir = Path(kagglehub.dataset_download(dataset_slug))
    csv_files = sorted(dataset_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in downloaded Kaggle dataset: {dataset_dir}")

    settle_dt = settlement_override or date(2024, 7, 15)
    normalized: list[dict[str, Any]] = []
    source_files: list[str] = []

    for csv_path in csv_files:
        source_files.append(csv_path.name)
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            for idx, raw in enumerate(csv.DictReader(f)):
                if len(normalized) >= max_rows:
                    break
                row_norm = normalize_external_row(
                    raw, default_settlement=settle_dt, source_tag=csv_path.stem
                )
                if row_norm["bond_id"] == "KAGGLE-BOND":
                    row_norm["bond_id"] = f"{csv_path.stem.upper()}-{idx + 1:04d}"
                normalized.append(row_norm)
        if len(normalized) >= max_rows:
            break

    return normalized, source_files


def build_kaggle_offline_sample() -> list[dict[str, Any]]:
    """Deterministic 15-row Kaggle fixed-income schema sample (Treasuries, Corporates, CDs, Munis)."""
    raw_kaggle_rows = [
        {"cusip": "912828YV6", "type": "Treasury", "coupon": "4.50%", "maturity": "01/15/2031", "price": "90.45", "rating": "UST", "settlement_date": "2024-07-15"},
        {"cusip": "912828ZT0", "type": "Treasury", "coupon": "0.25%", "maturity": "05/31/2025", "price": "96.12", "rating": "UST", "settlement_date": "2024-07-15"},
        {"cusip": "912810TT5", "type": "Treasury", "coupon": "4.125%", "maturity": "08/15/2053", "price": "94.80", "rating": "UST", "settlement_date": "2024-07-15"},
        {"cusip": "037833AK6", "type": "Corporate", "coupon": "2.40%", "maturity": "05/03/2026", "price": "95.85", "rating": "AA+", "settlement_date": "2024-07-15"},
        {"cusip": "594918BW3", "type": "Corporate", "coupon": "2.40%", "maturity": "08/08/2026", "price": "95.40", "rating": "AAA", "settlement_date": "2024-07-15"},
        {"cusip": "459200KA8", "type": "Corporate", "coupon": "3.50%", "maturity": "05/15/2029", "price": "94.10", "rating": "A-", "settlement_date": "2024-07-15"},
        {"cusip": "38141GXS8", "type": "Corporate", "coupon": "4.25%", "maturity": "10/21/2027", "price": "97.65", "rating": "BBB+", "settlement_date": "2024-07-15"},
        {"cusip": "46625HRL6", "type": "Corporate", "coupon": "2.70%", "maturity": "05/18/2026", "price": "95.90", "rating": "A-", "settlement_date": "2024-07-15"},
        {"cusip": "172967LC3", "type": "Corporate", "coupon": "3.20%", "maturity": "10/21/2026", "price": "95.75", "rating": "BBB+", "settlement_date": "2024-07-15"},
        {"cusip": "06051GFS3", "type": "Corporate", "coupon": "3.875%", "maturity": "08/01/2025", "price": "98.55", "rating": "A-", "settlement_date": "2024-07-15"},
        {"cusip": "06051UNQ4", "type": "CD", "coupon": "5.15%", "maturity": "07/15/2025", "price": "100.05", "rating": "AA-", "settlement_date": "2024-07-15"},
        {"cusip": "14042RQM6", "type": "CD", "coupon": "5.05%", "maturity": "01/15/2026", "price": "99.92", "rating": "A+", "settlement_date": "2024-07-15"},
        {"cusip": "64966QCA6", "type": "Municipal", "coupon": "5.00%", "maturity": "08/01/2030", "price": "106.40", "rating": "AA", "settlement_date": "2024-07-15"},
        {"cusip": "13063DGA0", "type": "Municipal", "coupon": "4.00%", "maturity": "04/01/2032", "price": "99.15", "rating": "AA-", "settlement_date": "2024-07-15"},
        {"cusip": "UNQUOTED-AA-1", "type": "Corporate", "coupon": "4.60%", "maturity": "09/15/2029", "price": "", "rating": "AA", "settlement_date": "2024-07-15"},
    ]
    return [normalize_external_row(r, default_settlement=date(2024, 7, 15)) for r in raw_kaggle_rows]


def run_adapter_rows(rows: list[dict[str, Any]], output_csv: Path) -> dict[str, Any]:
    engine = BondPricingEngine()
    results, rejected, digest = price_records_two_pass(rows, DEFAULT_CURVE, engine)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([
            "bond_id", "clean_price", "accrued_interest", "dirty_price",
            "ytm", "z_spread", "modified_duration", "convexity", "dv01",
            "arc_price_elasticity", "demand_quantity",
        ])
        for r in results:
            writer.writerow([
                r.bond_id, f"{r.clean_price:.6f}", f"{r.accrued_interest:.6f}", f"{r.dirty_price:.6f}",
                f"{r.ytm:.8f}", f"{r.z_spread:.8f}", f"{r.modified_duration:.6f}",
                f"{r.convexity:.6f}", f"{r.dv01:.6f}",
                f"{r.arc_price_elasticity_of_demand:.6f}", f"{r.demand_quantity:.2f}",
            ])

    return {
        "input_rows": len(rows),
        "priced_count": len(results),
        "rejected_count": len(rejected),
        "sha256_digest": digest,
        "output_csv": str(output_csv),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Import & price Kaggle/NSE external bond datasets.")
    parser.add_argument("--kaggle-dataset", type=str, default="", help="Kaggle slug, e.g. addarm/fixedincome-dataset")
    parser.add_argument("--max-rows", type=int, default=500, help="Max rows to ingest from Kaggle dataset")
    parser.add_argument("--input", type=Path, default=ROOT_DIR / "data" / "kaggle_fixedincome_sample.csv")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "output" / "kaggle_priced_results.csv")
    parser.add_argument("--generate-sample", action="store_true", help="Write data/kaggle_fixedincome_sample.csv")
    args = parser.parse_args()

    if args.generate_sample:
        sample_rows = build_kaggle_offline_sample()
        args.input.parent.mkdir(parents=True, exist_ok=True)
        with args.input.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(sample_rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(sample_rows)

    if args.kaggle_dataset:
        rows, files = download_and_collect_kaggle_rows(args.kaggle_dataset, max_rows=args.max_rows)
        raw_out = ROOT_DIR / "data" / "kaggle_downloaded_normalized.csv"
        raw_out.parent.mkdir(parents=True, exist_ok=True)
        with raw_out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        summary = run_adapter_rows(rows, args.output)
        summary["kaggle_dataset"] = args.kaggle_dataset
        summary["kaggle_csv_files"] = files
        summary["normalized_csv"] = str(raw_out)
    else:
        with args.input.open("r", encoding="utf-8-sig", newline="") as f:
            rows = [normalize_external_row(r) for r in csv.DictReader(f)]
        summary = run_adapter_rows(rows, args.output)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


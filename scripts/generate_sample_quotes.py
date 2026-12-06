from __future__ import annotations

import csv
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    quotes_path = DATA_DIR / "sample_quotes.csv"
    rows = [
        ["bond_id", "rating", "face_value", "coupon_rate", "issue_date", "maturity_date", "settlement_date", "frequency", "day_count", "bdc", "credit_spread", "market_clean_price"],
        ["INE001A07011", "AAA", "100", "0.0785", "2024-01-15", "2031-01-15", "2026-12-07", "2", "ACT/ACT-SEBI", "MODIFIED_FOLLOWING", "0.0045", "101.42"],
        ["INE001A07029", "AAA", "100", "0.0795", "2024-03-15", "2032-03-15", "2026-12-07", "2", "ACT/ACT-SEBI", "MODIFIED_FOLLOWING", "0.0045", ""],
        ["IN0020230085", "SOV", "100", "0.0718", "2023-08-14", "2033-08-14", "2026-12-07", "2", "30E/360", "MODIFIED_FOLLOWING", "0.0000", "100.18"],
        ["IN002026Z019", "SOV", "100", "0.0000", "2026-06-11", "2027-06-10", "2026-12-07", "0", "ACT/365F", "FOLLOWING", "0.0000", "96.74"],
        ["BAD-QUOTE-01", "AA", "100", "0.0850", "2024-01-15", "2029-01-15", "2026-12-07", "2", "30/360", "MODIFIED_FOLLOWING", "0.0090", "-12.50"],
    ]
    with quotes_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)

    book_path = DATA_DIR / "sample_order_book.json"
    book_payload = {
        "issue_size": 5000.0,
        "bids": [
            {"price": 100.50, "quantity": 2000.0},
            {"price": 100.00, "quantity": 4000.0},
            {"price": 99.50, "quantity": 4000.0},
        ],
    }
    book_path.write_text(json.dumps(book_payload, indent=2), encoding="utf-8")
    print(f"Generated {quotes_path} and {book_path}")


if __name__ == "__main__":
    main()

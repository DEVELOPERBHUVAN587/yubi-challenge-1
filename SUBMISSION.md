# Challenge Submission — High-Precision Bond Pricing Engine (Problem 1)

**Candidate:** Pentapati Leela Vishnu Bhuvan  
**GitHub Handle:** `DEVELOPERBHUVAN587`  
**Repository URL:** `https://github.com/DEVELOPERBHUVAN587/yubi-challenge-1`  
**Target Commit Hash:** 175f1d848c8e39bcb58e36bc645e87c741cbe4c2  

---

## 1. Executive Summary & Submission Compliance

This submission fulfills every functional, mathematical, performance, and reproducibility requirement of **Problem 1: High-Precision Bond Pricing, Risk Sensitivities & Primary Issuance Demand Engine**:

* **Repository & Branch Hygiene:** Public GitHub repository on `main` (`DEVELOPERBHUVAN587/yubi-challenge-1`) with clean modular source layout (`src/`), 30 automated invariant and property-based test suites (`tests/test_invariants.py`), deterministic dependency manifests (`pyproject.toml`, `requirements.txt`), single-command containerization (`Dockerfile`), and verified workstation UI captures (`docs/screenshots/`).
* **Deterministic Reproducibility:** Every benchmark metric, curve bootstrap, schedule fraction, and batch valuation executes deterministically with **zero (`0.0`) drift** between serial and multi-threaded parallel LLVM-JIT execution.
* **Sub-30-Second End-to-End Execution:** `docker run --rm yubi-bond-engine` evaluates **20,000 heterogeneous bonds**, calibrates empirical primary-issuance demand elasticity, executes the CSV quote-screening and peer-imputation pipeline, and validates all invariants in **2.33 – 2.50 seconds**.

---

## 2. Evaluation Rubric Alignment Matrix

| Evaluation Dimension | Problem Requirement | Implementation & Proof |
| :--- | :--- | :--- |
| **1. Financial & Mathematical Correctness** | Exact Clean/Dirty/Accrued pricing ($P_{\text{dirty}} = P_{\text{clean}} + AI$), YTM/YTW root-finding, Z-spread & G-spread inversion, Modified/Macaulay Duration, Convexity, DV01, KRD, and Carry/Roll-Down | `src/pricing.py`, `src/curves.py`, `src/risk.py`. Verified by `test_dirty_clean_accrued_identity` ($\max |\Delta| = 1.421 \times 10^{-14}$), `test_ytm_and_z_spread_round_trip_parity`, `test_price_yield_monotonicity_and_positive_convexity`, `test_key_rate_durations_sum_to_effective_duration`, and QuantLib parity ($< 10^{-12}$). |
| **2. Indian & Global Market Conventions** | SEBI Corporate NCDs (`ACT/ACT-SEBI` leap-year rule, `T-15` record-date ex-interest window, `PRECEDING` redemption), RBI G-Secs (`30E/360`), `30/360 US`, `ACT/365F`, `ACT/360`, `ACT/ACT ICMA`, and RBI/NSE banking holidays (Sundays + 2nd/4th Saturdays) | `src/conventions.py`, `src/schedule.py`, `src/calendar.py`. Verified by `test_sebi_corporate_act_act_leap_year_rule`, `test_sebi_preceding_redemption_and_ex_interest_window`, `test_indian_banking_calendar_and_multi_error_validation`, and `test_thirty_360_february_leap_year_edge_case`. |
| **3. Complex Instrument & Edge-Case Handling** | Zero-coupon bonds, short/long stub periods, step-up coupons, amortizing principal schedules, callable schedules (YTW), negative yields, and deep-discount 30-year tenors | `src/schedule.py`, `src/pricing.py`. Verified by `test_step_up_and_amortizing_principal_conservation`, `test_callable_bond_yield_to_worst_and_new_endpoints`, `test_negative_yield_convergence`, and `test_thirty_360_us_w_zero_stub_and_deep_discount_long_tenor`. |
| **4. Primary Issuance & Demand Elasticity** | Arc price/yield elasticity ($\eta$), log-log OLS demand curve calibration ($\ln Q = a + b \ln P$) with 95% confidence intervals and $R^2$, discrete Dutch auction clearing, and issuer revenue optimization | `src/demand.py`. Verified by `test_empirical_demand_curve_and_clearing_price`, `test_discrete_order_book_dutch_auction_clearing`, and `test_issuer_revenue_maximizing_price_optimization`. |
| **5. High-Throughput Systems Engineering** | Vectorized/JIT batch valuation at institutional scale with strict determinism across threads | `src/jit_batch.py` (Numba CSR sparse LLVM-JIT kernels). Achieves **428,421 – 457,673 bonds/sec** (`0.044 – 0.047 s` for 20,000 bonds) and `118.46 µs` `p50` single-bond latency with **0.0 serial-vs-parallel drift**. |
| **6. Data Hygiene, API & Interactive UI** | Two-pass CSV blotter (crossed/stale quote rejection + rating-peer Z-spread imputation), external NSE/Kaggle adapters, strict REST API validation, and interactive workstation UI | `src/portfolio.py`, `src/adapters.py`, `src/api.py`, `src/static/`. Enforces Pydantic v2 `ConfigDict(extra="forbid")`, multi-error HTTP 422 responses, signed-zero sanitization, and cross-OS LF CSV output. |

---

## 3. Architectural Design & Key Engineering Trade-Offs

### 3.1 Dual-Precision Core (`28-Digit Decimal` Schedule + `CSR LLVM-JIT` Batch)
* **Design Choice:** Cash-flow generation, accrual day-count fractions, and stub adjustments execute in 28-digit `decimal.Decimal` (`src/schedule.py`), while batch discounting packs cash flows into contiguous Compressed Sparse Row (`CSR`) arrays compiled via Numba (`src/jit_batch.py`).
* **Trade-Off & Justification:** Pure `Decimal` prevents cumulative rounding drift across multi-year schedules (`test_decimal_vs_fast_float_schedule_parity`), while `CSR` avoids dense zero-padding waste across mixed-frequency portfolios (zero-coupon vs. monthly/quarterly/semi-annual bonds), delivering **>428,000 bonds/sec** without sacrificing deterministic reduction order (`0.0` drift).

### 3.2 Overflow-Safe Root Finding Across Extreme Yield Regimes
* **Design Choice:** YTM, YTW, and Z-spread solvers (`src/pricing.py`) use adaptive bracketing with log-domain exponent clamping and analytical derivative guards.
* **Trade-Off & Justification:** Naive exponential discounting $\exp(-y \cdot t)$ overflows IEEE-754 `float64` when probing negative yields on 30-year tenors. Clamped bracketing guarantees monotonic convergence (`test_negative_yield_convergence`) without sacrificing double-precision accuracy ($< 10^{-12}$ vs. QuantLib).

### 3.3 Strict Contract Validation & Two-Pass Blotter Screening
* **Design Choice:** Every FastAPI request schema enforces `ConfigDict(extra="forbid")` (`src/api.py`), and domain validation aggregates all field errors in a single HTTP `422` response rather than failing on the first error.
* **Trade-Off & Justification:** Rejecting unknown payload keys prevents silent integration bugs, while multi-error aggregation allows callers and the workstation UI to surface every term-sheet violation in a single round-trip.

---

## 4. Reproducible Verification & Runbook

### 4.1 One-Command Docker Verification (Recommended)

```bash
# Step 1: Build container image (automatically runs all 30 pytest invariants during build)
docker build -t yubi-bond-engine .

# Step 2: Execute default 20,000-bond JIT benchmark, demand calibration, and CSV pipeline (< 3s)
docker run --rm yubi-bond-engine

# Step 3: Launch interactive Fixed-Income Workstation (http://localhost:8000) & Swagger API (/docs)
docker run --rm -p 8000:8000 yubi-bond-engine serve --host 0.0.0.0 --port 8000
```

### 4.2 Local Python Verification (`uv`)

```bash
uv pip install -r requirements.txt
uv run pytest -v
uv run python -m src.cli benchmark --bonds 20000
uv run python -m src.cli serve --host 127.0.0.1 --port 8000
```

---

## 5. Final Verification Telemetry

* **Automated Test Suite:** `30 passed, 0 failed` (`tests/test_invariants.py`, including Hypothesis property-based fuzzing and QuantLib differential parity).
* **Container Benchmark Output (`20,000` bonds):**
  * Parallel LLVM-JIT Throughput: **`428,421 – 457,673 bonds/sec`** (`0.0437 – 0.0467 s`)
  * Serial LLVM-JIT Throughput: **`34,526 bonds/sec`** (`0.5793 s`)
  * Total End-to-End Runtime: **`2.3324 – 2.4996 s`**
  * Single-Bond Latency: **`118.46 µs` (`p50`) / `927.04 µs` (`p95`) / `1180.72 µs` (`p99`)**
  * Serial vs. Parallel Max Drift: **`0.0`**
  * Max Dirty–Clean–Accrued Identity Error: **`1.4210854715202004e-14`**
* **Visual Documentation:** Six workstation UI screenshots committed in `docs/screenshots/` (`01-workstation-dashboard.png` through `06-validation-error.png`) and showcased in `README.md`.

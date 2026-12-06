# Submission

**Problem Number & Title:** Problem 1 – High-Precision Bond Pricing, Risk Sensitivities & Primary Issuance Demand Engine\
**Candidate Name:** Pentapati Leela Vishnu Bhuvan\
**Institution & Roll Identifier:** VIT-AP University | 23BCE7518\
**GitHub Link:** https://github.com/DEVELOPERBHUVAN587/yubi-challenge-23BCE7518\
**Target Commit Hash:** 8813ddc036c81796e39ebd2cfae60ba00224e528
$18813ddc036c81796e39ebd2cfae60ba00224e528

## 1. Problem Definition

Price bonds deterministically and fast: cash flows generated from term-sheet rules
(frequencies, day counts, calendars, stubs, step-ups, amortization, call schedules),
price-yield conversion (YTM/YTW), spreads (Z-spread, G-spread), risk sensitivities
(Modified/Macaulay duration, convexity, DV01, key-rate durations, carry/roll-down),
and primary-issuance demand elasticity with auction clearing.

## 2. Solution Approach with Use Case

A debt-desk analyst runs `docker run --rm yubi-bond-engine`:

1. Values 20,000 heterogeneous bonds in one batch.
2. Screens a CSV quote blotter: crossed quotes and invalid rows are rejected, and
   unquoted bonds get their rating peers' imputed Z-spread.
3. Calibrates the primary-issuance demand curve (log-log OLS with 95% confidence
   intervals and R²), runs Dutch auction clearing, and finds the revenue-maximizing price.
4. Validates all invariants before exiting.

Trade-offs: 28-digit `Decimal` schedules cost speed but remove cumulative rounding
drift; a Numba CSR batch kernel recovers that speed without losing determinism.

## 3. UI Design

**Fixed-Income Workstation**, served at `http://localhost:8000` (Swagger API at `/docs`).
It is plain HTML, CSS and JavaScript in `src/static/`, backed by the FastAPI engine.

* Term-sheet form with presets (SEBI NCD, callable, RBI G-Sec, US Treasury, T-Bill),
  a Reset button, a Price from Curve / Yield from Price switch, and live auto-sync
  on decimal text inputs (immune to mouse-wheel changes).
* Hover crosshairs on the price-yield and spot/forward curves, and click-to-shock on
  the price-yield curve.
* Rate-shock slider and 9-rung ladder comparing exact repricing with the duration +
  convexity Taylor estimate; settlement time-travel slider.
* Key-rate duration chart with coupon/principal cash-flow mix, 90-day carry and
  roll-down tiles, and live projected demand Q(P) and +1 bp demand sensitivity.
* Dutch auction and OLS panel, desk blotter with peer Z-spread imputation, schedule
  tab with CSV export, Copy API JSON, and a light/dark toggle.
* A non-destructive HTTP 422 schema check that leaves the live form untouched.

Six captured screenshots are in `docs/screenshots/` (`01-workstation-dashboard.png`
through `06-validation-error.png`).

## 4. System Architecture & Technical Approach

Layers, bottom up: models/errors, day count/schedule/curve, Numba kernels,
pricer/ingest, CLI/API/benchmark/UI (`src/`).

* **Schedule & accrual:** cash flows, day-count fractions and stubs use 28-digit
  `decimal.Decimal` (`src/schedule.py`), including the Indian banking calendar
  (gazetted RBI/NSE holidays plus Sundays and 2nd/4th Saturdays).
* **Conventions:** `ACT/ACT-SEBI` (leap-year rule, `T-15` record-date ex-interest
  window, `PRECEDING` redemption), `30E/360` for G-Secs, `30/360 US`, `ACT/365F`,
  `ACT/360`, `ACT/ACT ICMA`.
* **Curve:** log-linear spot curve bootstrapped from par yields (`src/curve.py`).
* **Root finding:** YTM, YTW and Z-spread use bracketed Newton with derivative
  guards and exponent clamping, so negative yields on 30-year tenors do not overflow
  `float64`.
* **Batch engine:** cash flows are packed into Compressed Sparse Row arrays and
  valued by Numba LLVM-JIT kernels, avoiding zero-padding across mixed frequencies.
* **Pricing and demand:** `BondPricingEngine` (`src/pricer.py`) holds valuation,
  risk, carry/roll-down, the OLS fit of `ln Q = a + b ln P`, Dutch auction clearing
  and revenue optimization.
* **API:** FastAPI with Pydantic v2 `ConfigDict(extra="forbid")` on every request
  model; all term-sheet errors are returned together in one HTTP 422.

## 5. Invariants, Concurrency & Edge Conditions

Invariants (30 tests in `tests/test_invariants.py`, including Hypothesis property
tests and QuantLib parity on accrued interest, YTM, modified duration and convexity):
dirty = clean + accrued (max error 1.42e-14); YTM and Z-spread round trip; price
strictly decreasing and convex in yield; key-rate durations sum to effective duration;
principal conserved for step-up and amortizing bonds; decimal vs. fast-float schedule
parity; par-curve bootstrap reprices par bonds.

QuantLib tolerances in the test: 1e-12 for accrued interest and YTM, 1e-11 for
modified duration, 1e-10 for convexity.

Concurrency: serial and multi-threaded parallel JIT runs agree with **0.0 drift**
because reduction order is deterministic.

Edge conditions handled: zero-coupon bonds, short/long stubs, step-up coupons,
amortizing principal, callable bonds (YTW), negative yields, deep-discount 30-year
tenors, 29 February under 30/360 variants, crossed quotes and invalid CSV rows,
unknown payload keys, signed-zero output, and cross-OS LF CSV output.

## 6. Empirical Benchmarks

**Docker run, 20,000 heterogeneous bonds** (`docker run --rm yubi-bond-engine`):

* Parallel JIT: 428,421 – 457,673 bonds/s (0.0437 – 0.0467 s)
* Serial JIT: 34,526 bonds/s (0.5793 s)
* End-to-end run: 2.33 – 2.50 s
* Single-bond latency: p50 118.46 µs / p95 927.04 µs / p99 1180.72 µs
* Serial vs. parallel max drift: 0.0
* Max dirty-clean-accrued identity error: 1.42e-14

**Native 10× run, 200,000 bonds** (`uv run python -m src.cli benchmark --bonds 200000`):

* Parallel JIT: 610,811 bonds/s (0.327 s)
* Serial JIT: 78,522 bonds/s (2.547 s)
* End-to-end run: 22.55 s
* Single-bond latency: p50 138.2 µs / p95 1067.63 µs / p99 1839.06 µs
* Serial vs. parallel max drift: 0.0

Hardware: laptop with 12th Gen Intel Core i5-1235U (12 logical cores), Windows 11 Home,
Python 3.12.13, Numba 0.68.1, NumPy 2.5.5. The Docker runs used Docker Desktop on the
same machine (container Python 3.12.16); the 200,000-bond run was native.

## 7. Trade-Off Analysis & Scalability Limits

| Decision | Choice | Cost | Mitigation |
| :--- | :--- | :--- | :--- |
| Schedule arithmetic | 28-digit `Decimal` | Slower than float | Build schedules once, hand float CSR arrays to the JIT kernel |
| Batch layout | CSR sparse arrays | More complex packing code | No zero-padding across mixed frequencies |
| Parallelism | Parallel JIT with fixed reduction order | Less freedom to reorder sums | Serial vs. parallel drift is 0.0 |
| Root finding | Bracketed solver with exponent clamping | Extra guard logic per iteration | No overflow at negative yields on 30-year tenors |

**Bottleneck at 10×.** At 200,000 bonds the parallel JIT kernel takes 0.327 s of a
22.55 s end-to-end run, about 1.5%. Valuation is therefore not the limit; the rest of
the run is spent outside the kernel, most likely in `Decimal` schedule construction
(not yet profiled). The 20,000-bond (Docker) and 200,000-bond (native) runs used
different environments, so the scaling is indicative only. Remediation: cache
schedules by term-sheet hash, since they change only on corporate actions, and build
them in parallel processes.

## 8. AI Assistance Audit Log

Tool: Gemini (Hydrogen), used to generate the engine code, tests, workstation UI,
documentation and the PowerShell patch scripts. I ran, tested and committed every
change. The 30-test suite (Hypothesis property tests, QuantLib parity) and the Docker
build, which runs `pytest`, gated each commit.

**Flaw 1: the demand readout assumed a face value of 100.** The generated
`updateDemandReadout` computed `Q = Q0 · (P/100)^(−η)` with a hardcoded par.
* Diagnosis: with Face Value set to 10 in the workstation, Projected Demand Q(P)
  showed 81,027.9 Cr. Clean price scales with face value, so dividing by 100 inflated
  the result.
* Fix: the ratio now divides by the form's `face_value`, in commit `c035418`.

**Flaw 2: AI-written patch scripts assumed code they had not read and silently did
nothing.** Three cases:
* A regex patch meant to aggregate all term-sheet errors into `InvalidTermSheetError`
  did not apply; the test `test_indian_banking_calendar_and_multi_error_validation`
  failed with a single `ValueError: face_value must be positive`.
* A patch adding `extra="forbid"` targeted class names that did not exist; the
  strict-API test failed with `assert 200 == 422` and the Docker build failed at
  `RUN pytest`.
* A single-quoted PowerShell replacement left a literal `` `n `` in `src/pricer.py`,
  causing a `SyntaxError` at import.
* Fix: each patch was rewritten against the actual file contents (a temporary Python
  script, and a regex over every `BaseModel` class in `src/api.py`), and the tests
  now cover the behaviour.

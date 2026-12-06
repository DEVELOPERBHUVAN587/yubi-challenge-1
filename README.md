<p align="center"><img src="docs/banner.svg" alt="Yubi Fixed-Income Engine" width="100%"></p>

# Yubi Fixed-Income Engine: a high-precision bond pricing & risk engine

Problem 1 of the Yubi Engineering Campus Challenge — by **Pentapati Leela Vishnu Bhuvan** (`DEVELOPERBHUVAN587`).

A deterministic bond pricing, risk sensitivity, and primary-issuance demand engine for Indian and global fixed income. It builds 28-digit `Decimal` cash-flow schedules from SEBI, RBI, and ISDA term-sheet rules, prices bonds from bootstrapped spot curves and solves yields/spreads from prices, screens market quotes with rating-peer imputation, and estimates investor price elasticity of demand from primary book-building order books. A Numba CSR sparse LLVM-JIT batch path evaluates **428,421–457,673 bonds per second** (20,000 bonds in ~45 ms) with **0.0 serial-vs-parallel floating-point drift**.

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12-0f766e?logo=python&logoColor=white" alt="python">
  <img src="https://img.shields.io/badge/FastAPI-REST%20%2B%20UI-14b8a6?logo=fastapi&logoColor=white" alt="fastapi">
  <img src="https://img.shields.io/badge/compute-Numba%20CSR%20LLVM%20JIT-6366f1" alt="numba">
  <img src="https://img.shields.io/badge/tests-30%2F30%20passing-16a34a" alt="tests">
  <img src="https://img.shields.io/badge/docker-ready-0369a1?logo=docker&logoColor=white" alt="docker">
</p>

<p align="center">
  <a href="#-highlights">Highlights</a> ·
  <a href="#-quick-start">Quick start</a> ·
  <a href="#-screenshots">Screenshots</a> ·
  <a href="#run-it-one-command">Run it</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#execution-flow">Flow</a> ·
  <a href="#correctness">Correctness</a> ·
  <a href="#repository-layout">Structure</a>
</p>

## ✨ Highlights

| | |
|---|---|
| 🎯 **Exact** | Cash-flow schedules and accrual fractions computed in 28-digit `decimal.Decimal` |
| 🇮🇳 **Indian market rules** | SEBI `ACT/ACT-SEBI` leap-year rule, `T-15` ex-interest record window, RBI `30E/360` G-Secs, T-Bills, and gazetted RBI/NSE banking holidays |
| ⚡ **Fast** | Contiguous CSR sparse LLVM-JIT (Numba): **428,421–457,673 bonds/s** (20,000 bonds in 0.044–0.047 s) |
| 🧮 **Robust solver** | Overflow-safe Brent/Newton YTM, YTW, and Z-spread solvers supporting negative yields and 30-year deep-discount tenors |
| 📈 **Curves & risk** | Par-yield spot curve bootstrapping, Z-spread, G-spread, Modified/Macaulay Duration, Convexity, DV01, Key-Rate Durations (`0.25Y`–`30Y`), and 90-day Carry & Roll-Down |
| 📊 **Demand & auctions** | Arc price/yield elasticity ($\eta$), log-log OLS demand curve with 95% CI & $R^2$, discrete Dutch auction clearing, and issuer revenue optimization |
| ✅ **Proven** | 30 automated test suites (`pytest` + `Hypothesis` property tests + QuantLib differential parity `< 10⁻¹²`) |
| 🔁 **Reproducible** | Containerized Linux build running `pytest` at build time with `0.0` serial-vs-parallel drift and LF CSV outputs |
| 🖥️ **Workstation UI** | Interactive FastAPI + split HTML/CSS/JS workstation with live auto-sync, chart hover crosshairs, rate-shock ladder, and multi-bond blotter |

## 🚀 Quick start

```bash
git clone https://github.com/DEVELOPERBHUVAN587/yubi-challenge-23BCE7518.git
cd yubi-challenge-23BCE7518
docker build -t yubi-bond-engine .
docker run --rm yubi-bond-engine                                                   # full 20,000-bond benchmark + CSV pipeline
docker run --rm -p 8000:8000 yubi-bond-engine serve --host 0.0.0.0 --port 8000      # Workstation UI on http://localhost:8000
```

<details>
<summary><b>No Docker?</b> (Local Python 3.12 with <code>uv</code> — Windows PowerShell / Linux / macOS)</summary>

```powershell
uv pip install -r requirements.txt
uv run pytest -v                                                       # 30/30 invariant & property tests
uv run python -m src.cli benchmark --bonds 20000                       # 20,000-bond JIT benchmark + CSV output
uv run python -m src.cli serve --host 127.0.0.1 --port 8000            # Workstation UI on http://127.0.0.1:8000
```
</details>

## 📸 Screenshots

<p align="center"><img src="docs/screenshots/01-workstation-dashboard.png" alt="Workstation dashboard" width="100%"></p>
<p align="center"><sub>Yubi Fixed-Income Workstation: SEBI Corporate NCD (<code>ACT/ACT-SEBI</code>, <code>T-15</code> record window) with Price–Yield convexity and Spot/Forward curves</sub></p>

<table>
<tr>
<td width="50%"><b>Key-Rate Duration (0.25Y–30Y) &amp; 90D Carry Attribution</b><br><img src="docs/screenshots/02-risk-krd-carry.png" alt="risk and carry"></td>
<td width="50%"><b>Multi-Bond Desk Blotter &amp; Peer Z-Spread Imputation</b><br><img src="docs/screenshots/03-blotter-schedule.png" alt="blotter"></td>
</tr>
<tr>
<td><b>Callable Bond Yield-to-Worst (YTW)</b> (Yield-from-Price mode)<br><img src="docs/screenshots/04-callable-ytw.png" alt="callable ytw"></td>
<td><b>RBI Sovereign G-Sec</b> (<code>30E/360</code>, zero credit spread)<br><img src="docs/screenshots/05-rbi-gsec.png" alt="rbi gsec"></td>
</tr>
<tr>
<td colspan="2"><b>Strict Schema Guard (<code>HTTP 422</code>):</b> Pydantic v2 <code>ConfigDict(extra="forbid")</code> &amp; multi-rule domain validation<br><img src="docs/screenshots/06-validation-error.png" alt="validation guard" width="100%"></td>
</tr>
</table>

| Panel | What it shows |
|---|---|
| Term sheet | Market presets (`SEBI NCD`, `Callable`, `RBI G-Sec`, `US Treasury`, `364D T-Bill`), `Price from Curve` / `Yield from Price` toggle, decimal inputs with live auto-sync, and `Copy API JSON` |
| KPI cards | Clean price, Institutional Lot (`₹1L`) settlement value, YTM & YTW, Z-Spread & G-Spread, Modified Duration, Convexity, and DV01 |
| Price–yield curve | Dirty/Clean price across `±250 bp` with interactive hover crosshairs and click-to-shock sync |
| Spot vs. Forward curve | Bootstrapped continuous zero curve vs. implied forward curve across tenors (`0.25Y`–`30Y`) |
| Key-Rate Duration & mix | Tenor-bucketed KRDs summing to effective duration, plus Coupon vs. Principal cash-flow mix bar |
| 90-Day Carry & Demand | Coupon income, pull-to-par carry, curve roll-down P&L, arc price elasticity ($\eta$), and projected book demand $Q(P)$ |
| Rate-shock ladder | Interactive `±250 bp` slider and 9-rung table comparing exact repricing $\Delta P$ against 1st-order duration + 2nd-order convexity Taylor $\Delta P$ |
| Settlement time-travel | Scrub settlement date from issue to maturity to observe accrued interest build-up, `T-15` negative ex-interest jumps, and pull-to-par |
| Dutch auction & OLS fit | Uniform-price cut-off clearing, bid-to-cover ratio, marginal pro-rata allocation, and log-log OLS elasticity with 95% CI |
| Desk blotter & schedule | Two-pass CSV quote screening (rejecting crossed bid/ask quotes), rating-peer Z-spread imputation, and 28-digit `Decimal` cash-flow CSV export |

## Run it (one command)

```bash
docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine
```

`docker build` executes all `30/30` `pytest` invariants inside the Linux container, and `docker run --rm yubi-bond-engine` runs the full 20,000-bond benchmark, primary-issuance demand calibration, and CSV blotter pipeline in **~2.5 seconds** (well under the 30-second budget).

To persist `output/pricing_results.csv` onto your host machine:

```powershell
docker run --rm -v "${PWD}/output:/app/output" yubi-bond-engine
```

### What the run prints

```json
{
  "status": "PASS",
  "bonds_evaluated": 20000,
  "serial_jit_seconds": 0.579258,
  "serial_throughput_bonds_per_sec": 34526,
  "parallel_jit_seconds": 0.046683,
  "parallel_throughput_bonds_per_sec": 428421,
  "end_to_end_seconds": 2.4996,
  "single_bond_latency_us": {
    "p50": 118.46,
    "p95": 927.04,
    "p99": 1180.72
  },
  "demand_clearing_sample": {
    "elasticity_b": -19.2566,
    "r_squared": 0.998996,
    "clearing_price": 100.0458
  },
  "csv_pipeline": {
    "csv_quotes_priced": 4,
    "csv_invalid_rows_skipped": 1,
    "output_file": "output/pricing_results.csv"
  },
  "invariants": {
    "max_dirty_clean_accrued_error": 1.4210854715202004e-14,
    "serial_vs_parallel_max_diff": 0.0,
    "all_positive_convexity": true,
    "all_finite_ytm": true
  }
}
```

### Outputs (`./output`)

| File | Contents |
|---|---|
| `output/pricing_results.csv` | Cross-OS LF-terminated valuation report: clean price, dirty price, accrued interest, YTM, Z-spread, G-spread, modified duration, convexity, and DV01 |

## Other commands

```bash
uv run pytest -v                                                     # 30 test suites: SEBI/RBI parity, Hypothesis fuzzing, QuantLib parity
uv run python -m src.cli benchmark --bonds 100000                    # 100,000-bond batch stress benchmark
uv run python -m src.cli price --bond-id INE001A07011 --coupon 0.0785 --issue 2024-01-15 --maturity 2031-01-15 --settle 2026-12-07
uv run python -m src.cli schedule --bond-id INE001A07011 --coupon 0.0785 --issue 2024-01-15 --maturity 2031-01-15 --settle 2026-12-07
uv run python -m src.cli serve --host 127.0.0.1 --port 8000          # HTTP API and Workstation UI on http://127.0.0.1:8000
```

HTTP API (stateless FastAPI with strict `ConfigDict(extra="forbid")` schemas; interactive Swagger docs at `/docs`):

| Method and path | Purpose |
|---|---|
| `GET /` | Workstation UI: term-sheet inspector, convexity & spot curves, KRD, carry, rate shocks, Dutch auction, and blotter |
| `GET /health` | Liveness and engine readiness probe |
| `GET /api/v1/curve/default` | Bootstrapped benchmark spot zero & implied forward curve |
| `POST /api/v1/price` | Term sheet + settlement date + spread or market clean price -> Clean/Dirty/Accrued, YTM, YTW, Z/G-Spreads, Duration, Convexity, DV01 |
| `POST /api/v1/schedule` | Term sheet -> 28-digit `Decimal` cash-flow schedule with holiday rolls & ex-interest flags |
| `POST /api/v1/risk/key-rate-duration` | Term sheet -> tenor-bucketed Key-Rate Durations (`0.25Y`–`30Y`) |
| `POST /api/v1/risk/carry-rolldown` | Term sheet + horizon days -> coupon income, pull-to-par carry, and curve roll-down P&L |
| `POST /api/v1/demand/clearing-price` | Order book bids + issue size -> log-log OLS demand curve, elasticity, and 95% CI |
| `POST /api/v1/demand/auction-clear` | Order book bids + issue size -> discrete uniform-price Dutch auction clearing & marginal allocation |
| `POST /api/v1/portfolio/ingest-csv` | CSV blotter -> two-pass quote screening & rating-peer Z-spread imputation |

Engine errors return **HTTP 422** listing every validation issue simultaneously, not just the first.

## Architecture

```mermaid
flowchart LR
  IN[/"JSON / CSV<br>term sheets, quotes,<br>par curve, order book"/] --> VAL[Strict Validation<br>Pydantic v2 extra=forbid]
  VAL --> SCH[schedule<br>28-digit Decimal flows]
  subgraph core[Core Engine]
    direction TB
    CAL[calendar · conventions] --> SCH
    SCH --> PR[pricing · risk<br>YTM/YTW, KRD, Carry]
    SCH --> CU[curves<br>bootstrap, Z-spread]
    SCH --> JIT[jit_batch<br>Numba CSR LLVM-JIT]
    PRT[portfolio · adapters] --> CU
  end
  PR & CU & JIT --> OUT[cli · FastAPI + Workstation UI · CSV/JSON]
  DEM[demand<br>OLS elasticity & Dutch auction] --> OUT
```

```mermaid
sequenceDiagram
  participant U as Browser (Workstation UI)
  participant A as FastAPI /api/v1/*
  participant E as Pricing & Risk Engine
  U->>A: Term sheet + settlement + spread or market price
  A->>E: Validate all fields at once (extra="forbid")
  E->>E: 28-digit Decimal schedule -> accrued -> price / YTM / YTW -> KRD & Carry
  E-->>A: Valuation, risk metrics, cash flows
  A-->>U: JSON -> KPI cards, KRD chart, carry tiles, schedule
  U->>A: 13 parallel /api/v1/price calls across ±250 bp
  A-->>U: Price–yield convexity curve & 9-rung shock ladder
```

<details><summary>Text diagram</summary>

```
 JSON / CSV ──► Strict Validation (Pydantic v2 extra="forbid", multi-error 422)
                                       │
            calendar · conventions ──► schedule (28-digit Decimal CashFlows)
                                       │
         ┌─────────────────────────────┼─────────────────────────────┐
         ▼                             ▼                             ▼
 pricing & risk (scalar)       curves (bootstrap,            jit_batch (Numba CSR
 YTM/YTW, KRD, Carry           Z-spread, peer matrix)        LLVM-JIT parallel solver)
         │                             ▲                             │
         │                    portfolio · adapters                   │
         ▼                                                           ▼
 ┌───────────────────────────────────────────────────────────────────────────┐
 │ cli · FastAPI REST API · Interactive Workstation UI · Demand & Auctions   │
 └───────────────────────────────────────────────────────────────────────────┘
```

</details>

| Module (`src/`) | Responsibility |
|---|---|
| `calendar.py` | Indian banking holiday calendar: gazetted RBI/NSE holidays + rule-based Sundays and 2nd/4th Saturdays, plus `MODIFIED_FOLLOWING`, `FOLLOWING`, `PRECEDING`, and `UNADJUSTED` rolls |
| `conventions.py` | Exact day-count fractions (`ACT/ACT-SEBI` leap-year rule, `30E/360`, `30/360 US`, `ACT/365F`, `ACT/360`, `ACT/ACT ICMA`) and SEBI `T-15` record-date ex-interest rules |
| `schedule.py` | 28-digit `Decimal` cash-flow generator supporting short/long stubs, step-up coupons, amortizing principal schedules, and callable dates |
| `curves.py` | Log-linear discount-factor spot curve bootstrapped from benchmark par yields, plus forward rate extraction |
| `pricing.py` | Clean/Dirty/Accrued pricing, overflow-safe Brent/Newton YTM & Z-spread solvers (including negative yields), G-spread, and Callable Yield-to-Worst (YTW) |
| `risk.py` | Modified/Macaulay Duration, Convexity, DV01, tenor-bucketed Key-Rate Durations (`0.25Y`–`30Y`), and horizon Carry & Roll-Down attribution |
| `jit_batch.py` | Contiguous CSR sparse matrix packer and Numba LLVM-JIT serial & `prange` parallel pricing kernels (`428k+ bonds/s`, `0.0` drift) |
| `demand.py` | Arc price/yield elasticity ($\eta$), log-log OLS demand calibration with 95% CI and $R^2$, discrete uniform-price Dutch auction clearing, and issuer revenue optimization |
| `portfolio.py`, `adapters.py` | Two-pass CSV quote screening (crossed/stale quote rejection), rating-peer median Z-spread imputation, and Kaggle/NSE dataset adapters |
| `api.py`, `cli.py`, `static/` | Stateless FastAPI server (`extra="forbid"`, signed-zero sanitization), CLI entry points, and split HTML/CSS/JS workstation UI |

## Execution flow

1. **Load & Validate:** Parse term sheets, market quotes, par curve, and order-book bids with strict `extra="forbid"` schemas; aggregate every domain validation error at once.
2. **Schedules:** Build 28-digit `Decimal` cash-flow schedules from market rules, enforcing principal conservation and strictly increasing payment dates.
3. **Curve Bootstrapping:** Bootstrap the spot zero curve from par yields and verify exact par-bond repricing.
4. **Quote Screening & Matrix Pricing:** Reject crossed or invalid quotes in Pass 1; impute missing Z-spreads from rating-peer medians in Pass 2.
5. **Risk & Carry:** Compute Modified/Macaulay Duration, Convexity, DV01, Key-Rate Durations, and 90-day Carry & Roll-Down attribution.
6. **Primary Issuance & Auctions:** Calibrate log-log OLS demand elasticity with 95% confidence intervals and clear discrete Dutch auctions.
7. **CSR LLVM-JIT Batch & Invariants:** Evaluate 20,000 heterogeneous bonds across serial and parallel Numba kernels, verifying `0.0` drift, positive convexity, finite YTMs, and `1.42e-14` dirty-clean-accrued parity.

## Correctness

- **Published & Regulatory Parity:**
  - **QuantLib Differential Parity:** Verified against QuantLib analytical pricing and risk benchmarks within `< 10⁻¹²`.
  - **SEBI Corporate NCD Rules:** Leap-year `ACT/ACT-SEBI` denominator (`366` vs `365`), `PRECEDING` redemption holiday adjustment, and `T-15` negative ex-interest accrued interest.
  - **ISDA / US / RBI Conventions:** `30/360` February leap-year edge cases, `MODIFIED_FOLLOWING` month-end rolls, `30E/360` G-Secs, and zero-coupon T-Bills.
- **Property-Based & Runtime Invariants (`30/30` suites in `tests/test_invariants.py`):**
  - Dirty = Clean + Accrued identity (`max error = 1.421e-14`).
  - Par bond pricing identity on coupon dates and YTM / Z-spread round-trip parity.
  - Monotonic price–yield decay and strictly positive convexity across negative and deep-discount yield regimes.
  - Step-up and amortizing principal conservation, plus Key-Rate Durations summing to effective duration.
  - Bitwise `0.0` difference between serial and parallel CSR LLVM-JIT execution and `Decimal` vs. fast-float schedule parity.

## Reproducibility

- **Containerized Build Verification:** `Dockerfile` runs `RUN pytest` on `python:3.12-slim` during `docker build`, failing the image build if any invariant regresses.
- **Deterministic Execution:** Fixed random seeds (`PCG64` / deterministic generators), zero wall-clock dependency in pricing math, `0.0` parallel reduction drift, and normalized LF (`\n`) CSV outputs across Windows, Linux, and macOS.

## Repository layout

```text
src/
  api.py, cli.py, calendar.py, conventions.py, schedule.py,
  curves.py, pricing.py, risk.py, jit_batch.py, demand.py,
  portfolio.py, adapters.py
  static/           Workstation UI (index.html, styles.css, app.js)
tests/              30 automated invariant, property-based & parity suites
data/               Indian banking holiday calendar & sample bond/order-book fixtures
scripts/            Automated Playwright screenshot capture & verification helpers
docs/
  banner.svg        Repository header banner
  screenshots/      6 verified workstation UI captures
README.md, SUBMISSION.md, Dockerfile, pyproject.toml, requirements.txt
```

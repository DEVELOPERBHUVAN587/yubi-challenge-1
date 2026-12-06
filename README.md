<p align="center"><img src="docs/banner.svg" alt="Yubi Fixed-Income Pricing Engine" width="100%"></p>

# Yubi Fixed-Income Pricing Engine

Problem 1 of the Yubi Engineering Campus Challenge.

A deterministic fixed-income pricing, par-curve bootstrapping, key-rate duration, carry/roll-down, and primary-issuance demand-elasticity workstation for Indian and global debt. It builds exact cash-flow schedules from term-sheet rules, prices bonds from spot curves and solves yields from prices, screens market quotes with rating-peer Z-spread imputation, and estimates investor demand elasticity from book-building order books. A zero-padding CSR Numba LLVM parallel kernel evaluates **379,126 bonds/sec** in Docker (`20,000` bonds in `3.90 s`) and **228,024 bonds/sec** across `100,000` heterogeneous bonds natively with `0.0` drift.

<p align="center">
  <a href="https://github.com/DEVELOPERBHUVAN587/yubi-challenge-1/actions/workflows/ci.yml"><img src="https://github.com/DEVELOPERBHUVAN587/yubi-challenge-1/actions/workflows/ci.yml/badge.svg" alt="ci"></a>
  <img src="https://img.shields.io/badge/python-3.12-0f766e?logo=python&logoColor=white" alt="python">
  <img src="https://img.shields.io/badge/FastAPI-11_Endpoints-14b8a6?logo=fastapi&logoColor=white" alt="fastapi">
  <img src="https://img.shields.io/badge/arithmetic-Decimal_28d_%2B_Numba_CSR-6366f1" alt="decimal">
  <img src="https://img.shields.io/badge/QuantLib_parity-%3C1e--12-10b981" alt="quantlib">
  <img src="https://img.shields.io/badge/docker-make_run-0369a1?logo=docker&logoColor=white" alt="docker">
</p>

## Highlights

| Pillar | Capability |
|---|---|
| **Exact Accounting** | 28-digit `Decimal` schedule & cash accounting; parity-verified `float64` batch path (`< 1e-13`) |
| **Indian Market Rules** | `ACT/ACT-SEBI` (`CIR/IMD/DF-1/122/2016`), `30E/360` G-Sec, `ACT/365F` T-Bills, `T-15` ex-interest, Sundays + 2nd/4th Saturday RBI calendar |
| **Parallel CSR JIT** | Zero-padding CSR `@njit(cache=True, parallel=True, fastmath=False)`: **379,126 bonds/s** (Docker) & **228,024 bonds/s** (100k native) |
| **Overflow-Safe Solvers** | Safeguarded Newton-Raphson with exponent-bounded bisection (`base^-tau <= 10^280`) for YTM, YTW, and Z-spread |
| **Curves, Risk & Carry** | `ACT/365F`-aligned par-yield bootstrapping, log-linear spot interpolation, Key-Rate Durations (KRD), G-Spread, and 90-day Carry & Roll |
| **Book-Building Demand** | Point/arc price elasticity, log-log OLS demand calibration (`95%` CI), Dutch auction clearing, and bounded revenue optimization |
| **Differential Parity** | 29 tests: `QuantLib` differential parity (`< 10^-10`), `Hypothesis` properties, and cross-OS LF SHA-256 digests |
| **Workstation UI** | Zero-build FastAPI Web Workstation: live SVG curves, KRD bars, shock & time-travel sliders, blotter, and multi-error validation |

## Quick start

```bash
git clone [https://github.com/DEVELOPERBHUVAN587/yubi-challenge-1.git](https://github.com/DEVELOPERBHUVAN587/yubi-challenge-1.git)
cd yubi-challenge-1
make run                      # full Docker build + 29 tests + 20,000-bond benchmark (< 30s)
make serve                    # Web Workstation dashboard on [http://127.0.0.1:8000](http://127.0.0.1:8000)

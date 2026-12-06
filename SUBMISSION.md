Submission Header: Problem 1 - High-Precision Bond Pricing Engine
Candidate Name: Pentapati Leela Vishnu Bhuvan
Institution & Roll Identifier: VIT-AP University | 23BCE7518
GitHub Repository Link: https://github.com/DEVELOPERBHUVAN587/yubi-challenge-1
Target Commit Hash: fd93c7a2f88aaf00bd3291d51082034ad25b5c6d

## 1. Problem Definition
Institutional fixed-income platforms require deterministic valuation across heterogeneous debt term sheetsÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Âspanning zero-coupon, step-up, amortizing, and stub-period bondsÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Âwithout sacrificing sub-millisecond latency or numerical stability. Inaccurate day-count fractions, unadjusted holiday rolls, or diverging yield-to-maturity (YTM) solvers introduce pricing leakage and risk miscalibration across live order books.

## 2. Solution Approach with Usecase
When an institutional desk prices a primary issuance or secondary quote, the engine executes four deterministic stages:
1. **Schedule & Day-Count Resolution:** Expands coupon/amortization dates under `FOLLOWING`, `MODIFIED_FOLLOWING`, or `PRECEDING` roll rules, resolving short/long front and back stubs alongside `30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, and `ACT/ACT ICMA` fractions.
2. **Curve Discounting:** Interpolates risk-free discount factors log-linearly on an `ACT/365F` spot curve with flat-forward extrapolation and credit-spread discounting.
3. **Analytical Risk & YTM Solving:** Computes Dirty/Clean prices, Macaulay/Modified Duration, Convexity, and DV01 in a single pass, solving YTM via safeguarded Newton-Raphson with bracketed bisection fallback.
4. **Demand Elasticity Modeling:** Evaluates point and shock-based arc price elasticity of demand ($\epsilon_d = \frac{\Delta Q / Q}{\Delta P / P}$) across $\pm 10\text{ bps}$ yield shifts to quantify investor order sensitivity.

**Trade-Off Rationale:** Separating pure-Python calendar/schedule construction from contiguous NumPy/Numba LLVM kernels avoids date-object overhead inside tight numerical loops while preserving clean domain modularity.

## 3. User Interface Design
The engine exposes a typed Python SDK (`BondPricingEngine`) and a zero-dependency CLI (`python -m src.benchmark`) outputting structured JSON metrics (`clean_price`, `dirty_price`, `ytm`, `duration`, `convexity`, `dv01`, `price_elasticity_of_demand`, and `p50/p95/p99` latencies) for automated pipeline ingestion.

## 4. System Architecture & Technical Approach
* **Mathematical Formulation:** Dirty price discounts future cash flows via $P_{\text{dirty}} = \sum_{i} CF_i e^{-(r(t_i) + s)t_i}$. Periodic YTM solves $P_{\text{dirty}} = \sum_{i} CF_i (1 + y/f)^{-\tau_i}$ where $\tau_i = w + i$ accounts for fractional first-period accrual weight $w \in (0, 1]$. First and second yield derivatives are evaluated simultaneously with discounting to obtain exact analytical $D_{\text{mod}}$ and Convexity.
* **Data Structures & Runtime Primitives:** Batch evaluation packs variable-length bond cash flows into padded, row-major `float64` matrices `(N, max_cf)` executed inside `@njit(cache=True, fastmath=False)` LLVM kernels. Disabling `fastmath` preserves strict IEEE-754 rounding determinism.

## 5. Invariants, Concurrency & Edge Conditions
* **Guaranteed Invariants:**
  1. Exact Dirty/Clean parity: $|P_{\text{dirty}} - (P_{\text{clean}} + AI)| < 10^{-12}$.
  2. YTM round-trip accuracy: $|P(\text{YTM}(P)) - P| < 10^{-11}$ across negative, zero, and distressed yields.
  3. Par-bond identity: On coupon dates with $P_{\text{clean}} = \text{Face Value}$, $\text{YTM} \equiv c$.
  4. Strict monotonicity ($\partial P / \partial y < 0$), positive convexity ($\partial^2 P / \partial y^2 > 0$), and 100% principal conservation on amortizing bonds.
* **Edge & Adversarial Testing:** Verified via `pytest` and `hypothesis` property-based fuzzing across leap-year Feb-28/29 `30/360` boundaries, month-end `MODIFIED_FOLLOWING` rollbacks, zero-coupon bonds, and negative-yield quotes.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on Python 3.12 (`numpy`, `numba`) across 100,000 heterogeneous out-of-sample bonds (up to 60 semi-annual periods each):
* **Compiled Kernel Throughput:** 86,853 bonds/sec (1.15s total for 100,000 bonds including YTM root-finding and arc elasticity; 20.89s end-to-end including Python schedule generation).
* **Single-Bond Latency:** `p50` = 98.85 $\mu$s, `p95` = 681.64 $\mu$s, `p99` = 799.45 $\mu$s.
* **Precision:** Max Dirty/Clean parity deviation = $1.42 \times 10^{-14}$ across all 100,000 instruments.

## 7. Trade-Off Analysis & Scalability Limits
* **Trade-Off:** Padded 2D matrices trade minor memory overhead (zero-padding shorter bonds to `max_cf`) for contiguous cache-line prefetching and branch-free SIMD execution.
* **10x Scale Bottleneck & Remediation:** At 1,000,000+ bonds, Python calendar date construction accounts for ~94% of end-to-end wall time (19.7s vs. 1.15s kernel time). Remediation: represent dates as integer epoch days (`int32`) and port calendar/day-count arithmetic into a parallel `@njit(parallel=True)` pre-pass.

## 8. AI Assistance Audit Log
* **Tools Used:** Gemini (architecture review, mathematical verification, and test-case generation).
* **Flawed AI Logic Diagnosed & Fixed:** During initial `30/360 US` day-count generation, the AI-drafted helper applied `if d1 == 31: d1 = 30` and `if d2 == 31 and d1 == 30: d2 = 30` *before* checking February end-of-month rules, and omitted the ISDA clause where `d2` only adjusts to 30 on Feb 28/29 if `d1` is *also* the last day of February. This caused `year_fraction(2024-02-29, 2025-02-27)` to evaluate `d1 = 29` instead of `30`, yielding `358/360` instead of `357/360`. Diagnosed via boundary unit tests and fixed by ordering the February EOM guards ahead of the 31st-day rules in `src/daycount.py`.

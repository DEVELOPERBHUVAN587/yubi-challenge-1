# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

Deterministic, JIT-accelerated fixed-income pricing, risk analytics, and demand-elasticity engine built for institutional debt workflows.

## Architecture Overview

~~~text
BondTermSheet + YieldCurve
        |
        v
[src/schedule.py + src/daycount.py] --> Exact cash-flow schedules, stubs, 30/360, ACT/ACT, accrued interest
        |
        v
[src/curve.py]                      --> Log-linear discount factor interpolation + credit spread adjustment
        |
        v
[src/kernels.py (@njit)]            --> Single-pass Duration/Convexity/DV01 + Safeguarded Newton-Raphson YTM
        |
        v
[src/pricer.py + src/benchmark.py]  --> PricingResult, Order-Book Price Elasticity of Demand, Latency Metrics
~~~

## One-Command Execution

Run the full containerized build, invariant test suite, and 100,000-bond benchmark (< 30 seconds end-to-end):

~~~bash
docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine
~~~

### Local Execution (Python 3.12 + `uv`)

~~~bash
uv pip install -r requirements.txt
pytest
python -m src.benchmark --bonds 100000
~~~

# Mathematical & Quantitative Specification

## 1. Discounting & Par-Yield Curve Bootstrapping
- **Spot Discount Factor:** $DF(t) = \exp(-(r(t) + s)t)$ where $r(t)$ is interpolated log-linearly on $r(t)\cdot t$ across benchmark `ACT/365F` tenors with flat-forward extrapolation.
- **Par-Yield Bootstrap:** Solves sequentially for $DF(T_k)$ such that $\sum_{j=1}^{m-1} \frac{c_k}{f} DF(t_j) + \left(1 + \frac{c_k}{f}\right) DF(T_k) = 1$.

## 2. Day-Count & SEBI Regulatory Conventions
- **`30/360 US`:** ISDA 2006 Section 4.16(f) with February end-of-month rules evaluated prior to 31st-day clamping.
- **`30E/360`:** Eurobond / RBI G-Sec convention clamping $d_1 = \min(d_1, 30)$ and $d_2 = \min(d_2, 30)$.
- **`ACT/ACT-SEBI` (`CIR/IMD/DF-1/122/2016`):** Denominator is `366` when February 29 falls inside the coupon reference period, else `365`.
- **Ex-Interest Record Window:** When `(accrual_end - settlement_date).days <= ex_interest_days` (default `T-15` for Indian NCDs), the seller retains the upcoming coupon and accrued interest is negative: $AI = -P_{\text{rem}} \cdot c \cdot \alpha(t_{\text{settle}}, t_{\text{end}})$.

## 3. Single-Pass Risk & Key-Rate Duration (KRD)
- **Periodic YTM:** Solves $P_{\text{dirty}} = \sum_{i=0}^{n-1} CF_i (1 + y/f)^{-(w + i)}$ via safeguarded Newton-Raphson with overflow-bounded brackets ($\text{base}^{-\tau_{\max}} \le 10^{280}$) and $O(1)$ closed-form solution for $n=1$.
- **Key-Rate Duration:** $\text{KRD}_k = \frac{P(r_k - \Delta r) - P(r_k + \Delta r)}{2 P_0 \Delta r}$ for $\Delta r = 1\text{ bp}$, satisfying $\sum_k \text{KRD}_k \equiv D_{\text{eff}}$.

## 4. Demand Elasticity & Primary-Issuance Auction Clearing
- **OLS Log-Log Calibration:** $\ln Q_i = a + b \ln P_i + \varepsilon_i$ with Student-t 95% confidence bounds $b \pm t_{0.975, n-2}\text{SE}(b)$ and clearing price $P^* = \exp((\ln S - a)/b)$.
- **Discrete Dutch Auction Clearing:** Sorts bids descending by price, fills cumulatively up to issue size $S$, and computes marginal pro-rata allocation ratio and bid-to-cover.

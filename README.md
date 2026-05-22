# var_backtesting.py-and-var_backtesting_analysis.png-
VaR Backtesting &amp; Basel III Risk Framework | Python  Implemented Historical, Parametric, and Monte Carlo VaR on a 750-day simulated portfolio; applied Basel III Traffic Light test and Kupiec POF test for model validation Computed CVaR (Expected Shortfall) at multiple confidence levels, demonstrating FRTB-aligned risk measurement.
# Value at Risk (VaR) Backtesting — Basel III Framework

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1.24+-013243?logo=numpy)
![SciPy](https://img.shields.io/badge/SciPy-1.10+-8CAAE6?logo=scipy)
![License](https://img.shields.io/badge/License-MIT-green)

A quantitative risk management project implementing and backtesting three industry-standard Value at Risk (VaR) models against a simulated portfolio with realistic fat tails and stress periods — evaluated using the **Basel III Traffic Light framework** and the **Kupiec POF statistical test**.

---

## Overview

Value at Risk answers a simple question: *"What is the maximum loss I can expect over the next trading day, with X% confidence?"*

It is the primary risk metric used by banks under Basel II/III regulation. Banks must backtest their internal VaR models daily against 250 trading days of actual P&L — too many exceptions and the regulator imposes a capital penalty that directly reduces profitability.

This project implements the full pipeline: model → backtest → regulatory assessment.

---

## Key Results

Portfolio: 750 simulated trading days | Confidence: 99% | Window: 250 days

| Method | Latest VaR | Exceptions (250d) | Basel Zone | Capital Multiplier |
|---|---|---|---|---|
| **Historical Simulation** | 3.18% | 5 | 🟡 AMBER | 3.20x |
| **Parametric (Normal)** | 3.07% | 5 | 🟡 AMBER | 3.20x |
| **Monte Carlo** | 3.16% | 4 | 🟢 GREEN | 3.00x |
| **CVaR / Expected Shortfall** | 4.01% | — | — | — |

**Kupiec POF Test:** All three models accepted at 5% significance level (LR < 3.841).

**Key insight:** Parametric VaR underestimates tail risk because it assumes normality — the portfolio has excess kurtosis of 1.58, confirming fat tails. Monte Carlo is most accurate.

---

## Features

- **3 VaR Models** — Historical Simulation, Parametric (Variance-Covariance), Monte Carlo
- **CVaR / Expected Shortfall** — tail average beyond VaR; the Basel IV / FRTB standard metric
- **Basel III Traffic Light Test** — Green / Amber / Red classification with capital multipliers
- **Kupiec POF Test** — likelihood ratio test for model validity (Chi-squared distribution)
- **Sensitivity Analysis** — VaR and CVaR at 90%, 95%, 99%, 99.5%, 99.9% confidence levels
- **Realistic portfolio simulation** — fat tails, two stress periods, negative skewness
- **5-panel visualisation** — cumulative P&L, VaR breaches, return distribution, method comparison

---

## The Three VaR Methods

### 1. Historical Simulation
Sort the last 250 days of actual returns. VaR = the loss at the 1st percentile.
```
VaR_hist = -Percentile(returns[-250:], 1%)
```
**Pros:** No distributional assumptions; naturally captures fat tails and skewness.
**Cons:** Entirely dependent on history; slow to adapt to regime changes.

### 2. Parametric (Variance-Covariance)
Assumes returns follow a normal distribution. VaR is derived analytically.
```
VaR_param = -(μ - z·σ)    where z = 2.326 at 99% confidence
```
**Pros:** Simple, fast, analytically tractable for large portfolios.
**Cons:** Systematically underestimates risk when returns have fat tails (kurtosis > 0).

### 3. Monte Carlo Simulation
Fit parameters to recent returns, simulate 10,000 future scenarios, take the 1st percentile.
```
S_simulated ~ N(μ, σ)  ×  10,000 draws
VaR_mc = -Percentile(simulated_returns, 1%)
```
**Pros:** Most flexible — extendable to non-normal distributions, correlated multi-asset portfolios, non-linear positions (options, structured products).
**Cons:** Computationally intensive; inherits model risk from distributional assumptions.

---

## CVaR / Expected Shortfall

CVaR answers: *"When losses exceed VaR, how bad are they on average?"*

```
CVaR = -E[ return | return ≤ -VaR ]
```

CVaR is always greater than VaR and is the basis for **Basel IV's FRTB** (Fundamental Review of the Trading Book), which replaced VaR with Expected Shortfall as the primary regulatory metric from 2023.

| Confidence | VaR | CVaR | CVaR / VaR |
|---|---|---|---|
| 90% | 1.67% | 2.45% | 1.47x |
| 95% | 2.20% | 2.92% | 1.33x |
| 99% | 3.18% | 4.01% | 1.26x |
| 99.9% | 4.49% | 4.57% | 1.02x |

---

## Basel III Traffic Light Framework

Based on 250 trading days, regulators classify exceptions as follows:

| Zone | Exceptions | Capital Multiplier | Action |
|---|---|---|---|
| 🟢 **Green** | 0 – 4 | 3.00x | Model acceptable |
| 🟡 **Amber** | 5 – 9 | 3.20x – 3.85x | Investigate; capital add-on may apply |
| 🔴 **Red** | 10+ | 4.00x | Model rejected; mandatory capital penalty |

A higher capital multiplier means the bank must hold more regulatory capital against market risk — directly reducing return on equity (ROE).

---

## Kupiec POF Test

A formal statistical test of whether the observed exception rate is consistent with the model's stated confidence level.

```
H₀: True exception rate = (1 - confidence) = 1%
H₁: True exception rate ≠ 1%

LR = -2 · [ x·ln(p/p̂) + (T-x)·ln((1-p)/(1-p̂)) ]  ~  χ²(1)

Reject H₀ if LR > 3.841  (5% significance level)
```

All three models in this project pass the Kupiec test — exceptions are statistically consistent with the 99% confidence level.

---

## Output Chart

![VaR Backtesting Analysis](var_backtesting_analysis.png)

Five panels:
1. **Cumulative P&L** with drawdown regions highlighted
2. **Historical VaR backtest** — daily returns vs VaR line with exception markers
3. **Parametric VaR backtest** — same view showing more exceptions (fat tail problem)
4. **Return distribution** — actual vs normal fit with VaR and CVaR thresholds
5. **Exception count comparison** — all three methods vs Basel III zone boundaries

---

## Installation & Usage

```bash
# Clone the repository
git clone https://github.com/tanusreesaha/var-backtesting.git
cd var-backtesting

# Install dependencies
pip install -r requirements.txt

# Run the full analysis
python var_backtesting.py
```

**requirements.txt**
```
numpy>=1.24
scipy>=1.10
pandas>=1.5
matplotlib>=3.7
```

---

## Project Structure

```
var-backtesting/
├── var_backtesting.py            # Main script — all models, backtesting, tests
├── var_backtesting_analysis.png  # Output chart (auto-generated)
├── requirements.txt
└── README.md
```

---

## Why This Matters for Risk Management

This project covers the core workflow of a Market Risk quant at an investment bank:

- **Model** — choose and implement a VaR methodology
- **Estimate** — produce daily VaR figures for the trading portfolio
- **Backtest** — compare model predictions against actual P&L
- **Validate** — apply statistical tests (Kupiec) and regulatory tests (Basel Traffic Light)
- **Report** — quantify capital implications of model performance

Under Basel III, banks with internal model approval (IMA) must run this pipeline daily across their entire trading book.

---

## Author

**Tanusree Saha**
Quantitative Finance | Risk Modeling | Python
📧 11tanusreesaha@gmail.com

---

## References

- Basel Committee on Banking Supervision (1996, 2019). *Supervisory Framework for the Use of Backtesting.*
- Kupiec, P. (1995). *Techniques for Verifying the Accuracy of Risk Measurement Models.* Journal of Derivatives.
- Hull, J. (2022). *Risk Management and Financial Institutions* (6th ed.). Wiley.
- McNeil, A., Frey, R., Embrechts, P. (2015). *Quantitative Risk Management.* Princeton University Press.

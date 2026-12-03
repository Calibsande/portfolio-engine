# Portfolio Engine

**An end-to-end equity portfolio research pipeline in Python: risk model → alpha model → fundamental signals → benchmark-aware portfolio → return attribution.**

Built on 55 US large caps (5 per GICS sector) with public data, 2012 – Nov 2026. The emphasis is on doing it *honestly*: no look-ahead, walk-forward testing, a held-out period scored once, multiple-testing corrections, and attribution that separates skill from luck and from the universe.

> Research prototype on public historical data. Not investment advice.

---

## Results at a glance

| Step | Question | Answer on real data |
|---|---|---|
| **1. Risk model** | Which covariance estimator gives the most reliable risk forecasts? | **Graphical lasso** gave the lowest realized risk on the stress test (12.7% vs 13.9% for the sample covariance). Every model **under-forecast risk by about 1.45×**, and that bias is carried into Step 3. |
| **2. Alpha model** | Can price-based signals predict next month's relative returns? | Weakly. Ridge reached a mean IC of 0.024 (permutation p = 0.02), but **no model survives the Holm correction**. The forecasts added an IR of 0.68 (t = 2.2) **over the minimum-variance portfolio**, but not over equal weight. |
| **3. Fundamentals & attribution** | Do accounting fundamentals add to price signals? Where does outperformance vs SPY come from? | **Quality signals worked** (gross profitability, low leverage, low accruals: t ≈ 2.5–2.8). **Value and payout were negative** in 2016–2024. Adding all 9 fundamentals **did not improve** the price model. Most of the edge over SPY was the **universe effect**, not stock selection. |

![Growth vs SPY](results/figures/step3_growth_vs_spy.png)

---

## What's inside

```
portfolio-engine/
├── notebooks/
│   ├── 01_risk_model.ipynb                 # 5 covariance estimators, walk-forward risk tests
│   ├── 02_alpha_model.ipynb                # 8 price signals, 7 models, permutation + Holm tests
│   └── 03_fundamentals_attribution.ipynb   # point-in-time fundamentals, constrained optimizer, Brinson
├── src/pe/                                 # reusable package: data loading, risk models, evaluation
├── scripts/
│   ├── download_prices.py                  # rebuilds data/prices.csv and data/close.csv
│   └── run_risk.py                         # Step 1 as a command-line pipeline
├── tests/test_risk.py                      # unit tests (valid covariances, no look-ahead, I/O)
├── results/figures/                        # charts from the real-data runs
├── data/README.md                          # how to obtain the data (raw data is not committed)
└── requirements.txt
```

## Quick start

```bash
git clone https://github.com/<your-username>/portfolio-engine.git
cd portfolio-engine
pip install -r requirements.txt
python scripts/download_prices.py      # prices for Steps 1–3
python -m pytest -q tests              # sanity checks
jupyter notebook notebooks/            # run each notebook top to bottom
```

Steps 1 and 2 also run with no data at all: they fall back to Yahoo Finance, then to a simulator with a known truth (including a **placebo mode with no edge**, which the pipeline correctly finds nothing in). Step 3 needs the annual financial statements; see [`data/README.md`](data/README.md).

---

## Methodology

### Step 1: Risk model
- **Estimators:** sample, EWMA, Ledoit-Wolf shrinkage, PCA factor model (factor count from the random-matrix noise edge), graphical lasso.
- **Walk-forward test:** fit on 252 days, score on the next 21, repeat for 160+ months.
- **Scoring:** realized volatility of minimum-variance portfolios, the bias statistic (realized ÷ predicted), and out-of-sample likelihood.
- **Output:** a risk decomposition by stock and sector.

### Step 2: Alpha model
- **Signals:** momentum (12-1, 6-1, residual), short-term reversal, low volatility, low beta, 52-week high, 200-day trend. All are z-scored and sector-neutralized.
- **Models:** an equal-weight composite baseline, ridge, elastic net, group lasso, Bayesian ridge, gradient boosting, and an ensemble. Hyperparameters are tuned yearly on validation IC only.
- **Scoring:**
  - IC, ICIR and hit rate
  - a 1,000-shuffle permutation test with Holm correction across 7 models
  - quintile spreads
  - an optimizer using the alpha (Grinold's rule: α = IC × σ × score), compared with minimum variance, net of 10 bps costs

### Step 3: Fundamentals, portfolio construction and attribution
- **Point in time:**
  - Each annual report is used only **4 months after fiscal year-end**, with fiscal years aligned by company (AAPL in September, WMT in January, …).
  - Records older than 18 months are ignored.
- **9 signals:** earnings yield (net and pretax), book-to-market, FCF yield, gross profitability, ROIC/ROE, accruals, leverage, asset growth, shareholder yield.
- **Sector rules:**
  - Banks and insurers skip gross profit, accruals, leverage and FCF.
  - REITs skip FCF.
  - Book-to-market is set to missing when book equity is negative (LOW, MCD).
  - Every signal is ranked within its sector, after winsorizing at the 1st and 99th percentiles.
- **Incremental test:** price-only vs fundamental-only vs both, with a paired monthly test on the IC gain.
- **Held-out period:** December 2024 to October 2026, reported once.
- **Optimizer limits:**
  - long-only, at most 10% per stock
  - each sector within ±5 pts of equal weight
  - portfolio beta within ±0.10 of the universe's beta, capped at 1.05
  - covariance scaled by 1.45² (the Step 1 bias)
  - 10 bps trading costs
- **Attribution vs SPY:** universe effect + sector allocation + stock selection + interaction − costs (Brinson-Fachler). The parts reconcile exactly to the total. It also shows each portfolio's factor exposures.

| | Development (2016–2024) | Held-out (Dec 2024 – Oct 2026) |
|---|---|---|
| SPY return | 14.7% | 13.5% |
| Price+Fund portfolio return | 16.0% | 16.6% |
| Universe effect | +0.7 pts/yr | +2.7 pts/yr |
| Stock selection | +0.1 pts/yr | +0.1 pts/yr |

![IC by feature set](results/figures/step3_ic_by_feature_set.png)
![Exposures and attribution](results/figures/step3_exposures_attribution.png)

---

## What I learned
1. **Beating SPY in a backtest is easy; explaining why is the job.** Attribution showed most of the outperformance came from owning these 55 stocks equally, not from forecasting.
2. **Risk models under-forecast risk.** A realized/predicted ratio of about 1.45 matters more for sizing than which estimator you pick.
3. **Simple, well-known signals are weak, so honest testing matters more than model complexity.** The permutation test, the Holm correction and the placebo run kept me from overclaiming.
4. **A held-out period can only be used once.** Changes made after seeing it (e.g. "keep only quality") have to be judged on new data, so the live portfolio is paper-traded from December 2026.

## Limitations
- **Survivorship bias:** the universe is today's large caps, so companies that dropped out are missing.
- **Data:** fundamentals are annual and restated (not as first reported), with no analyst revisions.
- **Scale:** 5 stocks per sector makes within-sector ranks coarse.
- **Costs:** trading costs and borrow are simplified.

## Roadmap
- [ ] Quarterly fundamentals and earnings-revision signals
- [ ] A broader point-in-time universe that includes companies that dropped out
- [ ] A factor risk model (Barra-style) with risk attribution
- [ ] A packaged pipeline: one-command monthly run, more tests, CI, monitoring
- [ ] Live paper-trading log from December 2026

## References
Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning* · James et al., *An Introduction to Statistical Learning with Python* · Hastie, Tibshirani & Wainwright, *Statistical Learning with Sparsity* · Grinold & Kahn, *Active Portfolio Management* · Ledoit & Wolf (2004) · Novy-Marx (2013) · Sloan (1996) · Cooper, Gulen & Schill (2008) · Asness, Frazzini & Pedersen (2019) · Brinson & Fachler (1985).

## Author
**Calib Sande Kamatei**: MA Economics (Financial Econometrics), Carleton University · CFA Level II candidate.
[LinkedIn](https://www.linkedin.com/in/<your-profile>)

*License: MIT.*

<p align="center">
  <img src="assets/social-preview.svg" alt="0DTE Options, Dealer Gamma Exposure (GEX) & Pin Risk — Verified Python Companion Lab" width="100%" />
</p>

# 0DTE Options, Dealer Gamma Exposure (GEX) & Pin Risk — Verified Python & Colab Laboratories

[![Verify Companion Scripts](https://github.com/rs-monographs/0dte-options-gex-python/actions/workflows/verify.yml/badge.svg)](https://github.com/rs-monographs/0dte-options-gex-python/actions/workflows/verify.yml)
[![Open Demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/dealer-gamma-exposure-gex-formula-units.ipynb)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Code License: MIT](https://img.shields.io/badge/code%20license-MIT-10B981.svg)](LICENSE)
[![Free 20% Preview + 6-Email Briefing](https://img.shields.io/badge/Free%2020%25%20Sample-202p%20PDF%20%2B%206--Part%20Briefing-C2410C.svg)](https://rsmonographs.com/preview/0dte-options-gamma-exposure-dealer-flows?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=funnel-6-emails&utm_content=hero-sample-funnel#get-sample)

> **First-principles mechanics of zero-day-to-expiration options, net dealer gamma regimes, charm/vanna hedging flows, and intraday volatility compression.**

Zero-day-to-expiration (0DTE) index options now represent over half of daily S&P 500 option volume. Because short-dated gamma scales inversely with $\sqrt{T}$, dealer delta-hedging shifts from a second-order footnote to a primary intraday liquidity driver. This 8-lecture open track derives exact GEX units, regime flip levels, charm/vanna cross-Greeks, and the statistical boundaries of open-interest positioning models.

- **Domain:** Quantitative Finance & Derivatives
- **Target Audience:** Index options traders, volatility desk analysts, derivatives researchers, and quantitative risk managers monitoring SPX/SPY 0DTE hedging flows.
- **Prerequisites:** Black-Scholes-Merton Greeks (Delta, Gamma, Theta, Vega), standard normal CDF/PDF, and equity index option contract specifications.
- **Open-Access 20% Web Preview (KaTeX + Vector SVGs):** [Read First 20% Online](https://rsmonographs.com/preview/0dte-options-gamma-exposure-dealer-flows?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=preview-20pct)
- **Free 202-Page Sample PDF + 6-Part English Briefing:** [Unlock Instant Email Delivery](https://rsmonographs.com/preview/0dte-options-gamma-exposure-dealer-flows?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=funnel-6-emails&utm_content=hero-sample-funnel#get-sample)
- **Full Open Curriculum (8 Free Lectures):** [Read on RS Monographs](https://rsmonographs.com/tracks/0dte-options-dealer-gamma?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=hero-track) · **Interactive Simulators:** [Launch 114 Browser Labs](https://rsmonographs.com/labs?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=hero-labs)

---

## Featured Demonstrative Chapter & Script (Run in Colab)

Start in 10 seconds with our flagship demonstrative derivation — **What Is Dealer Gamma Exposure (GEX)? Exact Formula, Sign Conventions & Units** — executable in Google Colab or locally with `pytest`:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/dealer-gamma-exposure-gex-formula-units.ipynb) &nbsp; **[Read Full Derivation](https://rsmonographs.com/learn/dealer-gamma-exposure-gex-formula-units?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=demo-chapter)** · **[Open 20% Book Preview](https://rsmonographs.com/preview/0dte-options-gamma-exposure-dealer-flows?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=preview-20pct)** · **[Launch Browser Simulator](https://rsmonographs.com/labs/gamma-exposure-gex-0dte?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=demo-lab)** · **[Source Script](scripts/dealer-gamma-exposure-gex-formula-units.py)**

> Dealer Gamma Exposure (GEX) measures the dollar notional of underlying equity or futures that options market makers must trade to remain delta-neutral after a 1% move in spot price. Formally, per-strike 1% GEX equals $\Gamma \cdot M \cdot S^2 \cdot 0.01 \cdot (\mathrm{OI}_C - \mathrm{OI}_P)$ under the standard dealer-long-calls, dealer-short-puts convention. Positive GEX suppresses intraday volatility; negative GEX amplifies price moves.

$$\mathrm{GEX}_{1\%}(S) = \sum_{i} \Gamma_i(S)\, M_i\, S^2\, (0.01)\, \left(\mathrm{OI}_{C,i} - \mathrm{OI}_{P,i}\right)$$

```python
import math
import numpy as np
from scipy.stats import norm

def bs_gamma(S, K, T, r, q, sigma):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return math.exp(-q * T) * norm.pdf(d1) / (S * sigma * math.sqrt(T))

def bs_call_price(S, K, T, r, q, sigma):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)

S, K, T, r, q, sigma, M = 5000.0, 5000.0, 1.0 / 252.0, 0.05, 0.015, 0.16, 100.0
oi_call, oi_put = 8000, 3000

gamma_exact = bs_gamma(S, K, T, r, q, sigma)
# Central finite-difference verification of Gamma = d^2C/dS^2
h = 0.01
gamma_fd = (bs_call_price(S + h, K, T, r, q, sigma) - 2.0 * bs_call_price(S, K, T, r, q, sigma) + bs_call_price(S - h, K, T, r, q, sigma)) / (h**2)

net_contracts = oi_call - oi_put
gex_1pct_usd_m = gamma_exact * M * (S**2) * 0.01 * net_contracts / 1e6
es_contracts_per_1pct = (gex_1pct_usd_m * 1e6) / (50.0 * S)

print(f"Exact BSM Gamma:          {gamma_exact:.8f} (1/USD)")
print(f"Finite-Diff Gamma:        {gamma_fd:.8f} (rel err: {abs(gamma_exact - gamma_fd)/gamma_exact:.2e})")
print(f"Net Dealer GEX (1% move): ${gex_1pct_usd_m:.4f}M")
print(f"Equivalent ES Hedge Flow: {es_contracts_per_1pct:.1f} ES contracts per 1% move")
```

---

## Free 20% Editorial Sample & 6-Part Quantitative Briefing (English Email Funnel)

Want the full **202-page DRM-free editorial sample PDF** (dual **Swiss Paper Light** & **Carbon Obsidian OLED Dark** themes) of ***0DTE Options, Gamma Exposure (GEX) & Dealer Hedging Flows*** plus our **6-part technical briefing**?

**[&rarr; Read the First 20% Online &amp; Unlock Email 1 (Instant PDF Delivery)](https://rsmonographs.com/preview/0dte-options-gamma-exposure-dealer-flows?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=funnel-6-emails&utm_content=funnel-box-cta#get-sample)**

| Email | Cadence | What You Receive |
|---|---|---|
| **Email 1** | Instant (Day 0) | Direct DRM-free download link to the **202-page 20% Sample PDF** + online KaTeX preview |
| **Email 2** | Day 1 | First-principles proof methodology & how to study desk-level derivations without skipped steps |
| **Email 3** | Day 3 | Curated zero-login interactive browser simulators & companion Colab notebooks for this domain |
| **Email 4** | Day 5 | Common numerical pitfalls, limiting-case checks & desk/exam failure modes |
| **Email 5** | Day 7 | Reader discount codes (`LAUNCH15` 15% off · `ACADEMIC20` 20% off for students/faculty + VAT/L&D invoice) |
| **Email 6** | Day 9 | Final quantitative reading roadmap & multi-volume [Collector Suites](https://rsmonographs.com/suites?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=funnel-suites) (51%–79% bundle savings) |

---

## Quick Start (Run & Verify Locally)

```bash
git clone https://github.com/rs-monographs/0dte-options-gex-python.git
cd 0dte-options-gex-python
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest
pytest -v
```

Run any individual verification script directly:

```bash
python scripts/dealer-gamma-exposure-gex-formula-units.py
```

---

## 8 Executable Python Laboratories & Colab Notebooks

| # | Topic & Mathematical Derivation | Python Script | Google Colab | Open Lecture & Simulator |
|---:|---|---|---|---|
| 01 | **What Is Dealer Gamma Exposure (GEX)? Exact Formula, Sign Conventions & Units** | [`dealer-gamma-exposure-gex-formula-units.py`](scripts/dealer-gamma-exposure-gex-formula-units.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/dealer-gamma-exposure-gex-formula-units.ipynb) | [Open Lecture](https://rsmonographs.com/learn/dealer-gamma-exposure-gex-formula-units?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lecture) · [Simulator](https://rsmonographs.com/labs/gamma-exposure-gex-0dte?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lab) |
| 02 | **Zero-Gamma Flip Level: How to Compute the Regime Boundary from an Option Chain** | [`zero-gamma-flip-level-calculation.py`](scripts/zero-gamma-flip-level-calculation.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/zero-gamma-flip-level-calculation.ipynb) | [Open Lecture](https://rsmonographs.com/learn/zero-gamma-flip-level-calculation?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lecture) · [Simulator](https://rsmonographs.com/labs/gamma-exposure-gex-0dte?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lab) |
| 03 | **Positive vs. Negative Dealer Gamma: Why Hedging Flows Compress or Amplify Volatility** | [`positive-vs-negative-dealer-gamma-volatility.py`](scripts/positive-vs-negative-dealer-gamma-volatility.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/positive-vs-negative-dealer-gamma-volatility.ipynb) | [Open Lecture](https://rsmonographs.com/learn/positive-vs-negative-dealer-gamma-volatility?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lecture) · [Simulator](https://rsmonographs.com/labs/gamma-exposure-gex-0dte?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lab) |
| 04 | **0DTE Pin Risk & Charm Flows in the Final Two Hours of Expiration** | [`0dte-pin-risk-charm-dealer-hedging.py`](scripts/0dte-pin-risk-charm-dealer-hedging.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/0dte-pin-risk-charm-dealer-hedging.ipynb) | [Open Lecture](https://rsmonographs.com/learn/0dte-pin-risk-charm-dealer-hedging?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lecture) · [Simulator](https://rsmonographs.com/labs/black-scholes?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lab) |
| 05 | **Vanna & Volga Dealer Flows: When Falling Implied Volatility Forces Buying** | [`vanna-volga-flows-index-options.py`](scripts/vanna-volga-flows-index-options.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/vanna-volga-flows-index-options.ipynb) | [Open Lecture](https://rsmonographs.com/learn/vanna-volga-flows-index-options?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lecture) · [Simulator](https://rsmonographs.com/labs/black-scholes?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lab) |
| 06 | **SPX vs. SPY 0DTE Microstructure: Cash Settlement, AM/PM Expiry & Pin Assignment** | [`spx-vs-spy-0dte-settlement-microstructure.py`](scripts/spx-vs-spy-0dte-settlement-microstructure.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/spx-vs-spy-0dte-settlement-microstructure.ipynb) | [Open Lecture](https://rsmonographs.com/learn/spx-vs-spy-0dte-settlement-microstructure?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lecture) · [Simulator](https://rsmonographs.com/labs/gamma-exposure-gex-0dte?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lab) |
| 07 | **Gamma-Theta Breakeven for 0DTE Straddles: Exact Intraday Move Derivation** | [`0dte-gamma-theta-breakeven-move-formula.py`](scripts/0dte-gamma-theta-breakeven-move-formula.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/0dte-gamma-theta-breakeven-move-formula.ipynb) | [Open Lecture](https://rsmonographs.com/learn/0dte-gamma-theta-breakeven-move-formula?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lecture) · [Simulator](https://rsmonographs.com/labs/black-scholes?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lab) |
| 08 | **Limits of Open-Interest GEX Models: Where Public Option-Chain Estimates Break Down** | [`estimating-dealer-gamma-positioning-limitations.py`](scripts/estimating-dealer-gamma-positioning-limitations.py) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/estimating-dealer-gamma-positioning-limitations.ipynb) | [Open Lecture](https://rsmonographs.com/learn/estimating-dealer-gamma-positioning-limitations?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lecture) · [Simulator](https://rsmonographs.com/labs/gamma-exposure-gex-0dte?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lab) |

### Featured Interactive Browser Labs (Zero Login)

- [`/labs/gamma-exposure-gex-0dte`](https://rsmonographs.com/labs/gamma-exposure-gex-0dte?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=featured-lab)
- [`/labs/black-scholes`](https://rsmonographs.com/labs/black-scholes?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=featured-lab)

---

## Canonical Formulas, Proofs & Desk Failure Modes

### 1. What Is Dealer Gamma Exposure (GEX)? Exact Formula, Sign Conventions & Units

Dealer Gamma Exposure (GEX) measures the dollar notional of underlying equity or futures that options market makers must trade to remain delta-neutral after a 1% move in spot price. Formally, per-strike 1% GEX equals $\Gamma \cdot M \cdot S^2 \cdot 0.01 \cdot (\mathrm{OI}_C - \mathrm{OI}_P)$ under the standard dealer-long-calls, dealer-short-puts convention. Positive GEX suppresses intraday volatility; negative GEX amplifies price moves.

$$\mathrm{GEX}_{1\%}(S) = \sum_{i} \Gamma_i(S)\, M_i\, S^2\, (0.01)\, \left(\mathrm{OI}_{C,i} - \mathrm{OI}_{P,i}\right)$$

- **Verified Script:** [`scripts/dealer-gamma-exposure-gex-formula-units.py`](scripts/dealer-gamma-exposure-gex-formula-units.py) · **Interactive Notebook:** [Open in Google Colab](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/dealer-gamma-exposure-gex-formula-units.ipynb)
- **Full Derivation & Proof:** [Read Open Lecture](https://rsmonographs.com/learn/dealer-gamma-exposure-gex-formula-units?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lecture) · **Browser Lab:** [Simulator](https://rsmonographs.com/labs/gamma-exposure-gex-0dte?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lab)
- **Common Failure Mode:** *Dealers are net long all call open interest and net short all put open interest.* → The estimated GEX carries the wrong sign, falsely predicting volatility suppression when dealers are actually amplifying upside breakouts.

### 2. Zero-Gamma Flip Level: How to Compute the Regime Boundary from an Option Chain

The Zero-Gamma Flip Level $S_{\text{flip}}$ is the underlying spot price where aggregate net dealer gamma exposure crosses zero: $\mathrm{GEX}(S_{\text{flip}}) = 0$. Above $S_{\text{flip}}$, dealers sit in positive gamma and dampen realized volatility; below it, dealers sit in negative gamma and amplify moves. It is computed by evaluating the entire option chain across hypothetical spot levels and solving for the root via Brent's method.

$$\mathrm{GEX}(S_{\text{flip}}) = \sum_{i} \Gamma_i\!\left(S_{\text{flip}}, K_i, T_i, \sigma_i(S_{\text{flip}})\right) M_i S_{\text{flip}}^2 (0.01)\left(\mathrm{OI}_{C,i} - \mathrm{OI}_{P,i}\right) = 0$$

- **Verified Script:** [`scripts/zero-gamma-flip-level-calculation.py`](scripts/zero-gamma-flip-level-calculation.py) · **Interactive Notebook:** [Open in Google Colab](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/zero-gamma-flip-level-calculation.ipynb)
- **Full Derivation & Proof:** [Read Open Lecture](https://rsmonographs.com/learn/zero-gamma-flip-level-calculation?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lecture) · **Browser Lab:** [Simulator](https://rsmonographs.com/labs/gamma-exposure-gex-0dte?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lab)
- **Common Failure Mode:** *Option gammas remain constant at their current-spot values as spot moves.* → Static-gamma approximations produce wildly inaccurate flip levels and miss nearby regime transitions.

### 3. Positive vs. Negative Dealer Gamma: Why Hedging Flows Compress or Amplify Volatility

Under linear market impact $\kappa$, delta-hedging by dealers holding net dollar gamma $G_{\text{unit}} = S^2 \Gamma_{\text{net}}$ modifies an exogenous fundamental return $r_0$ into an equilibrium return $r_{\text{eq}} = r_0 / (1 + \kappa G_{\text{unit}})$. Positive dealer gamma ($G_{\text{unit}} > 0$) forces contrarian hedging that compresses realized volatility, whereas negative dealer gamma ($G_{\text{unit}} < 0$) induces pro-cyclical hedging that amplifies volatility and risks a liquidity singularity as $\kappa G_{\text{unit}} \to -1$.

$$\sigma_{\text{eff}} = \frac{\sigma_0}{1 + \kappa\, S^2\, \Gamma_{\text{net}}} = \frac{\sigma_0}{1 + 100\,\kappa\,\mathrm{GEX}_{1\%}}$$

- **Verified Script:** [`scripts/positive-vs-negative-dealer-gamma-volatility.py`](scripts/positive-vs-negative-dealer-gamma-volatility.py) · **Interactive Notebook:** [Open in Google Colab](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/positive-vs-negative-dealer-gamma-volatility.ipynb)
- **Full Derivation & Proof:** [Read Open Lecture](https://rsmonographs.com/learn/positive-vs-negative-dealer-gamma-volatility?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lecture) · **Browser Lab:** [Simulator](https://rsmonographs.com/labs/gamma-exposure-gex-0dte?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lab)
- **Common Failure Mode:** *Dealers hedge continuously at infinitesimal increments.* → Volatility amplification appears in sharp late-day surges rather than smooth continuous scaling throughout the session.

### 4. 0DTE Pin Risk & Charm Flows in the Final Two Hours of Expiration

Charm ($\partial\Delta/\partial t = -\partial\Delta/\partial\tau$) measures how rapidly an option's delta decays with the passage of time. In the final two hours of a 0DTE session, OTM deltas collapse toward $0$ and ITM deltas race toward $\pm 1$ at rates scaling like $\tau^{-1}$. For dealers holding net short OTM puts or calls, charm forces steady mechanical futures buying or selling even when spot price does not move at all.

$$\mathrm{Charm}_{\text{call}} = \frac{\partial \Delta_C}{\partial t} = -\frac{\partial \Delta_C}{\partial \tau} = q e^{-q\tau} N(d_1) - e^{-q\tau}\,\phi(d_1)\,\frac{2(r-q)\tau - d_2\sigma\sqrt{\tau}}{2\tau\sigma\sqrt{\tau}}$$

- **Verified Script:** [`scripts/0dte-pin-risk-charm-dealer-hedging.py`](scripts/0dte-pin-risk-charm-dealer-hedging.py) · **Interactive Notebook:** [Open in Google Colab](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/0dte-pin-risk-charm-dealer-hedging.ipynb)
- **Full Derivation & Proof:** [Read Open Lecture](https://rsmonographs.com/learn/0dte-pin-risk-charm-dealer-hedging?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lecture) · **Browser Lab:** [Simulator](https://rsmonographs.com/labs/black-scholes?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lab)
- **Common Failure Mode:** *Time to expiry is measured in 24/7 calendar hours rather than active market trading hours.* → Using 8,760 hours/year underestimates instantaneous 0DTE charm and hedge turnover by more than 5x.

### 5. Vanna & Volga Dealer Flows: When Falling Implied Volatility Forces Buying

Vanna ($\partial\Delta/\partial\sigma = \partial\mathcal{V}/\partial S = -e^{-qT}\phi(d_1)d_2/\sigma$) quantifies how an option's delta shifts when implied volatility changes, while Volga ($\partial^2 V/\partial\sigma^2 = \mathcal{V}\,d_1 d_2/\sigma$) measures vega convexity. When dealers are net short OTM index puts ($d_2 > 0$, $\mathrm{Vanna} < 0$), a drop in implied volatility ($\Delta\sigma < 0$) shrinks put deltas toward zero and forces dealers to buy back short futures hedges—fueling self-reinforcing VIX-crush rallies.

$$\mathrm{Vanna} = \frac{\partial \Delta}{\partial \sigma} = \frac{\partial \mathcal{V}}{\partial S} = -e^{-qT}\,\phi(d_1)\,\frac{d_2}{\sigma}, \qquad \mathrm{Volga} = \frac{\partial^2 V}{\partial \sigma^2} = \mathcal{V}\,\frac{d_1 d_2}{\sigma}$$

- **Verified Script:** [`scripts/vanna-volga-flows-index-options.py`](scripts/vanna-volga-flows-index-options.py) · **Interactive Notebook:** [Open in Google Colab](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/vanna-volga-flows-index-options.ipynb)
- **Full Derivation & Proof:** [Read Open Lecture](https://rsmonographs.com/learn/vanna-volga-flows-index-options?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lecture) · **Browser Lab:** [Simulator](https://rsmonographs.com/labs/black-scholes?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lab)
- **Common Failure Mode:** *All volatility changes occur as parallel shifts across strikes.* → Using a single VIX change understates true OTM put Vanna flows on equity indices.

### 6. SPX vs. SPY 0DTE Microstructure: Cash Settlement, AM/PM Expiry & Pin Assignment

SPX 0DTE options are European-style and cash-settled at 16:00 ET with zero after-hours assignment exposure, whereas SPY 0DTE options are American-style, physically settled into 100 ETF shares, and exercisable until the 17:30 ET OCC contrarian cutoff. That 90-minute post-close window grants SPY buyers a free after-hours option, exposing short-SPY writers to expected unhedged losses $\mathbb{E}[(K - S_{\text{AH}})^+]$ even after closing OTM at 16:00 ET.

$$\mathbb{E}\!\left[L_{\text{pin}}\right] = N\, M\, \left[(K - S_{16:00})\,\Phi\!\left(\frac{K - S_{16:00}}{\sigma_{\text{AH}}}\right) + \sigma_{\text{AH}}\,\phi\!\left(\frac{K - S_{16:00}}{\sigma_{\text{AH}}}\right)\right]$$

- **Verified Script:** [`scripts/spx-vs-spy-0dte-settlement-microstructure.py`](scripts/spx-vs-spy-0dte-settlement-microstructure.py) · **Interactive Notebook:** [Open in Google Colab](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/spx-vs-spy-0dte-settlement-microstructure.ipynb)
- **Full Derivation & Proof:** [Read Open Lecture](https://rsmonographs.com/learn/spx-vs-spy-0dte-settlement-microstructure?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lecture) · **Browser Lab:** [Simulator](https://rsmonographs.com/labs/gamma-exposure-gex-0dte?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lab)
- **Common Failure Mode:** *An OTM SPY option at the 16:00 ET closing bell expires worthless automatically.* → Short SPY option sellers suffer unexpected multi-million-dollar share assignment and overnight gap losses.

### 7. Gamma-Theta Breakeven for 0DTE Straddles: Exact Intraday Move Derivation

For a delta-hedged 0DTE option position ($r = q = 0$), the instantaneous Gamma-Theta P&L balance $\frac{1}{2}\Gamma(\Delta S)^2 + \Theta\Delta t = 0$ yields the exact intraday breakeven spot move $|\Delta S_{\text{BE}}| = S\sigma\sqrt{\Delta t}$—identical to a one-standard-deviation implied move over horizon $\Delta t$. By contrast, an unhedged ATM straddle held to expiration breaks even at $\pm\sqrt{2/\pi}\,S\sigma\sqrt{T} \approx \pm 0.7979\,S\sigma\sqrt{T}$, creating a $20.2\%$ structural wedge between dynamic and static breakevens.

$$|\Delta S_{\text{BE}}(\Delta t)| = \sqrt{\frac{-2\Theta\,\Delta t}{\Gamma}} = S\,\sigma\,\sqrt{\Delta t}, \qquad |\Delta S_{\text{straddle}}(T)| \approx \sqrt{\frac{2}{\pi}}\,S\,\sigma\,\sqrt{T}$$

- **Verified Script:** [`scripts/0dte-gamma-theta-breakeven-move-formula.py`](scripts/0dte-gamma-theta-breakeven-move-formula.py) · **Interactive Notebook:** [Open in Google Colab](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/0dte-gamma-theta-breakeven-move-formula.ipynb)
- **Full Derivation & Proof:** [Read Open Lecture](https://rsmonographs.com/learn/0dte-gamma-theta-breakeven-move-formula?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lecture) · **Browser Lab:** [Simulator](https://rsmonographs.com/labs/black-scholes?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lab)
- **Common Failure Mode:** *Intraday realized volatility is uniform across all 6.5 trading hours.* → Uniform-clock breakevens systematically underprice opening-hour volatility and overprice midday theta.

### 8. Limits of Open-Interest GEX Models: Where Public Option-Chain Estimates Break Down

Public open-interest GEX models assume every call contract is dealer-long and every put contract is dealer-short, yielding $\widehat{\mathrm{GEX}} = \sum G_i(\mathrm{OI}_{C,i} - \mathrm{OI}_{P,i})$. In reality, true dealer inventory equals a signed fraction $c_i = w_{\text{long},i} - w_{\text{short},i} \in [-1, 1]$ of open interest, excluding customer-to-customer trades. Because 0DTE contracts open with zero prior-day OI and frequently carry inverted dealer signs, naive OI models suffer severe sign-flip bias.

$$\mathrm{GEX}_{\text{true}} = \sum_{i} G_i\,\mathrm{OI}_i\,\left(w_{\text{long},i} - w_{\text{short},i}\right), \qquad \mathrm{Bias} = \sum_{i} G_i\,\mathrm{OI}_i\,\left(s_{\text{naive},i} - c_i\right)$$

- **Verified Script:** [`scripts/estimating-dealer-gamma-positioning-limitations.py`](scripts/estimating-dealer-gamma-positioning-limitations.py) · **Interactive Notebook:** [Open in Google Colab](https://colab.research.google.com/github/rs-monographs/0dte-options-gex-python/blob/main/notebooks/estimating-dealer-gamma-positioning-limitations.ipynb)
- **Full Derivation & Proof:** [Read Open Lecture](https://rsmonographs.com/learn/estimating-dealer-gamma-positioning-limitations?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lecture) · **Browser Lab:** [Simulator](https://rsmonographs.com/labs/gamma-exposure-gex-0dte?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=table-lab)
- **Common Failure Mode:** *Public morning open interest captures 0DTE dealer gamma.* → OI-only GEX dashboards miss the largest active intraday hedging flows.


---

## Companion Treatise (Full Reference Monograph)

<table>
  <tr>
    <td width="190" valign="top">
      <a href="https://rsmonographs.com/monographs/0dte-options-gamma-exposure-dealer-flows?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=monograph-page">
        <img src="https://rsmonographs.com/media/flow/covers/0dte-options-gamma-exposure-dealer-flows.webp" alt="0DTE Options, Gamma Exposure (GEX) & Dealer Hedging Flows Cover" width="175" />
      </a>
    </td>
    <td valign="top">
      <h3><a href="https://rsmonographs.com/monographs/0dte-options-gamma-exposure-dealer-flows?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=monograph-page">0DTE Options, Gamma Exposure (GEX) & Dealer Hedging Flows</a></h3>
      <p><em>Short-Dated Volatility Singularities, Market-Maker Delta Hedging, Vanna/Charm Dynamics, Skew & Tail-Risk Structuring on SPX/SPY/QQQ</em></p>
      <ul>
        <li><strong>Scope:</strong> 997 typeset pages · 254+ step-by-step worked problems · 101+ native vector SVG diagrams</li>
        <li><strong>Formats:</strong> Dual Swiss Paper Light &amp; Carbon Obsidian OLED Dark PDFs (KaTeX + verified SciPy/SymPy math)</li>
        <li><strong>Free Proof of Rigor:</strong> <a href="https://rsmonographs.com/preview/0dte-options-gamma-exposure-dealer-flows?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=funnel-6-emails&utm_content=funnel-box-cta#get-sample">Unlock Free 20% Sample PDF (202 pages) + 6-Part Quantitative Briefing</a> (or <a href="https://rsmonographs.com/preview/0dte-options-gamma-exposure-dealer-flows?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=preview-20pct">read the first 20% online in KaTeX</a>)</li>
        <li><strong>Discount &amp; L&amp;D Reimbursement:</strong> 15% off with `LAUNCH15` (20% off for students/faculty with `ACADEMIC20`). Automatic VAT/tax receipts issued at checkout for corporate L&amp;D / study-budget reimbursement.</li>
      </ul>
      <p><strong>Links:</strong> [Read First 20% Online (KaTeX)](https://rsmonographs.com/preview/0dte-options-gamma-exposure-dealer-flows?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=preview-20pct) · [Get Free 202-Page PDF + 6-Part Briefing](https://rsmonographs.com/preview/0dte-options-gamma-exposure-dealer-flows?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=funnel-6-emails&utm_content=funnel-box-cta#get-sample) · [Full Table of Contents](https://rsmonographs.com/monographs/0dte-options-gamma-exposure-dealer-flows?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=monograph-page) · [Digital Edition ($64) on Gumroad](https://gum.co/rabmoj?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=checkout-gumroad)</p>
    </td>
  </tr>
</table>

### Related Monographs in This Curriculum

- **[Stochastic Derivatives from First Principles](https://rsmonographs.com/monographs/stochastic-derivatives-from-first-principles?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=secondary-monograph)** — 915 pp. · 259+ worked problems · [Free 20% Preview & PDF Briefing](https://rsmonographs.com/preview/stochastic-derivatives-from-first-principles?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=funnel-6-emails&utm_content=secondary-sample-funnel#get-sample)
- **[Algorithmic Market Making & Volatility Arbitrage](https://rsmonographs.com/monographs/algorithmic-market-making-volatility-arbitrage?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=track-01&utm_content=secondary-monograph)** — 1087 pp. · 180+ worked problems · [Free 20% Preview & PDF Briefing](https://rsmonographs.com/preview/algorithmic-market-making-volatility-arbitrage?utm_source=github&utm_medium=0dte-options-gex-python&utm_campaign=funnel-6-emails&utm_content=secondary-sample-funnel#get-sample)

---

## Explore the Rest of the RS Monographs GitHub Network

- **Central Index, All 118 Volumes & Official Errata:** [`rs-monographs/quantitative-monographs-labs`](https://github.com/rs-monographs/quantitative-monographs-labs)
- [`rs-monographs/stochastic-derivatives-black-scholes-frm-python`](https://github.com/rs-monographs/stochastic-derivatives-black-scholes-frm-python) — Stochastic Derivatives, FRM Risk & CFA Quantitative Core
- [`rs-monographs/prop-firm-drawdown-kelly-python`](https://github.com/rs-monographs/prop-firm-drawdown-kelly-python) — Prop Firm Drawdown Mathematics & Optimal Position Sizing
- [`rs-monographs/systematic-trading-backtest-validation-python`](https://github.com/rs-monographs/systematic-trading-backtest-validation-python) — Systematic Trading Validation, Order Flow & Crypto Perpetuals

---

## Errata, Bug Reports & Academic Citation

- **Found a typo, edge case, or numerical discrepancy?** Report it in the [Official RS Monographs Errata Tracker](https://github.com/rs-monographs/quantitative-monographs-labs/issues/new?template=errata.yml).
- **Citation:** Click **"Cite this repository"** in the GitHub sidebar (powered by [`CITATION.cff`](CITATION.cff)) or use BibTeX:

```bibtex
@software{rsmonographs_0dte_options_gex_python,
  author = {RS Monographs Editorial Desk},
  title  = {0DTE Options, Dealer Gamma Exposure (GEX) & Pin Risk — Verified Python Companion Laboratories},
  year   = {2026},
  url    = {https://github.com/rs-monographs/0dte-options-gex-python},
  note   = {Companion code for 0DTE Options, Gamma Exposure (GEX) & Dealer Hedging Flows (https://rsmonographs.com/tracks/0dte-options-dealer-gamma)}
}
```

## License

All Python scripts and Jupyter notebooks in this repository are released under the **MIT License** (see [`LICENSE`](LICENSE)). Linked full-text monographs, sample PDFs, and editorial diagrams remain **Copyright © 2026 RS Monographs — All Rights Reserved**.

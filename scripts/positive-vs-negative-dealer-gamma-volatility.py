"""
RS Monographs — Verified Companion Python Script
Lecture: Positive vs. Negative Dealer Gamma: Why Hedging Flows Compress or Amplify Volatility
Canonical URL: https://rsmonographs.com/learn/positive-vs-negative-dealer-gamma-volatility
Interactive Lab: https://rsmonographs.com/labs/gamma-exposure-gex-0dte
"""

import math
import numpy as np

def effective_vol_linear(sigma0, kappa, gex_1pct_usd):
    gex_unit = 100.0 * gex_1pct_usd
    lam = kappa * gex_unit
    if lam <= -1.0:
        return float('inf')
    return sigma0 / (1.0 + lam)

sigma0 = 0.15            # 15% baseline annualized vol
kappa = 2.5e-12          # 25 bps price impact per $1B flow
gex_neg = -1.2e9         # -$1.2B per 1% move
gex_pos = +1.2e9         # +$1.2B per 1% move

sig_neg = effective_vol_linear(sigma0, kappa, gex_neg)
sig_pos = effective_vol_linear(sigma0, kappa, gex_pos)

# Fixed-point iterative simulation cross-check (r_{k+1} = r0 - lam * r_k)
rng = np.random.default_rng(42)
r0_samples = rng.normal(0.0, sigma0 / math.sqrt(252.0), size=200000)
lam_neg = kappa * 100.0 * gex_neg
r_iter = r0_samples.copy()
for _ in range(40):
    r_iter = r0_samples - lam_neg * r_iter
sig_neg_mc = float(np.std(r_iter) * math.sqrt(252.0))

print(f"Baseline Volatility sigma_0:   {sigma0*100:.2f}%")
print(f"Positive GEX (+$1.2B) Vol:     {sig_pos*100:.4f}% (compression {(sig_pos/sigma0 - 1)*100:+.2f}%)")
print(f"Negative GEX (-$1.2B) Vol:     {sig_neg*100:.4f}% (amplification {(sig_neg/sigma0 - 1)*100:+.2f}%)")
print(f"Fixed-Point MC Cross-Check:    {sig_neg_mc*100:.4f}% (exact: {sig_neg*100:.4f}%)")

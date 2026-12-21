"""
RS Monographs — Verified Companion Python Script
Lecture: Limits of Open-Interest GEX Models: Where Public Option-Chain Estimates Break Down
Canonical URL: https://rsmonographs.com/learn/estimating-dealer-gamma-positioning-limitations
Interactive Lab: https://rsmonographs.com/labs/gamma-exposure-gex-0dte
"""

import numpy as np

# Single-strike bias benchmark: 20,000 calls, $0.05M per contract per 1% move
oi_calls = 20000
g_per_contract_m = 0.05
gross_gex_m = oi_calls * g_per_contract_m  # $1000M naive estimate

w_long, w_short, w_c2c = 0.35, 0.45, 0.20
assert abs(w_long + w_short + w_c2c - 1.0) < 1e-12

c_true = w_long - w_short
gex_naive_m = +1.0 * gross_gex_m
gex_true_m = c_true * gross_gex_m
bias_m = gex_naive_m - gex_true_m

# Monte Carlo validation across 10,000 random strikes (c_i ~ Beta-shifted with mean 0.35, std 0.30)
rng = np.random.default_rng(123)
c_samples = np.clip(rng.normal(0.35, 0.30, size=10000), -1.0, 1.0)
rmse_naive = float(np.sqrt(np.mean((1.0 - c_samples)**2)))
rmse_shrunk = float(np.sqrt(np.mean((np.mean(c_samples) - c_samples)**2)))
sign_flip_rate = float(np.mean(c_samples < 0.0))

print(f"Naive Public OI Call GEX:  +${gex_naive_m:.2f}M")
print(f"True Net Dealer Call GEX:  ${gex_true_m:.2f}M (bias: +${bias_m:.2f}M)")
print(f"Unshrunk vs Shrunk RMSE:   {rmse_naive:.4f} vs {rmse_shrunk:.4f} (per $1 gross gamma)")
print(f"Empirical Sign-Flip Rate:  {sign_flip_rate*100:.2f}% of call strikes")

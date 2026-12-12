"""
RS Monographs — Verified Companion Python Script
Lecture: Vanna & Volga Dealer Flows: When Falling Implied Volatility Forces Buying
Canonical URL: https://rsmonographs.com/learn/vanna-volga-flows-index-options
Interactive Lab: https://rsmonographs.com/labs/black-scholes
"""

import math
from scipy.stats import norm

def bs_put_delta(S, K, T, r, q, sigma):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return math.exp(-q * T) * (norm.cdf(d1) - 1.0)

def bs_vanna_volga(S, K, T, r, q, sigma):
    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    vega = S * math.exp(-q * T) * norm.pdf(d1) * sqrt_t
    vanna = -math.exp(-q * T) * norm.pdf(d1) * d2 / sigma
    volga = vega * d1 * d2 / sigma
    return vanna, volga, vega

S, K, T, r, q, sigma = 5000.0, 4750.0, 30.0 / 252.0, 0.05, 0.015, 0.20
contracts, M, d_sigma = 10000, 100.0, -0.02

vanna, volga, vega = bs_vanna_volga(S, K, T, r, q, sigma)
# Finite-difference check on Vanna = dDelta/dSigma
eps = 1e-6
vanna_fd = (bs_put_delta(S, K, T, r, q, sigma + eps) - bs_put_delta(S, K, T, r, q, sigma - eps)) / (2.0 * eps)

flow_linear_m = (vanna * d_sigma) * contracts * M * S / 1e6
delta_shift_exact = bs_put_delta(S, K, T, r, q, sigma + d_sigma) - bs_put_delta(S, K, T, r, q, sigma)
flow_exact_m = delta_shift_exact * contracts * M * S / 1e6

print(f"Exact Vanna:                {vanna:.6f} (FD: {vanna_fd:.6f})")
print(f"Volga (Vomma):              {volga:.2f} USD/vol^2 | Vega: {vega:.2f}")
print(f"1st-Order Vanna Buy Flow:  +${flow_linear_m:.4f}M (for -2 vol pts)")
print(f"Exact Re-Priced Buy Flow:  +${flow_exact_m:.4f}M (nonlinearity: {(flow_exact_m/flow_linear_m - 1)*100:+.2f}%)")

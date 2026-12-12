"""
RS Monographs — Verified Companion Python Script
Lecture: What Is Dealer Gamma Exposure (GEX)? Exact Formula, Sign Conventions & Units
Canonical URL: https://rsmonographs.com/learn/dealer-gamma-exposure-gex-formula-units
Interactive Lab: https://rsmonographs.com/labs/gamma-exposure-gex-0dte
"""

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

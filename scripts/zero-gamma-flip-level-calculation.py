"""
RS Monographs — Verified Companion Python Script
Lecture: Zero-Gamma Flip Level: How to Compute the Regime Boundary from an Option Chain
Canonical URL: https://rsmonographs.com/learn/zero-gamma-flip-level-calculation
Interactive Lab: https://rsmonographs.com/labs/gamma-exposure-gex-0dte
"""

import math
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

def chain_gex_1pct(S, strikes, call_oi, put_oi, T, sigma, r=0.0, q=0.0, M=100.0):
    s_sqrt_t = sigma * math.sqrt(T)
    d1 = (np.log(S / strikes) + (r - q + 0.5 * sigma**2) * T) / s_sqrt_t
    gamma = math.exp(-q * T) * norm.pdf(d1) / (S * s_sqrt_t)
    return float(np.sum(gamma * M * (S**2) * 0.01 * (call_oi - put_oi)))

# Two-strike analytical benchmark: K1=95 (6000 puts), K2=105 (4000 calls)
K1, K2, OI_P, OI_C = 95.0, 105.0, 6000.0, 4000.0
T, sigma = 5.0 / 252.0, 0.20

# Exact closed-form formula
ln_s_flip = 0.5 * (math.log(K1) + math.log(K2)) - 0.5 * sigma**2 * T + (sigma**2 * T / math.log(K2 / K1)) * math.log(OI_P / OI_C)
S_flip_exact = math.exp(ln_s_flip)

# Numerical Brent root-finding cross-check
strikes = np.array([K1, K2])
call_oi = np.array([0.0, OI_C])
put_oi = np.array([OI_P, 0.0])
S_flip_brent = brentq(lambda s: chain_gex_1pct(s, strikes, call_oi, put_oi, T, sigma), 90.0, 110.0)

# Local transition slope (GEX speed) at flip level
h = 0.01
slope_at_flip = (chain_gex_1pct(S_flip_brent + h, strikes, call_oi, put_oi, T, sigma) - chain_gex_1pct(S_flip_brent - h, strikes, call_oi, put_oi, T, sigma)) / (2 * h)

print(f"Analytical Zero-Gamma Flip: {S_flip_exact:.6f}")
print(f"Brent Root-Finder Flip:     {S_flip_brent:.6f} (diff: {abs(S_flip_exact - S_flip_brent):.2e})")
print(f"Net GEX at Flip Level:      ${chain_gex_1pct(S_flip_brent, strikes, call_oi, put_oi, T, sigma):.2e}")
print(f"Regime Slope G'(S_flip):    ${slope_at_flip/1e6:.4f}M per 1% per $1 spot")

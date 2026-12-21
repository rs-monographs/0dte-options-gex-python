"""
RS Monographs — Verified Companion Python Script
Lecture: Gamma-Theta Breakeven for 0DTE Straddles: Exact Intraday Move Derivation
Canonical URL: https://rsmonographs.com/learn/0dte-gamma-theta-breakeven-move-formula
Interactive Lab: https://rsmonographs.com/labs/black-scholes
"""

import math
from scipy.stats import norm

def bs_atm_straddle_greeks(S, K, T, r, q, sigma):
    sqrt_t = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    call = S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    put = K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)
    gamma_each = math.exp(-q * T) * norm.pdf(d1) / (S * sigma * sqrt_t)
    theta_c = -S * math.exp(-q * T) * norm.pdf(d1) * sigma / (2.0 * sqrt_t) - r * K * math.exp(-r * T) * norm.cdf(d2) + q * S * math.exp(-q * T) * norm.cdf(d1)
    theta_p = -S * math.exp(-q * T) * norm.pdf(d1) * sigma / (2.0 * sqrt_t) + r * K * math.exp(-r * T) * norm.cdf(-d2) - q * S * math.exp(-q * T) * norm.cdf(-d1)
    return call + put, 2.0 * gamma_each, theta_c + theta_p

S, K, sigma, r, q = 5200.0, 5200.0, 0.16, 0.0, 0.0
T_day = 1.0 / 252.0
dt_1h = 1.0 / (6.5 * 252.0)

straddle_px, gamma_str, theta_str = bs_atm_straddle_greeks(S, K, T_day, r, q, sigma)
be_1h_formula = S * sigma * math.sqrt(dt_1h)
be_1h_from_greeks = math.sqrt(-2.0 * theta_str * dt_1h / gamma_str)
be_day_dynamic = S * sigma * math.sqrt(T_day)
straddle_approx = math.sqrt(2.0 / math.pi) * be_day_dynamic

print(f"1-Hour Gamma-Theta Breakeven: {be_1h_formula:.4f} pts (from -2*Th/G: {be_1h_from_greeks:.4f} pts)")
print(f"1-Day Dynamic Breakeven:      {be_day_dynamic:.4f} pts")
print(f"Exact ATM Straddle Price:     {straddle_px:.4f} pts (sqrt(2/pi) approx: {straddle_approx:.4f} pts)")
print(f"Static / Dynamic Ratio:       {straddle_px / be_day_dynamic:.6f} (sqrt(2/pi) = {math.sqrt(2/math.pi):.6f})")

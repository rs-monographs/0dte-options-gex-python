"""
RS Monographs — Verified Companion Python Script
Lecture: 0DTE Pin Risk & Charm Flows in the Final Two Hours of Expiration
Canonical URL: https://rsmonographs.com/learn/0dte-pin-risk-charm-dealer-hedging
Interactive Lab: https://rsmonographs.com/labs/black-scholes
"""

import math
from scipy.stats import norm

def bs_call_delta(S, K, tau, r, q, sigma):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * tau) / (sigma * math.sqrt(tau))
    return math.exp(-q * tau) * norm.cdf(d1)

def bs_call_charm(S, K, tau, r, q, sigma):
    sqrt_tau = math.sqrt(tau)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    ddelta_dtau = -q * math.exp(-q * tau) * norm.cdf(d1) + math.exp(-q * tau) * norm.pdf(d1) * (2.0 * (r - q) * tau - d2 * sigma * sqrt_tau) / (2.0 * tau * sigma * sqrt_tau)
    return -ddelta_dtau  # calendar-time charm dDelta/dt

S, K, r, q, sigma = 5000.0, 5030.0, 0.05, 0.0, 0.15
hours_per_year = 6.5 * 252.0
tau = 2.0 / hours_per_year
dt_1h = 1.0 / hours_per_year

charm_yr = bs_call_charm(S, K, tau, r, q, sigma)
charm_per_hr = charm_yr * dt_1h

# Central finite-difference verification of -dDelta/dtau
eps = 1e-8
charm_fd_hr = -(bs_call_delta(S, K, tau + eps, r, q, sigma) - bs_call_delta(S, K, tau - eps, r, q, sigma)) / (2.0 * eps) * dt_1h
delta_now = bs_call_delta(S, K, tau, r, q, sigma)
delta_1h_later = bs_call_delta(S, K, tau - dt_1h, r, q, sigma)

print(f"Current OTM Call Delta (2h left):   {delta_now:.6f}")
print(f"Instantaneous Charm (per 1h):       {charm_per_hr:.6f} delta/hr")
print(f"Finite-Diff Charm Cross-Check:      {charm_fd_hr:.6f} delta/hr (err: {abs(charm_per_hr - charm_fd_hr):.2e})")
print(f"Exact Discrete 1h Delta Change:     {delta_1h_later - delta_now:.6f} (to {delta_1h_later:.6f})")

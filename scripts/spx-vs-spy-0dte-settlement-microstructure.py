"""
RS Monographs — Verified Companion Python Script
Lecture: SPX vs. SPY 0DTE Microstructure: Cash Settlement, AM/PM Expiry & Pin Assignment
Canonical URL: https://rsmonographs.com/learn/spx-vs-spy-0dte-settlement-microstructure
Interactive Lab: https://rsmonographs.com/labs/gamma-exposure-gex-0dte
"""

import math
import numpy as np
from scipy.stats import norm

def spy_pin_expected_loss(S_close, K, sigma_ah, contracts, M=100.0):
    z = (K - S_close) / sigma_ah
    p_assign = norm.cdf(z)
    loss_per_share = (K - S_close) * p_assign + sigma_ah * norm.pdf(z)
    return p_assign, loss_per_share, loss_per_share * contracts * M

S_close, K, sigma_ah, contracts = 500.10, 500.00, 1.50, 100
p_assign, loss_sh, total_loss = spy_pin_expected_loss(S_close, K, sigma_ah, contracts)

# Monte Carlo cross-check of 16:00-17:30 ET contrarian exercise
rng = np.random.default_rng(7)
s_ah = S_close + rng.normal(0.0, sigma_ah, size=500000)
payoffs = np.maximum(K - s_ah, 0.0)
p_assign_mc = float(np.mean(s_ah < K))
total_loss_mc = float(np.mean(payoffs) * contracts * 100.0)

# SPX equivalent (10 contracts at K=5000, S_close=5001.00) expires cleanly OTM at 16:00 ET
spx_loss = 0.0

print(f"SPY Contrarian Assignment Prob: {p_assign*100:.3f}% (MC: {p_assign_mc*100:.3f}%)")
print(f"Expected Loss per SPY Share:    ${loss_sh:.5f}")
print(f"Total Expected SPY Pin Loss:    ${total_loss:.2f} (MC: ${total_loss_mc:.2f})")
print(f"SPX Cash-Settled 16:00 Loss:    ${spx_loss:.2f} (pin differential: ${total_loss - spx_loss:.2f})")

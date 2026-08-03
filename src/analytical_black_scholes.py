import numpy as np
from scipy.stats import norm

def black_scholes_call(S, K, T, r, sigma):
    """Analytical Black-Scholes formula for a European Call Option."""
    if T <= 0:
        return max(S - K, 0.0)
    
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
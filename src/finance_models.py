import numpy as np


def continuous_compounding(t, S, r):
    """
    dS/dt = r * S
    S: Current value of the asset
    r: Risk-free interest rate (constant)
    """
    return r * S


def retirement_accumulation(t, S, r, k):
    """
    dS/dt = r * S + k
    S: Current savings balance
    r: Annual interest rate
    k: Annual continuous contribution rate
    """
    return r * S + k


def mean_reverting_interest(t, r_val, k_speed, theta):
    """
    dr/dt = k_speed * (theta - r_val)
    r_val: Current interest rate
    k_speed: Speed of mean reversion
    theta: Long-term mean rate
    """
    return k_speed * (theta - r_val)

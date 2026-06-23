"""Analytical Black-Scholes pricer (zero dividends)."""
import numpy as np
from scipy.stats import norm


def bs_price(S0: float, K: float, T: float, r: float, sigma: float,
             option_type: str) -> float:
    if T <= 0:
        if option_type == "call":
            return max(S0 - K, 0.0)
        return max(K - S0, 0.0)

    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)


def bs_greeks(S0: float, K: float, T: float, r: float, sigma: float,
              option_type: str) -> dict:
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    sign = 1 if option_type == "call" else -1

    delta = sign * norm.cdf(sign * d1)
    gamma = norm.pdf(d1) / (S0 * sigma * np.sqrt(T))
    vega = S0 * norm.pdf(d1) * np.sqrt(T) / 100  # per 1% vol move
    theta = (-(S0 * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
             - sign * r * K * np.exp(-r * T) * norm.cdf(sign * d2)) / 252
    rho = sign * K * T * np.exp(-r * T) * norm.cdf(sign * d2) / 100  # per 1% rate move

    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}

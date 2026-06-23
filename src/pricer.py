"""
Monte Carlo option pricing engine.

Supports: European, Asian, Barrier (knock-in/out), American (LSMC).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

from .simulator import simulate_paths
from .payoffs import (european_payoff, asian_payoff,
                      barrier_payoff, american_payoff_lsmc)
from .black_scholes import bs_price, bs_greeks


@dataclass
class PricingResult:
    price: float
    std_error: float
    ci_lower: float
    ci_upper: float
    payoffs: np.ndarray          # raw discounted payoffs per path
    paths: np.ndarray            # simulated price paths (subset for plotting)
    bs_price: float | None = None
    greeks: dict = field(default_factory=dict)


def price_option(
    S0: float,
    K: float,
    r: float,
    sigma: float,
    option_type: str = "call",          # "call" or "put"
    option_style: str = "european",     # "european", "asian", "barrier", "american"
    T: float | None = None,             # time to maturity in years
    expiry_days: int | None = None,     # alternative to T
    n_simulations: int = 50_000,
    barrier: float | None = None,
    barrier_type: str = "down-and-out", # up-and-in / down-and-in / up-and-out / down-and-out
    asian_average: str = "arithmetic",
    seed: int | None = 42,
    compute_greeks: bool = False,
) -> PricingResult:
    # Resolve T / expiry_days
    if T is None and expiry_days is None:
        raise ValueError("Provide either T or expiry_days.")
    if expiry_days is None:
        expiry_days = round(T * 252)
    if T is None:
        T = expiry_days / 252

    paths, dt = simulate_paths(S0, r, sigma, T, n_simulations, expiry_days, seed)

    style = option_style.lower()
    if style == "european":
        payoffs = european_payoff(paths, K, r, T, option_type)
    elif style == "asian":
        payoffs = asian_payoff(paths, K, r, T, option_type, asian_average)
    elif style == "barrier":
        if barrier is None:
            raise ValueError("barrier level required for barrier options.")
        payoffs = barrier_payoff(paths, K, r, T, option_type, barrier, barrier_type)
    elif style == "american":
        payoffs = american_payoff_lsmc(paths, K, r, dt, option_type)
    else:
        raise ValueError(f"Unknown option_style: {option_style}")

    price = float(payoffs.mean())
    se = float(payoffs.std(ddof=1) / np.sqrt(n_simulations))
    ci_lower = price - 1.96 * se
    ci_upper = price + 1.96 * se

    # Black-Scholes comparison (European only)
    analytic = None
    if style == "european":
        analytic = bs_price(S0, K, T, r, sigma, option_type)

    greeks = {}
    if compute_greeks:
        if style == "european":
            greeks = bs_greeks(S0, K, T, r, sigma, option_type)
        else:
            greeks = _numerical_greeks(
                S0, K, r, sigma, option_type, option_style,
                T, expiry_days, n_simulations, barrier, barrier_type,
                asian_average, seed
            )

    # Return a subset of paths to keep memory manageable
    n_plot = min(200, n_simulations)
    return PricingResult(
        price=price,
        std_error=se,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        payoffs=payoffs,
        paths=paths[:n_plot],
        bs_price=analytic,
        greeks=greeks,
    )


def _numerical_greeks(S0, K, r, sigma, option_type, option_style,
                      T, expiry_days, n_simulations, barrier, barrier_type,
                      asian_average, seed) -> dict:
    """Finite-difference Greeks (bump-and-reprice)."""
    def _p(S0_=S0, sigma_=sigma, r_=r, T_=T):
        return price_option(
            S0=S0_, K=K, r=r_, sigma=sigma_, option_type=option_type,
            option_style=option_style, T=T_, expiry_days=expiry_days,
            n_simulations=n_simulations, barrier=barrier,
            barrier_type=barrier_type, asian_average=asian_average, seed=seed,
        ).price

    dS = S0 * 0.01
    p0 = _p()
    p_up = _p(S0_=S0 + dS)
    p_dn = _p(S0_=S0 - dS)

    delta = (p_up - p_dn) / (2 * dS)
    gamma = (p_up - 2 * p0 + p_dn) / (dS ** 2)

    dvol = 0.001
    vega = (_p(sigma_=sigma + dvol) - _p(sigma_=sigma - dvol)) / (2 * dvol) / 100

    dT = 1 / 252
    theta = (_p(T_=T - dT) - p0) / dT / 252 if T > dT else float("nan")

    dr = 0.0001
    rho = (_p(r_=r + dr) - _p(r_=r - dr)) / (2 * dr) / 100

    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}

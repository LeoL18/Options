"""Visualization helpers for the MC pricing engine."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f9fa",
    "axes.grid": True,
    "grid.color": "white",
    "grid.linewidth": 1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "sans-serif",
}


def plot_paths(paths: np.ndarray, S0: float, K: float, T: float,
               n_show: int = 100, title: str = "Simulated GBM Paths") -> plt.Figure:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 5))
        t = np.linspace(0, T * 252, paths.shape[1])
        for path in paths[:n_show]:
            ax.plot(t, path, lw=0.5, alpha=0.35, color="#4C72B0")
        ax.axhline(K, color="#e74c3c", lw=1.5, ls="--", label=f"Strike K={K}")
        ax.axhline(S0, color="#2ecc71", lw=1.5, ls=":", label=f"S0={S0}")
        ax.set_xlabel("Trading Days")
        ax.set_ylabel("Price")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.legend()
        fig.tight_layout()
    return fig


def plot_payoff_dist(payoffs: np.ndarray, price: float,
                     ci_lower: float, ci_upper: float,
                     title: str = "Payoff Distribution") -> plt.Figure:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 4))
        non_zero = payoffs[payoffs > 0]
        ax.hist(non_zero, bins=60, color="#4C72B0", edgecolor="white",
                linewidth=0.4, density=True, alpha=0.85)
        ax.axvline(price, color="#e74c3c", lw=2, label=f"MC price: {price:.4f}")
        ax.axvspan(ci_lower, ci_upper, alpha=0.15, color="#e74c3c", label="95% CI")
        zero_frac = (payoffs == 0).mean()
        ax.set_title(f"{title}  (zero-payoff paths: {zero_frac:.1%})",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Discounted Payoff")
        ax.set_ylabel("Density")
        ax.legend()
        fig.tight_layout()
    return fig


def plot_convergence(S0: float, K: float, r: float, sigma: float,
                     T: float, expiry_days: int, option_type: str,
                     option_style: str, seed: int = 42,
                     n_max: int = 50_000, n_points: int = 30,
                     barrier: float | None = None,
                     barrier_type: str = "down-and-out",
                     asian_average: str = "arithmetic",
                     bs_ref: float | None = None) -> plt.Figure:
    from .pricer import price_option

    sim_counts = np.unique(np.logspace(1.5, np.log10(n_max), n_points).astype(int))
    prices, ci_lo, ci_hi = [], [], []

    for n in sim_counts:
        res = price_option(
            S0=S0, K=K, r=r, sigma=sigma, option_type=option_type,
            option_style=option_style, T=T, expiry_days=expiry_days,
            n_simulations=int(n), barrier=barrier, barrier_type=barrier_type,
            asian_average=asian_average, seed=seed,
        )
        prices.append(res.price)
        ci_lo.append(res.ci_lower)
        ci_hi.append(res.ci_upper)

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(sim_counts, prices, color="#4C72B0", lw=1.8, label="MC estimate")
        ax.fill_between(sim_counts, ci_lo, ci_hi, alpha=0.2,
                        color="#4C72B0", label="95% CI")
        if bs_ref is not None:
            ax.axhline(bs_ref, color="#e74c3c", ls="--", lw=1.5,
                       label=f"BS price: {bs_ref:.4f}")
        ax.set_xscale("log")
        ax.set_xlabel("Number of Simulations")
        ax.set_ylabel("Option Price")
        ax.set_title("Convergence of Monte Carlo Estimate", fontsize=12, fontweight="bold")
        ax.legend()
        fig.tight_layout()
    return fig


def plot_bs_comparison(S0: float, K_range, r: float, sigma: float, T: float,
                       expiry_days: int, option_type: str,
                       n_simulations: int = 30_000) -> plt.Figure:
    from .pricer import price_option
    from .black_scholes import bs_price as bsp

    mc_prices, bs_prices = [], []
    for K in K_range:
        res = price_option(
            S0=S0, K=K, r=r, sigma=sigma, option_type=option_type,
            option_style="european", T=T, expiry_days=expiry_days,
            n_simulations=n_simulations,
        )
        mc_prices.append(res.price)
        bs_prices.append(bsp(S0, K, T, r, sigma, option_type))

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(K_range, bs_prices, color="#e74c3c", lw=2, label="Black-Scholes")
        ax.plot(K_range, mc_prices, color="#4C72B0", lw=2, ls="--",
                label=f"Monte Carlo (n={n_simulations:,})")
        ax.axvline(S0, color="grey", ls=":", lw=1, label=f"ATM (S0={S0})")
        ax.set_xlabel("Strike K")
        ax.set_ylabel("Option Price")
        opt_label = option_type.capitalize()
        ax.set_title(f"European {opt_label}: MC vs Black-Scholes", fontsize=12,
                     fontweight="bold")
        ax.legend()
        fig.tight_layout()
    return fig

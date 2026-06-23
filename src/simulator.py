"""GBM path simulator."""
import numpy as np


def simulate_paths(S0: float, r: float, sigma: float, T: float, n_simulations: int,
                   expiry_days: int, seed: int | None = None) -> tuple[np.ndarray, float]:
    """
    Simulate GBM paths under risk-neutral measure (zero dividends).

    Returns
    -------
    paths : ndarray of shape (n_simulations, n_steps + 1)
    dt    : time step in years
    """
    rng = np.random.default_rng(seed)

    dt = (0.5 / 252) if expiry_days < 30 else (1.0 / 252)
    n_steps = max(1, round(T / dt))

    # Exact GBM increments
    Z = rng.standard_normal((n_simulations, n_steps))
    log_increments = (r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * Z

    paths = np.empty((n_simulations, n_steps + 1))
    paths[:, 0] = S0
    np.exp(log_increments, out=paths[:, 1:])
    np.cumprod(paths, axis=1, out=paths)

    return paths, dt

"""Payoff calculators for each supported option style."""
import numpy as np


def european_payoff(paths: np.ndarray, K: float, r: float, T: float,
                    option_type: str) -> np.ndarray:
    ST = paths[:, -1]
    if option_type == "call":
        payoffs = np.maximum(ST - K, 0)
    else:
        payoffs = np.maximum(K - ST, 0)
    return np.exp(-r * T) * payoffs


def asian_payoff(paths: np.ndarray, K: float, r: float, T: float,
                 option_type: str, asian_average: str = "arithmetic") -> np.ndarray:
    if asian_average == "arithmetic":
        avg = paths[:, 1:].mean(axis=1)
    else:
        avg = np.exp(np.log(paths[:, 1:]).mean(axis=1))

    if option_type == "call":
        payoffs = np.maximum(avg - K, 0)
    else:
        payoffs = np.maximum(K - avg, 0)
    return np.exp(-r * T) * payoffs


def barrier_payoff(paths: np.ndarray, K: float, r: float, T: float,
                   option_type: str, barrier: float, barrier_type: str) -> np.ndarray:
    """Discrete barrier monitoring at each simulated step."""
    price_paths = paths[:, 1:]  # exclude t=0

    if barrier_type == "up-and-in":
        activated = (price_paths.max(axis=1) >= barrier)
    elif barrier_type == "down-and-in":
        activated = (price_paths.min(axis=1) <= barrier)
    elif barrier_type == "up-and-out":
        activated = (price_paths.max(axis=1) < barrier)
    elif barrier_type == "down-and-out":
        activated = (price_paths.min(axis=1) > barrier)
    else:
        raise ValueError(f"Unknown barrier_type: {barrier_type}")

    ST = paths[:, -1]
    if option_type == "call":
        vanilla = np.maximum(ST - K, 0)
    else:
        vanilla = np.maximum(K - ST, 0)

    payoffs = vanilla * activated
    return np.exp(-r * T) * payoffs


def american_payoff_lsmc(paths: np.ndarray, K: float, r: float, dt: float,
                          option_type: str) -> np.ndarray:
    """
    Longstaff-Schwartz least-squares Monte Carlo for American options.
    Returns discounted payoff per path.
    """
    n_sim, n_steps_plus1 = paths.shape
    n_steps = n_steps_plus1 - 1
    discount = np.exp(-r * dt)

    if option_type == "call":
        intrinsic = lambda S: np.maximum(S - K, 0)
    else:
        intrinsic = lambda S: np.maximum(K - S, 0)

    # cash flow at expiry
    cash_flow = intrinsic(paths[:, -1]).copy()

    for t in range(n_steps - 1, 0, -1):
        S_t = paths[:, t]
        itm = intrinsic(S_t) > 0

        if itm.sum() < 5:
            cash_flow *= discount
            continue

        # Regress continuation value on Laguerre basis
        S_itm = S_t[itm]
        Y = cash_flow[itm] * discount  # discounted future payoff

        X = np.column_stack([
            np.ones(itm.sum()),
            S_itm,
            S_itm ** 2,
        ])
        coeffs, *_ = np.linalg.lstsq(X, Y, rcond=None)
        continuation = X @ coeffs

        exercise_now = intrinsic(S_itm) > continuation
        exercise_idx = np.where(itm)[0][exercise_now]

        cash_flow *= discount
        cash_flow[exercise_idx] = intrinsic(S_t[exercise_idx]) * (discount ** (n_steps - t))
        # Undo extra discount for those paths (they stop here)
        cash_flow[exercise_idx] = intrinsic(S_t[exercise_idx])
        # Re-discount from t to 0 in the final return
        # We keep track differently: store undiscounted payoff at exercise time
        # and discount at the end. Simpler: store discounted value to t=0.
        steps_remaining = n_steps - t
        cash_flow[exercise_idx] = intrinsic(S_t[exercise_idx]) * (discount ** steps_remaining)

    return cash_flow * discount  # discount one more step (t=1 to t=0)

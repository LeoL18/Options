# Monte Carlo Option Pricing Engine

GBM-based Monte Carlo pricer for equity derivatives.

## Supported Option Styles

| Style | Method |
|-------|--------|
| European call / put | Standard MC |
| Asian (arithmetic avg) | Standard MC |
| Barrier knock-in / knock-out | Discrete monitoring at each step |
| American | Longstaff-Schwartz LSMC |

## Project Structure

```
mc_pricer/
├── src/
│   ├── __init__.py
│   ├── simulator.py      # GBM path simulation
│   ├── payoffs.py        # Payoff calculators per style
│   ├── pricer.py         # Main price_option() function
│   ├── black_scholes.py  # Analytical BS + Greeks
│   └── plots.py          # Matplotlib visualizations
├── notebooks/
│   └── mc_pricing_demo.ipynb   # Full demo with all plots
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
jupyter notebook notebooks/mc_pricing_demo.ipynb
```

## Usage

```python
from src import price_option

# European call
res = price_option(S0=100, K=100, r=0.05, sigma=0.20,
                   option_type="call", option_style="european",
                   expiry_days=60, n_simulations=50_000, seed=42)
print(f"Price: {res.price:.4f}  SE: {res.std_error:.4f}")
print(f"95% CI: [{res.ci_lower:.4f}, {res.ci_upper:.4f}]")
print(f"BS ref: {res.bs_price:.4f}")

# Down-and-out barrier call
barrier_res = price_option(S0=100, K=100, r=0.05, sigma=0.20,
                           option_type="call", option_style="barrier",
                           expiry_days=60, n_simulations=50_000,
                           barrier=90.0, barrier_type="down-and-out")

# American put (LSMC)
am_res = price_option(S0=100, K=100, r=0.05, sigma=0.20,
                      option_type="put", option_style="american",
                      expiry_days=60, n_simulations=50_000)
```

## Simulation Rules

- **≥ 30 expiry days**: 1-day steps (dt = 1/252)
- **< 30 expiry days**: 0.5-day steps (dt = 0.5/252)
- Barrier options monitored discretely at every simulated step
- 252 trading days per year

## Parameters

| Parameter | Description |
|-----------|-------------|
| `S0` | Initial stock price |
| `K` | Strike price |
| `r` | Risk-free rate |
| `sigma` | Volatility |
| `option_type` | `"call"` or `"put"` |
| `option_style` | `"european"`, `"asian"`, `"barrier"`, `"american"` |
| `T` | Time to maturity in years (alternative to `expiry_days`) |
| `expiry_days` | Expiry in trading days |
| `n_simulations` | Number of MC paths |
| `barrier` | Barrier level (required for barrier options) |
| `barrier_type` | `"up-and-in"`, `"down-and-in"`, `"up-and-out"`, `"down-and-out"` |
| `asian_average` | `"arithmetic"` (default) |
| `seed` | Random seed for reproducibility |
| `compute_greeks` | If `True`, returns delta/gamma/vega/theta/rho |

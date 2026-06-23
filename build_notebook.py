"""Generate mc_pricing_demo.ipynb"""
import os
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(src): return nbf.v4.new_markdown_cell(src)
def code(src): return nbf.v4.new_code_cell(src)

# ── Title ──────────────────────────────────────────────────────────────────
cells.append(md("""# Monte Carlo Option Pricing Engine
**GBM-based equity derivatives pricer**  
Supports: European · Asian · Barrier (knock-in/out) · American (LSMC)

---"""))

# ── 0. Setup ───────────────────────────────────────────────────────────────
cells.append(md("## 0. Setup"))
cells.append(code("""\
import sys, os
sys.path.insert(0, os.path.abspath(".."))

import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline

from src import price_option, bs_price, bs_greeks, plots

# ── Shared market parameters ──────────────────────────────────────────────
S0    = 100.0   # initial stock price
K     = 100.0   # strike price (ATM)
r     = 0.05    # risk-free rate
sigma = 0.20    # volatility
expiry_days = 60          # ~2 months
T = expiry_days / 252

N = 50_000      # number of MC paths
SEED = 42

print(f"T = {T:.4f} yrs ({expiry_days} trading days)")
print(f"Step size: {'0.5-day' if expiry_days < 30 else '1-day'}")"""))

# ── 1. European ────────────────────────────────────────────────────────────
cells.append(md("## 1. European Options"))
cells.append(code("""\
call = price_option(S0, K, r, sigma, option_type="call",
                   option_style="european", expiry_days=expiry_days,
                   n_simulations=N, seed=SEED)
put  = price_option(S0, K, r, sigma, option_type="put",
                   option_style="european", expiry_days=expiry_days,
                   n_simulations=N, seed=SEED)

print("── European Call ──────────────────────────")
print(f"  MC price   : {call.price:.4f}")
print(f"  BS price   : {call.bs_price:.4f}")
print(f"  Std error  : {call.std_error:.4f}")
print(f"  95% CI     : [{call.ci_lower:.4f}, {call.ci_upper:.4f}]")

print("\\n── European Put ───────────────────────────")
print(f"  MC price   : {put.price:.4f}")
print(f"  BS price   : {put.bs_price:.4f}")
print(f"  Std error  : {put.std_error:.4f}")
print(f"  95% CI     : [{put.ci_lower:.4f}, {put.ci_upper:.4f}]")"""))

cells.append(code("""\
fig = plots.plot_paths(call.paths, S0, K, T, title="European Call – Simulated GBM Paths")
plt.show()"""))

cells.append(code("""\
fig = plots.plot_payoff_dist(call.payoffs, call.price,
                             call.ci_lower, call.ci_upper,
                             title="European Call Payoff Distribution")
plt.show()"""))

cells.append(code("""\
# Convergence chart
fig = plots.plot_convergence(S0, K, r, sigma, T, expiry_days,
                              option_type="call", option_style="european",
                              bs_ref=call.bs_price, n_max=N)
plt.show()"""))

cells.append(code("""\
# MC vs BS across strikes
K_range = np.linspace(70, 130, 25)
fig = plots.plot_bs_comparison(S0, K_range, r, sigma, T, expiry_days,
                                option_type="call", n_simulations=30_000)
plt.show()"""))

# ── 2. Asian ───────────────────────────────────────────────────────────────
cells.append(md("## 2. Asian Options (arithmetic average)"))
cells.append(code("""\
asian_call = price_option(S0, K, r, sigma, option_type="call",
                          option_style="asian", expiry_days=expiry_days,
                          n_simulations=N, seed=SEED)

print("── Asian Call ─────────────────────────────")
print(f"  MC price   : {asian_call.price:.4f}")
print(f"  Std error  : {asian_call.std_error:.4f}")
print(f"  95% CI     : [{asian_call.ci_lower:.4f}, {asian_call.ci_upper:.4f}]")
print(f"  (European call BS for reference: {call.bs_price:.4f})")"""))

cells.append(code("""\
fig = plots.plot_payoff_dist(asian_call.payoffs, asian_call.price,
                             asian_call.ci_lower, asian_call.ci_upper,
                             title="Asian Call Payoff Distribution")
plt.show()"""))

# ── 3. Barrier ─────────────────────────────────────────────────────────────
cells.append(md("## 3. Barrier Options"))
cells.append(code("""\
barrier_level = 90.0

knock_out = price_option(S0, K, r, sigma, option_type="call",
                         option_style="barrier", expiry_days=expiry_days,
                         n_simulations=N, barrier=barrier_level,
                         barrier_type="down-and-out", seed=SEED)

knock_in  = price_option(S0, K, r, sigma, option_type="call",
                         option_style="barrier", expiry_days=expiry_days,
                         n_simulations=N, barrier=barrier_level,
                         barrier_type="down-and-in", seed=SEED)

print(f"Barrier level: {barrier_level}")
print("── Down-and-Out Call ──────────────────────")
print(f"  MC price   : {knock_out.price:.4f}")
print(f"  Std error  : {knock_out.std_error:.4f}")
print(f"  95% CI     : [{knock_out.ci_lower:.4f}, {knock_out.ci_upper:.4f}]")
print("\\n── Down-and-In Call ───────────────────────")
print(f"  MC price   : {knock_in.price:.4f}")
print(f"  Std error  : {knock_in.std_error:.4f}")
print(f"  95% CI     : [{knock_in.ci_lower:.4f}, {knock_in.ci_upper:.4f}]")
print(f"\\nIn + Out ≈ Vanilla call: {knock_in.price + knock_out.price:.4f}  (BS: {call.bs_price:.4f})")"""))

cells.append(code("""\
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, res, title in zip(axes,
                           [knock_out, knock_in],
                           ["Down-and-Out Call", "Down-and-In Call"]):
    non_zero = res.payoffs[res.payoffs > 0]
    ax.hist(non_zero, bins=50, color="#4C72B0", edgecolor="white",
            linewidth=0.4, density=True, alpha=0.85)
    ax.axvline(res.price, color="#e74c3c", lw=2, label=f"Price: {res.price:.4f}")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Discounted Payoff")
    ax.legend()
plt.tight_layout()
plt.show()"""))

# ── 4. American ────────────────────────────────────────────────────────────
cells.append(md("## 4. American Options (LSMC)"))
cells.append(code("""\
am_put = price_option(S0, K, r, sigma, option_type="put",
                      option_style="american", expiry_days=expiry_days,
                      n_simulations=N, seed=SEED)

eu_put_price = put.price

print("── American Put (LSMC) ────────────────────")
print(f"  MC price      : {am_put.price:.4f}")
print(f"  Std error     : {am_put.std_error:.4f}")
print(f"  95% CI        : [{am_put.ci_lower:.4f}, {am_put.ci_upper:.4f}]")
print(f"\\n  European put  : {eu_put_price:.4f}  (BS: {put.bs_price:.4f})")
print(f"  Early exercise premium: {am_put.price - eu_put_price:.4f}")"""))

cells.append(code("""\
fig = plots.plot_payoff_dist(am_put.payoffs, am_put.price,
                             am_put.ci_lower, am_put.ci_upper,
                             title="American Put Payoff Distribution (LSMC)")
plt.show()"""))

# ── 5. Short-dated ─────────────────────────────────────────────────────────
cells.append(md("## 5. Short-Dated Option (< 30 days → 0.5-day steps)"))
cells.append(code("""\
short_call = price_option(S0, K, r, sigma, option_type="call",
                          option_style="european", expiry_days=10,
                          n_simulations=N, seed=SEED)

print("── 10-day European Call ───────────────────")
print(f"  MC price   : {short_call.price:.4f}")
print(f"  BS price   : {short_call.bs_price:.4f}")
print(f"  Std error  : {short_call.std_error:.4f}")
print(f"  95% CI     : [{short_call.ci_lower:.4f}, {short_call.ci_upper:.4f}]")
print("  (Uses 0.5-day simulation steps)")"""))

# ── 6. Greeks ──────────────────────────────────────────────────────────────
cells.append(md("## 6. Greeks (Analytical BS for European, Numerical for others)"))
cells.append(code("""\
eu_call_greeks = price_option(S0, K, r, sigma, option_type="call",
                              option_style="european", expiry_days=expiry_days,
                              n_simulations=N, seed=SEED, compute_greeks=True)

print("── European Call Greeks (Analytical BS) ───")
for name, val in eu_call_greeks.greeks.items():
    print(f"  {name:6s}: {val:.6f}")"""))

cells.append(code("""\
# Numerical Greeks for barrier option
barrier_greeks = price_option(S0, K, r, sigma, option_type="call",
                              option_style="barrier", expiry_days=expiry_days,
                              n_simulations=20_000, barrier=barrier_level,
                              barrier_type="down-and-out", seed=SEED,
                              compute_greeks=True)

print("── Down-and-Out Call Greeks (Numerical FD) ─")
for name, val in barrier_greeks.greeks.items():
    print(f"  {name:6s}: {val:.6f}")"""))

# ── 7. Summary ─────────────────────────────────────────────────────────────
cells.append(md("## 7. Summary Table"))
cells.append(code("""\
import pandas as pd

rows = [
    ("European Call", call.price, call.bs_price, call.std_error, call.ci_lower, call.ci_upper),
    ("European Put",  put.price,  put.bs_price,  put.std_error,  put.ci_lower,  put.ci_upper),
    ("Asian Call",    asian_call.price, None, asian_call.std_error, asian_call.ci_lower, asian_call.ci_upper),
    ("Down-and-Out Call", knock_out.price, None, knock_out.std_error, knock_out.ci_lower, knock_out.ci_upper),
    ("Down-and-In Call",  knock_in.price,  None, knock_in.std_error,  knock_in.ci_lower,  knock_in.ci_upper),
    ("American Put (LSMC)", am_put.price, None, am_put.std_error, am_put.ci_lower, am_put.ci_upper),
]

df = pd.DataFrame(rows, columns=["Option", "MC Price", "BS Price", "Std Error", "CI Low", "CI High"])
df = df.set_index("Option")
df.style.format({c: "{:.4f}" for c in df.columns}, na_rep="–").set_caption(
    f"S0={S0}, K={K}, r={r}, σ={sigma}, T={expiry_days}d, N={N:,}"
)"""))

nb.cells = cells
nb.metadata.kernelspec = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3"
}

path = "notebooks/mc_pricing_demo.ipynb"
os.makedirs("notebooks", exist_ok=True)
with open(path, "w") as f:
    nbf.write(nb, f)
print(f"Notebook written to {path}")

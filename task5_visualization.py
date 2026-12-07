import numpy as np
import pandas as pd
import cvxpy as cp
import matplotlib.pyplot as plt
from scipy.optimize import minimize


df = pd.read_csv("clean_24h_energy.csv")
hours = df["hour"].values
x_base = df["consumption"].values
x_min = df["essential_min"].values
p = df["price"].values
n = len(df)
x_max = np.full(n, 3.5)
total = x_base.sum()


x1 = cp.Variable(n)
prob1 = cp.Problem(cp.Minimize(p @ x1),
                   [x1 >= x_min, x1 <= x_max, cp.sum(x1) == total])
prob1.solve()
x_convex = x1.value

def f_nc(x):
    return np.sum(p * np.sqrt(np.maximum(x, 1e-9)))

rng = np.random.default_rng(0)
best = None
for _ in range(300):
    x0 = rng.uniform(x_min, x_max)
    x0 = x0 * total / x0.sum()
    x0 = np.clip(x0, x_min, x_max)
    res = minimize(
        f_nc, x0, method="SLSQP",
        bounds=list(zip(x_min, x_max)),
        constraints=[{"type": "eq", "fun": lambda x: x.sum() - total}],
    )
    if res.success and (best is None or res.fun < best.fun):
        best = res
x_nonconvex = best.x

x3 = cp.Variable(n, nonneg=True)
prob3 = cp.Problem(cp.Minimize(p @ x3),
                   [x3 >= x_min, x3 <= x_max, cp.sum(x3) == total])
prob3.solve()
x_restored = x3.value

# Figure A: Cost vs consumption (single hour, one price per tariff)
# ------------------------------------------------------------------
grid = np.linspace(0, 3.5, 300)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)

for ax, price, tag in zip(axes, [0.12, 0.18, 0.32], ["Off-peak", "Mid", "Peak"]):
    ax.plot(grid, price * grid, color="tab:blue", label="Original (convex)")
    ax.plot(grid, price * np.sqrt(grid), color="tab:red", label="Non-convex (sqrt)")
    ax.plot(grid, price * grid, color="tab:green", ls="--", label="Restored (convex)")
    ax.set_title(f"{tag} price = {price} $/kWh")
    ax.set_xlabel("Hourly consumption (kWh)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Hourly cost ($)")
axes[0].legend()
fig.suptitle("Cost vs Consumption - three cases", fontsize=14)
plt.tight_layout()
plt.savefig("task5_A_cost_vs_consumption.png", dpi=150)

# Figure B: Convexity check (chord test) for the three cases
# ------------------------------------------------------------------
a, b = 0.5, 3.5
mid = (a + b) / 2
price = p.max()
cases = {
    "Original (convex)": lambda v: price * v,
    "Non-convex (sqrt)": lambda v: price * np.sqrt(v),
    "Restored (convex)": lambda v: price * v,
}
colors = ["tab:blue", "tab:red", "tab:green"]
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
for ax, (name, f), c in zip(axes, cases.items(), colors):
    ax.plot(grid, f(grid), color=c, label="f(x)")
    ax.plot([a, b], [f(a), f(b)], "k--", label="Chord")
    ax.scatter(mid, f(mid), color=c, zorder=5, label="f(midpoint)")
    ax.scatter(mid, (f(a) + f(b)) / 2, color="k", zorder=5, label="Chord midpoint")
    ok = f(mid) <= (f(a) + f(b)) / 2 + 1e-12
    ax.set_title(f"{name}\nConvex condition: {'satisfied' if ok else 'VIOLATED'}")
    ax.set_xlabel("Hourly consumption (kWh)")
    ax.grid(alpha=0.3)
    ax.legend()
axes[0].set_ylabel("Cost ($)")
plt.tight_layout()
plt.savefig("task5_B_convexity_chord_test.png", dpi=150)

# Figure C: Hourly load profiles (+ price)
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 6))
ax.plot(hours, x_base, "o-", color="gray", label="Original data")
ax.plot(hours, x_convex, "s-", color="tab:blue", label="Convex optimum (linear)")
ax.plot(hours, x_nonconvex, "^-", color="tab:red", label="Non-convex solution (sqrt)")
ax.plot(hours, x_restored, "d--", color="tab:green", label="Restored convex optimum")
ax.set_xlabel("Hour")
ax.set_ylabel("Consumption (kWh)")
ax.set_title("Hourly Load Profiles - three cases")
ax.grid(alpha=0.3)
ax2 = ax.twinx()
ax2.step(hours, p, where="mid", color="black", alpha=0.35, label="Price")
ax2.set_ylabel("Price ($/kWh)")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=3, fontsize=8)
plt.tight_layout()
plt.savefig("task5_C_load_profiles.png", dpi=150)

# Figure D: Total cost comparison
# ------------------------------------------------------------------
lin_cost = lambda x: float(np.sum(p * x))
sqrt_cost = lambda x: float(np.sum(p * np.sqrt(x)))

print("LINEAR cost  (p^T x)")
print("  Original data      :", round(lin_cost(x_base), 3))
print("  Convex optimum     :", round(lin_cost(x_convex), 3))
print("  Non-convex solution:", round(lin_cost(x_nonconvex), 3))
print("  Restored optimum   :", round(lin_cost(x_restored), 3))
print("SQRT cost (sum p*sqrt(x))")
print("  Original data      :", round(sqrt_cost(x_base), 3))
print("  Non-convex solution:", round(sqrt_cost(x_nonconvex), 3))

labels = ["Original data", "Convex\noptimum", "Non-convex\nsolution", "Restored\noptimum"]
vals = [lin_cost(x_base), lin_cost(x_convex), lin_cost(x_nonconvex), lin_cost(x_restored)]
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(labels, vals, color=["gray", "tab:blue", "tab:red", "tab:green"])
ax.bar_label(bars, fmt="%.2f")
ax.set_ylabel("Daily cost p^T x ($)")
ax.set_title("Total daily cost (linear tariff) per case")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("task5_D_total_cost.png", dpi=150)

plt.show()

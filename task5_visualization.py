import numpy as np
import pandas as pd
import cvxpy as cp
import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# 0. Data
# ------------------------------------------------------------------
df = pd.read_csv("clean_24h_energy.csv")
hours = df["hour"].values
x_base = df["consumption"].values
x_min = df["essential_min"].values
p = df["price"].values
n = len(df)
x_max = np.full(n, 3.5)
total = x_base.sum()


T, SLOPE = 1.0, 0.5

# ------------------------------------------------------------------
# 1. The three cost functions
# ------------------------------------------------------------------
f_lin = lambda x: float(np.sum(p * x))                                    # Original   (convex)
f_sqrt = lambda x: float(np.sum(p * np.sqrt(np.maximum(x, 0))))           # Non-convex (evaluated only, NOT solved)
f_tier = lambda x: float(np.sum(p * (x + SLOPE * np.maximum(x - T, 0))))  # Restored   (convex)

# ------------------------------------------------------------------
# 2. Solve the convex models with CVXPY
# ------------------------------------------------------------------
x1 = cp.Variable(n)
prob1 = cp.Problem(cp.Minimize(p @ x1),
                   [x1 >= x_min, x1 <= x_max, cp.sum(x1) == total])
prob1.solve()
x_convex = x1.value

x3 = cp.Variable(n)
prob3 = cp.Problem(cp.Minimize(cp.sum(cp.multiply(p, x3 + SLOPE * cp.pos(x3 - T)))),
                   [x3 >= x_min, x3 <= x_max, cp.sum(x3) == total])
print("Restored problem is DCP:", prob3.is_dcp())
prob3.solve()
x_restored = x3.value

# ------------------------------------------------------------------
# Figure A: Cost vs consumption (single hour, one price per tariff)
# ------------------------------------------------------------------
grid = np.linspace(0, 3.5, 300)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)

for ax, price, tag in zip(axes, [0.12, 0.18, 0.32], ["Off-peak", "Mid", "Peak"]):
    ax.plot(grid, price * grid, color="tab:blue", label="Original (convex)")
    ax.plot(grid, price * np.sqrt(grid), color="tab:red", label="Non-convex (sqrt)")
    ax.plot(grid, price * (grid + SLOPE * np.maximum(grid - T, 0)),
            color="tab:green", ls="--", label="Restored (tiered, convex)")
    ax.set_title(f"{tag} price = {price} $/kWh")
    ax.set_xlabel("Hourly consumption (kWh)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Hourly cost ($)")
axes[0].legend()
fig.suptitle("Cost vs Consumption - three cases", fontsize=14)
plt.tight_layout()
plt.savefig("task5_A_cost_vs_consumption.png", dpi=150)

# ------------------------------------------------------------------
# Figure B: Chord test on the real data
# ------------------------------------------------------------------
cases = [
    ("Original (convex)",       f_lin,  x_convex,   "tab:blue"),
    ("Non-convex (sqrt)",       f_sqrt, x_convex,   "tab:red"),
    ("Restored (tiered, convex)", f_tier, x_restored, "tab:green"),
]
lam = np.linspace(0, 1, 101)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
print("\nCHORD TEST (real data: x_base -> x_opt)")
for ax, (name, f, x_opt, c) in zip(axes, cases):
    g = np.array([f(l * x_base + (1 - l) * x_opt) for l in lam])
    chord = lam * f(x_base) + (1 - lam) * f(x_opt)
    gap = (g - chord).max()
    ok = gap <= 1e-9
    ax.plot(lam, g, color=c, lw=2, label="f(λ·x_base + (1−λ)·x_opt)")
    ax.plot(lam, chord, "k--", label="Chord")
    ax.set_title(f"{name}\nConvex condition: {'satisfied' if ok else 'VIOLATED'}")
    ax.set_xlabel("λ")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    print(f"  {name:26s} max(curve - chord) = {gap:+.4f} -> {'convex' if ok else 'NOT convex'}")
axes[0].set_ylabel("Daily cost ($)")
plt.tight_layout()
plt.savefig("task5_B_convexity_chord_test.png", dpi=150)

# ------------------------------------------------------------------
# Figure C: Hourly load profiles (+ price)
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 6))
ax.plot(hours, x_base, "o-", color="black", label="Original data")
ax.plot(hours, x_convex, "s-", color="tab:blue", label="Original model optimum")
ax.plot(hours, x_restored, "d--", color="tab:green", label="Restored model optimum")
ax.set_xlabel("Hour")
ax.set_ylabel("Consumption (kWh)")
ax.set_title("Hourly Load Profiles and Price")
ax.grid(alpha=0.3)
ax2 = ax.twinx()
ax2.step(hours, p, where="mid", color="tab:orange", lw=2, alpha=0.7, label="Price")
ax2.set_ylabel("Price ($/kWh)")
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=9)
plt.tight_layout()
plt.savefig("task5_C_load_profiles.png", dpi=150)

# ------------------------------------------------------------------
# Figure D: Daily cost, each model with its own cost function
# ------------------------------------------------------------------
print("\nDAILY COST (own cost function)")
print(f"  Original (linear): data = {f_lin(x_base):.3f}   optimum = {f_lin(x_convex):.3f}")
print(f"  Restored (tiered): data = {f_tier(x_base):.3f}   optimum = {f_tier(x_restored):.3f}")

fig, ax = plt.subplots(figsize=(8, 5))
xs = np.arange(2)
w = 0.35
b1 = ax.bar(xs - w / 2, [f_lin(x_base), f_tier(x_base)], w, color="lightgray",
            edgecolor="k", label="Original data")
b2 = ax.bar(xs + w / 2, [f_lin(x_convex), f_tier(x_restored)], w,
            color=["tab:blue", "tab:green"], label="Optimized")
ax.bar_label(b1, fmt="%.2f")
ax.bar_label(b2, fmt="%.2f")
ax.set_xticks(xs)
ax.set_xticklabels(["Original\n(linear)", "Restored\n(tiered)"])
ax.set_ylabel("Daily cost ($)")
ax.set_title("Daily cost before / after optimization")
ax.grid(axis="y", alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig("task5_D_total_cost.png", dpi=150)

plt.show()

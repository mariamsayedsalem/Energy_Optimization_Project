import pandas as pd
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

df = pd.read_csv("HomeC.csv", low_memory=False)
df["time"] = pd.to_numeric(df["time"], errors="coerce")
df = df.dropna(subset=["time", "use [kW]"])

df["time"] = pd.to_datetime(df["time"], unit="s")
hourly = df.set_index("time").resample("1h").mean(numeric_only=True)

start = hourly[hourly.index.hour == 0].index[0]
day_data = hourly.loc[start : start + pd.Timedelta(hours=23)].copy()

hours = day_data.index.hour.values
x_base = day_data["use [kW]"].values
x_min = (day_data["Fridge [kW]"] + day_data["Furnace 1 [kW]"]).values
x_max = np.full(24, 3.5)

prices = []
for h in hours:
    if h < 7 or h >= 22:
        prices.append(0.12)
    elif 16 <= h <= 20:
        prices.append(0.32)
    else:
        prices.append(0.18)
p = np.array(prices)

clean_df = pd.DataFrame({
    "hour": hours,
    "consumption": np.round(x_base, 4),
    "essential_min": np.round(x_min, 4),
    "price": p
})
clean_df.to_csv("clean_24h_energy.csv", index=False)

x = cp.Variable(24)
objective = cp.Minimize(p @ x)
constraints = [
    x >= x_min,
    x <= x_max,
    cp.sum(x) == np.sum(x_base)
]

prob = cp.Problem(objective, constraints)
prob.solve()

print("Original Cost:", round(np.sum(p * x_base), 2))
print("Optimized Cost:", round(prob.value, 2))
print("Is Convex (DCP):", prob.is_dcp())
print("Status:", prob.status)

x_vals = np.linspace(0, 3.5, 300)
sample_price = np.max(p)
f_vals = sample_price * x_vals

a, b = 0.5, 3.5
mid = (a + b) / 2
f_a, f_b = sample_price * a, sample_price * b
f_mid = sample_price * mid
chord_mid = (f_a + f_b) / 2

plt.figure(figsize=(9, 5))
plt.plot(x_vals, f_vals, color="tab:blue", linewidth=2, label="Original Objective f(x) = p * x")
plt.plot([a, b], [f_a, f_b], "k--", linewidth=1.5, label="Chord between (a, b)")
plt.scatter([mid], [f_mid], color="tab:blue", s=80, zorder=5, label=f"f(midpoint) = {f_mid:.3f}")
plt.scatter([mid], [chord_mid], color="black", marker="x", s=80, zorder=6, label=f"Chord midpoint = {chord_mid:.3f}")

plt.xlabel("Hourly Consumption x (kWh)")
plt.ylabel("Cost ($)")
plt.title("Original Objective Convexity Check (f(mid) <= Chord Midpoint)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("task1_original_objective_convexity.png", dpi=150)
plt.show()

points = np.column_stack((hours, x_base))
unique_points = np.unique(points, axis=0)

hull = ConvexHull(unique_points)
vertices = unique_points[hull.vertices]
hull_loop = np.vstack((vertices, vertices[0]))

A, B = vertices[0], vertices[1]
theta = 0.5
C = theta * A + (1 - theta) * B
exists_in_data = np.any(np.all(np.isclose(unique_points, C, atol=1e-7), axis=1))

print("\nDATASET CONVEX HULL INSIGHTS")
print("-" * 40)
print(f"Total Dataset Points: {len(unique_points)}")
print(f"Convex Hull Vertices: {len(vertices)}")
print(f"Convex Hull Area: {round(hull.volume, 4)}")
print(f"Test Convex Combination C = 0.5*A + 0.5*B: {np.round(C, 4)}")
print(f"Does C exist in dataset?: {exists_in_data}")
print("Conclusion: Dataset is NON-CONVEX (discrete points do not contain interior hull points).")

plt.figure(figsize=(10, 5.5))
plt.scatter(points[:, 0], points[:, 1], color="tab:blue", s=55, zorder=4, label="Dataset Points (Hour, Consumption)")
plt.plot(hull_loop[:, 0], hull_loop[:, 1], "r--", linewidth=1.8, label="Convex Hull Boundary")
plt.fill(hull_loop[:, 0], hull_loop[:, 1], color="red", alpha=0.1, label="Convex Hull Interior")

plt.plot([A[0], B[0]], [A[1], B[1]], "k:", linewidth=1.5, label="Segment AB (Hull Vertices)")
plt.scatter([A[0], B[0]], [A[1], B[1]], color="green", s=90, zorder=5, label="Selected Hull Vertices")
plt.scatter(C[0], C[1], color="orange", marker="X", s=140, zorder=6, label="Missing Convex Combination C")

plt.xlabel("Hour of Day")
plt.ylabel("Energy Consumption (kWh)")
plt.title("Original Dataset Convexity Analysis via Convex Hull")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("task1_dataset_convex_hull.png", dpi=150)
plt.show()

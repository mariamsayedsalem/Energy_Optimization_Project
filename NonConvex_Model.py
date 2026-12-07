import pandas as pd
import numpy as np
import cvxpy as cp
import sympy as sp
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

# 1. Load the dataset

df = pd.read_csv("clean_24h_energy.csv")
hours = df["hour"].values
x_base = df["consumption"].values
x_min = df["essential_min"].values
p = df["price"].values
n = len(df)
x_max = np.full(n, 3.5)
total = x_base.sum()

# 2. Dataset visualization and convex hull

plt.figure()
plt.plot(hours, x_base, "o-")
plt.xlabel("Hour")
plt.ylabel("Consumption (kWh)")
plt.title("Original Hourly Consumption")
plt.grid()

points = np.column_stack((hours, x_base))
hull = ConvexHull(points)
vertices = points[hull.vertices]
print("\nDATASET CONVEXITY")
print("Convex Hull vertices:\n", vertices)

# The first and last hours are hull vertices in this 24-hour dataset.
A = vertices[np.argmin(vertices[:, 0])]
B = vertices[np.argmax(vertices[:, 0])]
C = (A + B) / 2
point_exists = np.any(np.all(np.isclose(points, C), axis=1))
print("Midpoint:", C)
print("Midpoint exists in dataset:", point_exists)
if not point_exists:
    print("The discrete dataset is not convex.")

plt.figure()
plt.scatter(hours, x_base, label="Dataset")
plt.fill(vertices[:, 0], vertices[:, 1], alpha=0.15, label="Convex Hull")
plt.plot([A[0], B[0]], [A[1], B[1]], "k--", label="Segment AB")
plt.scatter(*C, marker="x", color="red", s=100, label="Missing midpoint")
plt.xlabel("Hour")
plt.ylabel("Consumption (kWh)")
plt.title("Dataset Convex Hull")
plt.legend()
plt.grid()

# 3. Formulate the original and modified models

x = cp.Variable(n, nonneg=True)
original_cost = cp.sum(cp.multiply(p, x))
modified_cost = cp.sum(cp.multiply(p, cp.sqrt(x)))

constraints = [
    x >= x_min,
    x <= x_max,
    cp.sum(x) == total
]
original_problem = cp.Problem(cp.Minimize(original_cost), constraints)
modified_problem = cp.Problem(cp.Minimize(modified_cost), constraints)

# 4. Second derivatives using SymPy
z, price = sp.symbols("z price", positive=True)
f = price * z
g = price * sp.sqrt(z)
f_second = sp.diff(f, z, 2)
g_second = sp.diff(g, z, 2)

print("\nSECOND DERIVATIVE ANALYSIS")
print("Original second derivative:", f_second)
print("Modified second derivative:", g_second)
print("Original is convex:", f_second.is_nonnegative)
print("Modified is convex:", g_second.is_nonnegative)
print("Modified is strictly concave:", g_second.is_negative)

# 5. DCP verification 

print("\nCVXPY DCP ANALYSIS")
print("Original objective is convex:", original_cost.is_convex())
print("Modified objective is convex:", modified_cost.is_convex())
print("Modified objective is concave:", modified_cost.is_concave())
print("All constraints are DCP:", all(c.is_dcp() for c in constraints))
print("Original problem is DCP:", original_problem.is_dcp())
print("Modified problem is DCP:", modified_problem.is_dcp())

# 6. Visualize the change from convex to non-convex

values = np.linspace(0, x_max.max(), 300)
peak_price = p.max()

original_values = peak_price * values
modified_values = peak_price * np.sqrt(values)

plt.figure(figsize=(9, 5))
plt.plot(values, original_values, label="Original: p*x (Affine)")
plt.plot(values, modified_values, label="Modified: p*sqrt(x) (Concave)")

# Chord test on the modified function
# A convex function must lie on or below its chord.
a, b = 0.5, 3.5
mid = (a + b) / 2
f_a, f_b = peak_price * np.sqrt([a, b])
f_mid = peak_price * np.sqrt(mid)
chord_mid = (f_a + f_b) / 2

plt.plot([a, b], [f_a, f_b], "k--", label="Chord of modified function")
plt.scatter(mid, f_mid, color="tab:orange", zorder=5)
plt.scatter(mid, chord_mid, color="black", zorder=5)
plt.vlines(mid, chord_mid, f_mid, color="black", linestyle=":")

print("\nCHORD TEST (Modified Function)")
print("Function midpoint:", round(f_mid, 4))
print("Chord midpoint:", round(chord_mid, 4))
print("Convexity condition satisfied:", f_mid <= chord_mid)
plt.xlabel("Hourly Consumption (kWh)")
plt.ylabel("Hourly Cost")
plt.title(f"Original vs Modified Cost Function (p = {peak_price:g})")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

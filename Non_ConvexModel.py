import pandas as pd
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt

# 1. Load Dataset
df = pd.read_csv("clean_24h_energy.csv")

hours = df["hour"].values
x_base = df["consumption"].values
x_min = df["essential_min"].values
p = df["price"].values

n = len(df)
x_max = np.full(n, 3.5)

#---------------------------------------------------------------

# 2. Decision Variables
x = cp.Variable(n, nonneg=True)

#---------------------------------------------------------------
 

# 3. Non-Convex Objective Function
non_convex_cost = cp.sum(cp.multiply(p, cp.sqrt(x)))

objective = cp.Minimize(non_convex_cost)

#---------------------------------------------------------------


# 4. Original Constraints
constraints = [
    x >= x_min,
    x <= x_max,
    cp.sum(x) == np.sum(x_base)
]

#---------------------------------------------------------------

# 5. Formulate Non-Convex Problem
problem = cp.Problem(objective, constraints)

#---------------------------------------------------------------


# 6. Convexity Analysis
print("NON-CONVEX MODEL ANALYSIS")
print("-" * 40)

print("Objective Function: sum(p_t * sqrt(x_t))")

print("Is Objective Convex:", non_convex_cost.is_convex())
print("Is Objective Concave:", non_convex_cost.is_concave())
print("Is Problem DCP:", problem.is_dcp())

#---------------------------------------------------------------


# 7. Attempt to Solve Using CVXPY
try:
    problem.solve()
    print("Optimal Cost:", problem.value)

except cp.error.DCPError:
    print("\nDCP Error:")
    print("CVXPY cannot solve this problem using DCP rules.")
    print("Reason: Minimizing a concave objective function.")

 #---------------------------------------------------------------

# 8. Mathematical Justification
print("\nMATHEMATICAL JUSTIFICATION")
print("-" * 40)

print("""
Original objective:
    f(x) = sum(p_t * x_t)

Modified objective:
    f(x) = sum(p_t * sqrt(x_t))

First derivative:
    f'(x_t) = p_t / (2 * sqrt(x_t))

Second derivative:
    f''(x_t) = -p_t / (4 * x_t^(3/2))

Since p_t > 0 and x_t > 0:
    f''(x_t) < 0

Therefore, the objective is strictly concave.

Minimizing a strictly concave function over the
original feasible set makes this problem non-convex.
""")

#---------------------------------------------------------------


# 9. Visualization
x_values = np.linspace(0, 3.5, 300)

# Use the peak-hour price
price = np.max(p)

linear_cost = price * x_values
sqrt_cost = price * np.sqrt(x_values)

plt.figure(figsize=(10, 6))

plt.plot(
    x_values,
    linear_cost,
    label="Original Convex Model",
    color="blue"
)

plt.plot(
    x_values,
    sqrt_cost,
    label="Modified Non-Convex Model",
    color="red"
)

plt.xlabel("Hourly Energy Consumption (kWh)")
plt.ylabel("Electricity Cost")
plt.title("Convex vs Non-Convex Energy Pricing")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.show()


#---------------------------------------------------------------


# 10. Visual Proof of Non-Convexity
a = 0.5
b = 3.5

midpoint = (a + b) / 2

f_a = price * np.sqrt(a)
f_b = price * np.sqrt(b)

f_midpoint = price * np.sqrt(midpoint)
chord_midpoint = (f_a + f_b) / 2

plt.figure(figsize=(10, 6))

plt.plot(
    x_values,
    sqrt_cost,
    color="red",
    label="Concave Cost Function"
)

plt.plot(
    [a, b],
    [f_a, f_b],
    linestyle="--",
    color="black",
    label="Chord"
)

plt.scatter(
    midpoint,
    f_midpoint,
    color="red",
    label="Function Midpoint",
    zorder=5
)

plt.scatter(
    midpoint,
    chord_midpoint,
    color="black",
    label="Chord Midpoint",
    zorder=5
)

plt.xlabel("Hourly Energy Consumption (kWh)")
plt.ylabel("Electricity Cost")
plt.title("Violation of the Convexity Condition")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.show()

print("\nNUMERICAL PROOF OF NON-CONVEXITY")
print("-" * 40)

print("Function Midpoint:", round(f_midpoint, 4))
print("Chord Midpoint:", round(chord_midpoint, 4))

print(
    "Convexity Condition Satisfied:",
    f_midpoint <= chord_midpoint
)
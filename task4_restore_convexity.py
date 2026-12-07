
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

# 2. Decision Variables
x = cp.Variable(n, nonneg=True)

# 3. Restore Convex Objective Function
restored_cost = cp.sum(cp.multiply(p, x))

objective = cp.Minimize(restored_cost)

# 4. Original Constraints
constraints = [
    x >= x_min,
    x <= x_max,
    cp.sum(x) == np.sum(x_base)
]

# 5. Formulate Convex Problem
problem = cp.Problem(objective, constraints)

# 6. Convexity Analysis
print("\nRESTORED CONVEX MODEL ANALYSIS")
print("-" * 45)

print("Objective: sum(p_t * x_t)")
print("Is Objective Convex:", restored_cost.is_convex())
print("Is Objective Concave:", restored_cost.is_concave())
print("Is Problem DCP:", problem.is_dcp())

# 7. Check Feasibility
target_energy = np.sum(x_base)

if np.any(x_min > x_max):
    raise ValueError("Some minimum consumption values exceed maximum limits.")

if target_energy < np.sum(x_min) or target_energy > np.sum(x_max):
    raise ValueError("The original constraints are infeasible.")

# 8. Solve the Restored Convex Problem
if problem.is_dcp():
    problem.solve()

    print("\nOPTIMIZATION RESULTS")
    print("-" * 45)
    print("Status:", problem.status)

    if problem.status in ["optimal", "optimal_inaccurate"]:
        print("Optimal Cost:", problem.value)
        print("Optimized Consumption:")
        print(np.round(x.value, 4))
    else:
        print("The solver could not find an optimal solution.")

# 9. Mathematical Justification
print("\nMATHEMATICAL JUSTIFICATION")
print("-" * 45)

print("""
Restored objective:
    f(x) = sum(p_t * x_t)

First derivative:
    f'(x_t) = p_t

Second derivative:
    f''(x_t) = 0

Therefore:
    The objective function is linear.
    Every linear function is convex.

The constraints are affine:
    x >= x_min
    x <= x_max
    sum(x) = sum(x_base)

Therefore, the feasible region is convex.

Conclusion:
    The restored optimization problem is convex.
    The problem satisfies CVXPY DCP rules.
""")

# 10. Visualization
if problem.status in ["optimal", "optimal_inaccurate"]:
    plt.figure(figsize=(10, 6))

    plt.plot(
        hours,
        x_base,
        marker="o",
        label="Original Consumption"
    )

    plt.plot(
        hours,
        x.value,
        marker="s",
        label="Optimized Consumption"
    )

    plt.xlabel("Hour")
    plt.ylabel("Energy Consumption (kWh)")
    plt.title("Original vs Optimized Energy Consumption")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig("task4_restored_convexity.png")
    plt.show()




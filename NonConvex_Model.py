import pandas as pd
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull


# ===============================================================
# 1. Load Dataset
# ===============================================================

df = pd.read_csv("clean_24h_energy.csv")

hours = df["hour"].values
x_base = df["consumption"].values
x_min = df["essential_min"].values
p = df["price"].values

n = len(df)
x_max = np.full(n, 3.5)

# Validate electricity prices

if n == 0:
    raise ValueError("Dataset is empty.")

if not np.all(np.isfinite(p)) or np.any(p <= 0):
    raise ValueError("Electricity prices must be finite and positive.")

if not np.all(np.isfinite(hours)):
    raise ValueError("Hours must be finite.")

if not np.all(np.isfinite(x_base)) or np.any(x_base < 0):
    raise ValueError("Consumption must be finite and non-negative.")

if not np.all(np.isfinite(x_min)):
    raise ValueError("Minimum consumption must be finite.")

if np.any(x_min < 0) or np.any(x_min > x_max):
    raise ValueError("Invalid consumption bounds.")


# ===============================================================
# 2. Decision Variables
# ===============================================================

x = cp.Variable(n, nonneg=True)


# ===============================================================
# 3. Original and Modified Objective Functions
# ===============================================================

# Original affine cost function
original_cost = cp.sum(cp.multiply(p, x))

# Modified concave cost function
non_convex_cost = cp.sum(cp.multiply(p, cp.sqrt(x)))

original_objective = cp.Minimize(original_cost)

modified_objective = cp.Minimize(non_convex_cost)


# ===============================================================
# 4. Original Constraints
# ===============================================================

constraints = [
    x >= x_min,
    x <= x_max,
    cp.sum(x) == np.sum(x_base)
]

total = np.sum(x_base)

if total < np.sum(x_min) - 1e-8 or total > np.sum(x_max) + 1e-8:
    raise ValueError("Total consumption is infeasible under the bounds.")


# ===============================================================
# 5. Formulate Optimization Problems
# ===============================================================

original_problem = cp.Problem(
    original_objective,
    constraints
)

modified_problem = cp.Problem(
    modified_objective,
    constraints
)


# ===============================================================
# 6. Convexity Analysis Using CVXPY
# ===============================================================

print("ORIGINAL MODEL ANALYSIS")
print("-" * 40)

print("Objective Function: sum(p_t * x_t)")

print("Is Objective Convex:", original_cost.is_convex())

print("Is Objective Concave:", original_cost.is_concave())

print("Is Problem DCP:", original_problem.is_dcp())


print("\nMODIFIED MODEL ANALYSIS")
print("-" * 40)

print("Objective Function: sum(p_t * sqrt(x_t))")

print("Is Objective Convex:", non_convex_cost.is_convex())

print("Is Objective Concave:", non_convex_cost.is_concave())

print("Is Problem DCP:", modified_problem.is_dcp())


print("\nCONSTRAINTS ANALYSIS")
print("-" * 40)

print(
    "All Constraints Satisfy DCP:",
    all(c.is_dcp() for c in constraints)
)


# ===============================================================
# 7. Attempt to Solve the Modified Problem
# ===============================================================

try:

    modified_problem.solve()

    print("Optimal Cost:", modified_problem.value)

except cp.error.DCPError:

    print("\nDCP Error:")

    print("CVXPY cannot solve this problem using DCP rules.")

    print("Reason: Minimizing a concave objective function.")


# ===============================================================
# 8. Mathematical Justification
# ===============================================================

print("\nMATHEMATICAL JUSTIFICATION")
print("-" * 40)

print("""
Original objective:

    f(x) = sum(p_t * x_t)

First partial derivative:

    df/dx_t = p_t

Second partial derivative:

    d2f/dx_t2 = 0

Therefore, the original objective is affine,
which means it is both convex and concave.

--------------------------------------------------

Modified objective:

    g(x) = sum(p_t * sqrt(x_t))

First partial derivative:

    dg/dx_t = p_t / (2 * sqrt(x_t))

Second partial derivative:

    d2g/dx_t2 = -p_t / (4 * x_t^(3/2))

Since p_t > 0 and x_t > 0:

    d2g/dx_t2 < 0

Therefore, the modified objective is strictly concave.

Minimizing a strictly concave objective function
violates the standard convex optimization requirements.
""")


# ===============================================================
# 9. Numerical Second Derivative Analysis
# ===============================================================

price = np.max(p)

x_test = np.linspace(0.01, 3.5, 300)

original_second_derivative = np.zeros_like(x_test)

modified_second_derivative = (
    -price / (4 * x_test ** 1.5)
)

print("\nSECOND DERIVATIVE ANALYSIS")
print("-" * 40)

print(
    "Original Second Derivative >= 0:",
    np.all(original_second_derivative >= 0)
)

print(
    "Modified Second Derivative < 0:",
    np.all(modified_second_derivative < 0)
)


# ===============================================================
# 10. Dataset Visualization
# ===============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    hours,
    x_base,
    marker="o",
    color="blue",
    label="Actual Consumption"
)

plt.xlabel("Hour")
plt.ylabel("Energy Consumption (kWh)")
plt.title("Original Hourly Energy Consumption")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.show()


# ===============================================================
# 11. Dataset Convex Hull and Convexity Analysis
# ===============================================================

points = np.column_stack((hours, x_base))

# Remove duplicate points
unique_points = np.unique(points, axis=0)

print("\nDATASET CONVEX HULL ANALYSIS")
print("-" * 40)

print("Total Dataset Points:", len(points))

print("Unique Dataset Points:", len(unique_points))

rank = np.linalg.matrix_rank(
    unique_points - unique_points[0]
)

# Initialize hull information
hull_points = None
witness = None


# Case 1: Two-dimensional Convex Hull

if rank == 2:

    hull = ConvexHull(unique_points)

    vertices = unique_points[hull.vertices]

    hull_points = np.vstack(
        (vertices, vertices[0])
    )

    print("Convex Hull Vertices:", len(vertices))

    print("Convex Hull Area:", round(hull.volume, 4))


# Case 2: One-dimensional Convex Hull

elif rank == 1:

    # The convex hull is a line segment
    distances = np.linalg.norm(
        unique_points - unique_points[0],
        axis=1
    )

    A = unique_points[np.argmax(distances)]

    distances = np.linalg.norm(
        unique_points - A,
        axis=1
    )

    B = unique_points[np.argmax(distances)]

    vertices = np.array([A, B])

    hull_points = vertices

    print("The convex hull is a line segment.")


# Case 3: Single unique point

else:

    vertices = unique_points

    print("The convex hull is a single point.")


# ---------------------------------------------------------------
# Check Dataset Convexity Using Convex Hull
# ---------------------------------------------------------------

if len(unique_points) == 1:

    dataset_is_convex = True

else:

    # A finite set containing multiple distinct points
    # cannot be convex in continuous Euclidean space.

    dataset_is_convex = False

    # Select two distinct hull vertices

    A = vertices[0]
    B = vertices[1]

    # Generate more interior points than the number
    # of unique dataset points.

    weights = np.linspace(
        0,
        1,
        len(unique_points) + 3
    )[1:-1]

    for theta in weights:

        # Convex combination of two hull vertices

        C = theta * A + (1 - theta) * B

        # Check if C exists in the original dataset

        point_exists = np.any(
            np.all(
                np.isclose(
                    unique_points,
                    C,
                    atol=1e-9,
                    rtol=0
                ),
                axis=1
            )
        )

        if not point_exists:

            witness = C

            print("\nCONVEXITY VIOLATION")
            print("-" * 40)

            print("Point A:", A)
            print("Point B:", B)
            print("Theta:", round(theta, 4))
            print("Convex Combination C:", C)

            print("C Exists in Dataset:", point_exists)

            print("C Belongs to Convex Hull: True")

            break


print("\nFINAL DATASET CONVEXITY RESULT")
print("-" * 40)

print("Is Original Dataset Convex:", dataset_is_convex)

if dataset_is_convex:

    print("Dataset equals its Convex Hull.")

else:

    print("Dataset is Non-Convex.")

    print("Dataset is a finite set with multiple distinct points.")

    print("Dataset does not equal its Convex Hull.")


# ---------------------------------------------------------------
# Visualize Dataset, Convex Hull and Convexity Violation
# ---------------------------------------------------------------

plt.figure(figsize=(10, 6))

# Plot original dataset

plt.scatter(
    points[:, 0],
    points[:, 1],
    color="blue",
    label="Original Dataset",
    zorder=3
)

# Plot convex hull

if hull_points is not None:

    plt.plot(
        hull_points[:, 0],
        hull_points[:, 1],
        color="red",
        linestyle="--",
        label="Convex Hull"
    )

    if rank == 2:

        plt.fill(
            hull_points[:, 0],
            hull_points[:, 1],
            color="red",
            alpha=0.1
        )


# Plot the convexity counterexample

if witness is not None:

    plt.plot(
        [A[0], B[0]],
        [A[1], B[1]],
        color="black",
        linestyle=":",
        label="Line Segment AB"
    )

    plt.scatter(
        [A[0], B[0]],
        [A[1], B[1]],
        color="green",
        s=90,
        label="Selected Hull Vertices",
        zorder=5
    )

    plt.scatter(
        witness[0],
        witness[1],
        color="orange",
        marker="X",
        s=150,
        label="Missing Convex Combination",
        zorder=6
    )

plt.xlabel("Hour")
plt.ylabel("Energy Consumption (kWh)")
plt.title("Dataset Convexity Analysis Using Convex Hull")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.show()


# ===============================================================
# 12. Original vs Modified Objective Visualization
# ===============================================================

x_values = np.linspace(0, 3.5, 300)

linear_cost = price * x_values

sqrt_cost = price * np.sqrt(x_values)

plt.figure(figsize=(10, 6))

plt.plot(
    x_values,
    linear_cost,
    label="Original Convex Cost Function",
    color="blue"
)

plt.plot(
    x_values,
    sqrt_cost,
    label="Modified Concave Cost Function",
    color="red"
)

plt.xlabel("Hourly Energy Consumption (kWh)")
plt.ylabel("Electricity Cost")
plt.title("Original vs Modified Hourly Energy Pricing")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.show()


# ===============================================================
# 13. Visual Proof of Non-Convexity
# ===============================================================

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

plt.vlines(
    midpoint,
    chord_midpoint,
    f_midpoint,
    color="black",
    linestyle=":",
    label="Convexity Violation Gap"
)

plt.xlabel("Hourly Energy Consumption (kWh)")
plt.ylabel("Electricity Cost")
plt.title("Violation of the Convexity Condition")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.show()


# ===============================================================
# 14. Numerical Proof of Non-Convexity
# ===============================================================

print("\nNUMERICAL PROOF OF NON-CONVEXITY")
print("-" * 40)

print("Function Midpoint:", round(f_midpoint, 4))

print("Chord Midpoint:", round(chord_midpoint, 4))

print(
    "Convexity Violation Gap:",
    round(f_midpoint - chord_midpoint, 4)
)

print(
    "Convexity Condition Satisfied:",
    f_midpoint <= chord_midpoint
)

print(
    "Concavity Condition Satisfied at Midpoint:",
    f_midpoint >= chord_midpoint
)
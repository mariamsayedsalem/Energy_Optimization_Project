import pandas as pd
import numpy as np
import cvxpy as cp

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

#  Determine Convexity


print("\nCONVEXITY ANALYSIS ")


print("\n1. Objective Function:")
print("f(x) = p^T x")

print("Type: Linear Function")
print("Convexity: Convex")


print("\n2. Inequality Constraints:")

print("Constraint 1: x >= x_min")
print("Type: Linear Inequality")
print("Convexity: Convex")

print("\nConstraint 2: x <= x_max")
print("Type: Linear Inequality")
print("Convexity: Convex")

print("\n3. Equality Constraint:")

print("sum(x) = sum(x_base)")
print("Type: Linear Equality")
print("Convexity: Convex Feasible Set")


print("\n4. Overall Problem:")

print("Is DCP:", prob.is_dcp())

if prob.is_dcp():
    print("Conclusion: The optimization problem is CONVEX.")
else:
    print("Conclusion: The problem is not DCP compliant.")
    
# Mathematical Justification

print("\nMATHEMATICAL JUSTIFICATION")

print("""
1. Objective Function:

f(x) = p^T x

Since the objective function is linear,
it satisfies the convexity condition:

f(lambda*x + (1-lambda)*y)
= lambda*f(x) + (1-lambda)*f(y)

Therefore, the objective function is convex.


2. Inequality Constraints:

x >= x_min
x <= x_max

Both constraints are linear inequalities.
Their feasible regions are convex sets.


3. Equality Constraint:

sum(x) = sum(x_base)

This is an affine equality constraint.
Therefore, its feasible region is convex.


4. Overall Conclusion:

The objective function is convex.
All constraints define convex feasible sets.

The intersection of convex sets is convex.

Therefore, the overall optimization problem
is a Convex Optimization Problem.
""")

import numpy as np
import pandas as pd

members = pd.DataFrame({
    "age": [25, 32, 28, 45, 32, 38, 29, 25],
    "plan": ["Basic", "Premium", "Basic", "Premium", "Premium", "Basic", "Premium", "Basic"],
    "visits_per_week": [3, 5, np.nan, 4, 5, np.nan, 6, 3],
    "renewed": [0, 1, 0, 1, 1, 0, 1, 0],
})

# 1. Number of missing values per column
print(members.isnull().sum())

# 2. Fill missing visits_per_week with column median
members["visits_per_week"] = members["visits_per_week"].fillna(members["visits_per_week"].median())

# 3. Remove duplicate rows and print new shape
members = members.drop_duplicates()
print("\nShape after cleaning:", members.shape)

# 4. Encode plan column (Basic -> 0, Premium -> 1)
members["plan"] = members["plan"].map({"Basic": 0, "Premium": 1})

# 5. Separate features X and target y, convert to NumPy, print shapes & first two rows
X = members.drop("renewed", axis=1).to_numpy()
y = members["renewed"].to_numpy()

print("X:", X.shape, "y:", y.shape)
print(X[:2])

# Print how many members renewed and how many did not
print("\nRenewal counts:\n", members["renewed"].value_counts())

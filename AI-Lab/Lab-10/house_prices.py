import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

np.random.seed(3)
area = np.random.randint(800, 2501, size=30)
bedrooms = np.random.randint(1, 5, size=30)
noise = np.random.randint(-20, 21, size=30)
price = area // 20 + bedrooms * 8 + noise

houses = pd.DataFrame({
    "area": area,
    "bedrooms": bedrooms,
    "price": price
})


print(houses.head(3))


print("\n", houses.corr()["price"].round(2))


print("\nAverage price by bedrooms:\n", houses.groupby("bedrooms")["price"].mean().round(1))


large_count = houses[(houses["area"] > 2000) & (houses["bedrooms"] >= 3)].shape[0]
print("\nLarge houses (area > 2000, 3+ bedrooms):", large_count)


print("\n", houses.sort_values("price", ascending=False).head(3))


X = houses[["area", "bedrooms"]]
y = houses["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
print("\ntrain:", X_train.shape, "test:", X_test.shape)

# Print the cheapest house
print("\nCheapest house:\n", houses.sort_values("price").head(1))

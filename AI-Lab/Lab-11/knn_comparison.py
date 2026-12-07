import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

# Dataset
df = pd.DataFrame({
    "speed": [2, 3, 4, 5, 6, 7, 8],
    "strength": [3, 4, 5, 6, 5, 5, 5],
    "level": [
        "Beginner",
        "Beginner",
        "Beginner",
        "Beginner",
        "Advanced",
        "Advanced",
        "Beginner",
    ],
})

new_player = pd.DataFrame({"speed": [9], "strength": [5]})

# (a) Select features and target
X = df[["speed", "strength"]]
y = df["level"]

# (b) Train KNN with K=1
knn_1 = KNeighborsClassifier(n_neighbors=1)
knn_1.fit(X, y)
pred_1 = knn_1.predict(new_player)

# (c) Train KNN with K=3
knn_3 = KNeighborsClassifier(n_neighbors=3)
knn_3.fit(X, y)
pred_3 = knn_3.predict(new_player)

# Train KNN with K=5
knn_5 = KNeighborsClassifier(n_neighbors=5)
knn_5.fit(X, y)
pred_5 = knn_5.predict(new_player)

# (d) Print predictions and explanation
print(f"K=1: {pred_1[0]}")
print(f"K=3: {pred_3[0]}")
print(f"K=5: {pred_5[0]}")


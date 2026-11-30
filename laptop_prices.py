import pandas as pd

laptops = pd.DataFrame({
    "brand": ["Dell", "HP", "Lenovo", "Dell", "HP", "Lenovo", "Asus", "Asus"],
    "ram_gb": [8, 16, 8, 16, 8, 16, 16, 8],
    "price": [95, 140, 85, 150, 90, 135, 120, 80],
})

# 1. Print shape
print("Shape:", laptops.shape)

# 2. Laptops with at least 16 GB RAM and price below 140
print("\n", laptops[(laptops["ram_gb"] >= 16) & (laptops["price"] < 140)])

# 3. Average price of each brand, highest first
print("\n", laptops.groupby("brand")["price"].mean().sort_values(ascending=False))

# 4. Two laptops with lowest price per GB of RAM
laptops["price_per_gb"] = (laptops["price"] / laptops["ram_gb"]).round(1)
print("\n", laptops.sort_values("price_per_gb").head(2))

# Print only Dell laptops
print("\nDell laptops:\n", laptops[laptops["brand"] == "Dell"])

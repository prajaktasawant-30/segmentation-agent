"""
Sample Data Generator
=====================
Generates realistic demo CSV files to showcase the Segmentation Agent:
  - customers.csv  — 5,000 customers with demographics
  - transactions.csv — 50,000 orders with dates, amounts, products
  - products.csv   — 200 products with categories and prices
"""

import numpy as np
import pandas as pd
from pathlib import Path

SEED = 42
OUTPUT_DIR = Path(__file__).parent / "sample_data"


def generate(output_dir: str | Path | None = None):
    rng = np.random.default_rng(SEED)
    out = Path(output_dir) if output_dir else OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)

    # ----- Products -----
    n_products = 200
    categories = ["Electronics", "Clothing", "Home & Kitchen", "Books", "Sports",
                   "Beauty", "Toys", "Grocery", "Office", "Automotive"]
    products = pd.DataFrame({
        "product_id": [f"P{i:04d}" for i in range(1, n_products + 1)],
        "category": rng.choice(categories, n_products),
        "base_price": rng.uniform(5, 500, n_products).round(2),
    })
    products.to_csv(out / "products.csv", index=False)
    print(f"products.csv  -> {n_products} products")

    # ----- Customers -----
    n_customers = 5_000
    regions = ["Northeast", "Southeast", "Midwest", "Southwest", "West"]
    channels = ["Web", "Mobile", "In-Store", "Marketplace"]
    signup_dates = pd.date_range("2022-01-01", "2025-06-30", periods=n_customers)

    customers = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(1, n_customers + 1)],
        "region": rng.choice(regions, n_customers),
        "channel": rng.choice(channels, n_customers),
        "signup_date": rng.choice(signup_dates, n_customers, replace=True),
        "age": rng.integers(18, 72, n_customers),
    })
    customers.to_csv(out / "customers.csv", index=False)
    print(f"customers.csv -> {n_customers} customers")

    # ----- Transactions -----
    n_transactions = 50_000
    # Pareto: 20% of customers generate ~80% of transactions
    cust_ids = customers["customer_id"].values
    weights = rng.pareto(1.5, n_customers)
    weights /= weights.sum()

    chosen_customers = rng.choice(cust_ids, n_transactions, p=weights)
    chosen_products = rng.choice(products["product_id"].values, n_transactions)

    # Build product price lookup
    price_map = dict(zip(products["product_id"], products["base_price"]))

    # Dates spread across 2022-2025 with seasonal bumps
    dates = pd.date_range("2022-01-01", "2025-12-31")
    # Weight towards Q4 (holiday season)
    day_weights = np.ones(len(dates))
    for i, d in enumerate(dates):
        if d.month in (11, 12):
            day_weights[i] = 2.5
        elif d.month in (6, 7):
            day_weights[i] = 1.3
    day_weights /= day_weights.sum()

    order_dates = rng.choice(dates, n_transactions, p=day_weights)

    quantities = rng.integers(1, 5, n_transactions)
    base_prices = np.array([price_map[p] for p in chosen_products])
    noise = rng.normal(1.0, 0.05, n_transactions).clip(0.8, 1.2)
    amounts = (base_prices * quantities * noise).round(2)

    transactions = pd.DataFrame({
        "order_id": [f"O{i:06d}" for i in range(1, n_transactions + 1)],
        "customer_id": chosen_customers,
        "product_id": chosen_products,
        "order_date": order_dates,
        "quantity": quantities,
        "amount": amounts,
    })
    transactions.sort_values("order_date", inplace=True)
    transactions.reset_index(drop=True, inplace=True)
    transactions.to_csv(out / "transactions.csv", index=False)
    print(f"transactions.csv -> {n_transactions} transactions")

    print(f"\nAll files saved to: {out.resolve()}")
    return out


if __name__ == "__main__":
    generate()

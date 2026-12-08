"""Generate the sample retail dataset in data/samples/ (deterministic: fixed seed).

Three related tables:
  sales.csv      ~6k order lines, 2024-01-01 .. 2025-12-31
  customers.csv  300 customers (segment, city, signup date)
  products.csv   12 products in 4 categories (with unit cost)

Planted on purpose, so every feature of the app has something real to find:
  * growth (~18% YoY) and seasonality (November/December peak)
  * an underperforming product (Nimbus Smart Speaker) whose sales decline through 2025
  * a time-series anomaly: a bulk-order spike on 2025-07-14 from one enterprise customer
  * a time-series anomaly: an outage week 2024-09-09..15 with almost no orders
  * point anomalies: 3 order lines with absurd quantities, 2 with negative prices
  * data quality issues: missing discounts, mis-cased region labels, duplicated rows

Run:  python scripts/generate_sample_data.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
OUT = Path(__file__).resolve().parents[1] / "data" / "samples"

PRODUCTS = [
    # id, name, category, price, unit_cost, popularity
    ("P001", "Aero Wireless Earbuds", "Audio", 79.0, 38.0, 1.6),
    ("P002", "Nimbus Smart Speaker", "Audio", 129.0, 70.0, 1.0),
    ("P003", "Pulse Over-Ear Headphones", "Audio", 199.0, 96.0, 0.8),
    ("P004", "Vector 14 Laptop", "Computers", 1149.0, 860.0, 0.35),
    ("P005", "Vector 16 Pro Laptop", "Computers", 1899.0, 1390.0, 0.2),
    ("P006", "Orbit 27 Monitor", "Computers", 329.0, 205.0, 0.6),
    ("P007", "Glide Mechanical Keyboard", "Accessories", 109.0, 48.0, 1.1),
    ("P008", "Glide Wireless Mouse", "Accessories", 49.0, 19.0, 1.5),
    ("P009", "Volt 65W Charger", "Accessories", 39.0, 14.0, 1.4),
    ("P010", "Lumen Smart Bulb 4-pack", "Smart Home", 59.0, 27.0, 1.0),
    ("P011", "Sentry Video Doorbell", "Smart Home", 179.0, 101.0, 0.55),
    ("P012", "Therma Smart Thermostat", "Smart Home", 229.0, 128.0, 0.45),
]
REGIONS = {"North": 0.22, "South": 0.18, "East": 0.2, "West": 0.28, "Central": 0.12}
CITIES = {
    "North": ["Chicago", "Minneapolis", "Detroit"],
    "South": ["Atlanta", "Dallas", "Miami"],
    "East": ["New York", "Boston", "Philadelphia"],
    "West": ["San Francisco", "Seattle", "Los Angeles"],
    "Central": ["Denver", "Kansas City", "St. Louis"],
}
SEGMENTS = {"Consumer": 0.62, "Small Business": 0.28, "Enterprise": 0.10}
FIRST = ["Alex", "Priya", "Jordan", "Mei", "Carlos", "Fatima", "Liam", "Aisha", "Noah", "Sofia", "Ravi", "Emma",
         "Kenji", "Olivia", "Mateo", "Zara", "Ethan", "Nina", "Omar", "Grace"]
LAST = ["Patel", "Kim", "Garcia", "Nguyen", "Smith", "Khan", "Rossi", "Chen", "Silva", "Brown", "Singh", "Lopez",
        "Novak", "Ali", "Johnson", "Tanaka", "Okafor", "Müller", "Haddad", "Clark"]
COMPANY = ["Northwind", "Bluepeak", "Ironclad", "Summit", "Brightline", "Copperleaf", "Meridian", "Atlas",
           "Harborview", "Keystone"]


def make_customers(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for i in range(1, 301):
        segment = rng.choice(list(SEGMENTS), p=list(SEGMENTS.values()))
        region = rng.choice(list(REGIONS), p=list(REGIONS.values()))
        if segment == "Consumer":
            name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        else:
            suffix = "Corp" if segment == "Enterprise" else "Studio"
            name = f"{rng.choice(COMPANY)} {rng.choice(LAST)} {suffix}"
        signup = pd.Timestamp("2022-01-01") + pd.Timedelta(days=int(rng.integers(0, 900)))
        rows.append({"customer_id": f"C{i:04d}", "customer_name": name, "segment": segment, "region": region,
                     "city": rng.choice(CITIES[region]), "signup_date": signup.date().isoformat()})
    return pd.DataFrame(rows)


def make_sales(rng: np.random.Generator, customers: pd.DataFrame) -> pd.DataFrame:
    days = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    seasonal = {1: 0.85, 2: 0.82, 3: 0.92, 4: 0.95, 5: 1.0, 6: 0.98, 7: 1.0, 8: 1.02, 9: 1.0, 10: 1.08, 11: 1.45, 12: 1.6}
    weights = customers["segment"].map({"Consumer": 1.0, "Small Business": 2.2, "Enterprise": 4.0}).to_numpy()
    weights = weights / weights.sum()
    pop = np.array([p[5] for p in PRODUCTS])
    rows = []
    order_no = 100000
    for day in days:
        t = (day - days[0]).days / 365.0
        lam = 7.5 * seasonal[day.month] * (1.18 ** t) * (1.1 if day.dayofweek >= 5 else 1.0)
        if pd.Timestamp("2024-09-09") <= day <= pd.Timestamp("2024-09-15"):
            lam *= 0.06  # outage week
        for _ in range(rng.poisson(lam)):
            order_no += 1
            cust = customers.iloc[rng.choice(len(customers), p=weights)]
            # Product mix: earbuds trend up; the Nimbus speaker fades through 2025.
            p = pop.copy()
            p[0] *= 1 + 0.6 * t
            p[1] *= max(0.08, 1.0 - 0.9 * max(0.0, t - 0.8))
            p = p / p.sum()
            prod = PRODUCTS[rng.choice(len(PRODUCTS), p=p)]
            qty_scale = {"Consumer": 1, "Small Business": 3, "Enterprise": 8}[cust["segment"]]
            qty = int(max(1, rng.poisson(qty_scale * 0.8) + 1))
            discount = float(rng.choice([0, 0, 0, 0.05, 0.1, 0.15, 0.2])) if cust["segment"] != "Consumer" \
                else float(rng.choice([0, 0, 0, 0, 0.05, 0.1]))
            if day.month in (11, 12):
                discount = min(0.3, discount + 0.05)
            rows.append({
                "order_id": f"SO-{order_no}", "order_date": day.date().isoformat(),
                "customer_id": cust["customer_id"], "product_id": prod[0], "region": cust["region"],
                "channel": rng.choice(["Online", "Retail", "Partner"], p=[0.55, 0.3, 0.15]),
                "quantity": qty, "unit_price": prod[3], "discount": discount,
            })
    sales = pd.DataFrame(rows)

    # Bulk-order spike from one enterprise customer on 2025-07-14.
    big = customers[customers["segment"] == "Enterprise"].iloc[0]
    for k in range(22):
        order_no += 1
        sales.loc[len(sales)] = {"order_id": f"SO-{order_no}", "order_date": "2025-07-14",
                                 "customer_id": big["customer_id"], "product_id": "P004", "region": big["region"],
                                 "channel": "Partner", "quantity": 12 + k % 5, "unit_price": 1149.0, "discount": 0.1}

    # Point anomalies: keying errors in quantity, refunds mis-coded as negative prices.
    idx = rng.choice(sales.index, size=5, replace=False)
    sales.loc[idx[0], "quantity"] = 480
    sales.loc[idx[1], "quantity"] = 350
    sales.loc[idx[2], "quantity"] = 615
    sales.loc[idx[3], "unit_price"] = -sales.loc[idx[3], "unit_price"]
    sales.loc[idx[4], "unit_price"] = -sales.loc[idx[4], "unit_price"]

    sales["revenue"] = (sales["quantity"] * sales["unit_price"] * (1 - sales["discount"])).round(2)

    # Data quality issues.
    miss = rng.choice(sales.index, size=int(len(sales) * 0.012), replace=False)
    sales.loc[miss, "discount"] = np.nan
    lower = rng.choice(sales.index, size=9, replace=False)
    sales.loc[lower, "region"] = sales.loc[lower, "region"].str.lower()
    dupes = sales.sample(4, random_state=SEED)
    sales = pd.concat([sales, dupes]).sort_values(["order_date", "order_id"]).reset_index(drop=True)
    return sales


def main() -> None:
    rng = np.random.default_rng(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    customers = make_customers(rng)
    products = pd.DataFrame(
        [{"product_id": p[0], "product_name": p[1], "category": p[2], "list_price": p[3], "unit_cost": p[4]}
         for p in PRODUCTS]
    )
    sales = make_sales(rng, customers)
    customers.drop(columns=["region"]).to_csv(OUT / "customers.csv", index=False)
    products.to_csv(OUT / "products.csv", index=False)
    sales.to_csv(OUT / "sales.csv", index=False)
    print(f"sales: {len(sales):,} rows, revenue {sales['revenue'].sum():,.0f}")
    print(f"customers: {len(customers)}, products: {len(products)} -> {OUT}")


if __name__ == "__main__":
    main()

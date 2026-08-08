import numpy as np
import pandas as pd


# Make the results reproducible
np.random.seed(42)

# Number of simulated days
NUM_DAYS = 1000

# Product information
PRODUCT_ID = "P001"
COST_PRICE = 1500
STARTING_PRICE = 2000


def generate_data():
    dates = pd.date_range(
        start="2025-01-01",
        periods=NUM_DAYS,
        freq="D"
    )

    # Random competitor prices around our starting price
    competitor_price = np.random.normal(
        loc=1900,
        scale=150,
        size=NUM_DAYS
    )

    # Keep competitor prices within a realistic range
    competitor_price = np.clip(
        competitor_price,
        1500,
        2500
    )

    # Create season information
    seasons = np.random.choice(
        ["Normal", "Festival"],
        size=NUM_DAYS,
        p=[0.75, 0.25]
    )

    # Generate our historical prices
    price = np.random.normal(
        loc=STARTING_PRICE,
        scale=100,
        size=NUM_DAYS
    )

    price = np.clip(
        price,
        1700,
        2300
    )

    # Generate inventory
    inventory = np.random.randint(
        100,
        1000,
        size=NUM_DAYS
    )

    # Base demand
    base_demand = 100

    # Price effect:
    # Higher price generally reduces demand
    price_effect = (
        1 - 0.0005 * (price - STARTING_PRICE)
    )

    # Competitor effect:
    # If our price is lower than competitor price,
    # demand tends to increase
    competitor_effect = (
        1 + 0.0004 * (competitor_price - price)
    )

    # Festival effect
    season_effect = np.where(
        seasons == "Festival",
        1.30,
        1.00
    )

    # Calculate expected demand
    demand = (
        base_demand
        * price_effect
        * competitor_effect
        * season_effect
    )

    # Add some randomness to simulate real-world behavior
    demand = demand + np.random.normal(
        loc=0,
        scale=8,
        size=NUM_DAYS
    )

    # Demand cannot be negative
    demand = np.maximum(demand, 0)

    # Actual sales cannot exceed inventory
    sales = np.minimum(
        demand.astype(int),
        inventory
    )

    # Create the final dataset
    data = pd.DataFrame({
        "date": dates,
        "product_id": PRODUCT_ID,
        "price": price.round(2),
        "competitor_price": competitor_price.round(2),
        "inventory": inventory,
        "demand": demand.round(2),
        "sales": sales,
        "season": seasons
    })

    return data


if __name__ == "__main__":
    data = generate_data()

    # Save dataset
    output_path = "data/ecommerce_data.csv"

    data.to_csv(
        output_path,
        index=False
    )

    print("Dataset created successfully!")
    print(f"Rows: {len(data)}")
    print(f"Saved to: {output_path}")
    print("\nFirst 5 rows:")
    print(data.head())
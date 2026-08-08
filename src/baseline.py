import pandas as pd


def calculate_fixed_price_revenue(
    data_path="data/pricing_data.csv",
    fixed_price=100
):
    data = pd.read_csv(data_path)

    total_revenue = 0

    for _, row in data.iterrows():

        historical_price = row["price"]
        historical_demand = row["demand"]

        # Estimate demand at the fixed price
        estimated_demand = (
            historical_demand
            * historical_price
            / fixed_price
        )

        revenue = fixed_price * estimated_demand

        total_revenue += revenue

    return total_revenue


if __name__ == "__main__":

    revenue = calculate_fixed_price_revenue()

    print("\nBaseline Pricing Strategy")
    print("-------------------------")
    print("Fixed Price: ₹100")
    print(f"Total Revenue: ₹{revenue:.2f}")
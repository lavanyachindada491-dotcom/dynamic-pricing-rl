import pandas as pd


def load_pricing_data():
    """
    Load historical pricing and sales data.
    """

    file_path = "data/pricing_data.csv"

    df = pd.read_csv(file_path)

    # Convert date column to datetime
    df["date"] = pd.to_datetime(df["date"])

    # Sort data by date
    df = df.sort_values("date").reset_index(drop=True)

    return df


if __name__ == "__main__":
    data = load_pricing_data()

    print("\nPricing Data")
    print("------------")
    print(data)

    print("\nDataset Shape:")
    print(data.shape)

    print("\nAverage Price:")
    print(data["price"].mean())

    print("\nTotal Revenue:")
    print(data["revenue"].sum())
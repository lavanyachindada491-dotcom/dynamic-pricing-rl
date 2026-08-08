import numpy as np
import pandas as pd

class PricingEnvironment:

    def __init__(self, demand_model):
        self.demand_model = demand_model

        self.cost_price = 1500
        self.price = 2000
        self.competitor_price = 1900
        self.inventory = 500
        self.season_encoded = 0

        self.min_price = 1600
        self.max_price = 2400
        self.price_change = 50

    def reset(self):
        self.price = 2000
        self.competitor_price = np.random.uniform(1800, 2100)
        self.inventory = np.random.randint(300, 700)
        self.season_encoded = np.random.choice([0, 1])

        return self._get_state()

    def _get_state(self):
        return (
            self.price,
            round(self.competitor_price, 2),
            self.inventory,
            self.season_encoded
        )

    def step(self, action):

        # Action 0: decrease price
        if action == 0:
            self.price -= self.price_change

        # Action 1: keep price
        elif action == 1:
            self.price = self.price

        # Action 2: increase price
        elif action == 2:
            self.price += self.price_change

        # Keep price within allowed range
        self.price = np.clip(
            self.price,
            self.min_price,
            self.max_price
        )

        # Prepare data for demand prediction
        input_data = pd.DataFrame({
    "price": [self.price],
    "competitor_price": [self.competitor_price],
    "inventory": [self.inventory],
    "season_encoded": [self.season_encoded]
})
        predicted_demand = self.demand_model.predict(
            input_data
        )[0]

        predicted_demand = max(
            0,
            predicted_demand
        )

        # Sales cannot exceed available inventory
        sales = min(
            int(predicted_demand),
            self.inventory
        )

        # Calculate profit
        profit = (
            self.price - self.cost_price
        ) * sales

        # Update inventory
        self.inventory -= sales

        # Episode ends when inventory is very low
        done = self.inventory <= 10

        reward = profit

        next_state = self._get_state()

        return next_state, reward, done
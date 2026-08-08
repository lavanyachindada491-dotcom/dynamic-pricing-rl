import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd


class DynamicPricingEnv(gym.Env):
    """
    Dynamic pricing environment using historical pricing data.
    """

    def __init__(self, data_path="data/pricing_data.csv"):
        super().__init__()

        # Load historical data
        self.data = pd.read_csv(data_path)

        # Available prices
        self.prices = np.array(
            [80, 100, 120, 140, 160],
            dtype=np.float32
        )

        # Agent chooses one of the available prices
        self.action_space = spaces.Discrete(len(self.prices))

        # Observation:
        # [current demand, current inventory]
        self.observation_space = spaces.Box(
            low=np.array([0, 0], dtype=np.float32),
            high=np.array([1000, 2000], dtype=np.float32),
            dtype=np.float32
        )

        self.current_step = 0
        self.inventory = 1000.0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.current_step = 0
        self.inventory = 1000.0

        demand = float(self.data.iloc[self.current_step]["demand"])

        observation = np.array(
            [demand, self.inventory],
            dtype=np.float32
        )

        return observation, {}

    def step(self, action):

        # Select price
        price = self.prices[action]

        # Historical demand
        historical_demand = float(
            self.data.iloc[self.current_step]["demand"]
        )

        historical_price = float(
            self.data.iloc[self.current_step]["price"]
        )

        # Estimate demand based on price change
        price_ratio = historical_price / price

        estimated_demand = historical_demand * price_ratio

        # Don't sell more than available inventory
        sales = min(estimated_demand, self.inventory)

        # Revenue
        revenue = price * sales

        # Reward
        reward = revenue

        # Update inventory
        self.inventory -= sales

        # Move to next day
        self.current_step += 1

        # Episode ends when data is finished
        terminated = (
            self.current_step >= len(self.data)
            or self.inventory <= 0
        )

        truncated = False

        if not terminated:
            next_demand = float(
                self.data.iloc[self.current_step]["demand"]
            )
        else:
            next_demand = 0

        observation = np.array(
            [next_demand, self.inventory],
            dtype=np.float32
        )

        info = {
            "price": price,
            "sales": sales,
            "revenue": revenue
        }

        return (
            observation,
            reward,
            terminated,
            truncated,
            info
        )
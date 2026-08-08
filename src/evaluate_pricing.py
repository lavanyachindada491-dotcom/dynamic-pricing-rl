import joblib
import pandas as pd

from src.pricing_environment import PricingEnvironment
from src.train_agent import discretize_state


# Load trained models
demand_model = joblib.load("models/demand_model.pkl")
q_table = joblib.load("models/q_table.pkl")

# Create pricing environment
env = PricingEnvironment(demand_model)


def get_rl_action(state):
    """Return the best action learned by the RL agent."""

    state = discretize_state(state)

    q_values = q_table.get(
        state,
        [0, 0, 0]
    )

    return max(
        range(3),
        key=lambda action: q_values[action]
    )


def run_strategy(strategy, episodes=100):
    """Evaluate one pricing strategy."""

    total_profit = 0
    total_sales = 0

    for _ in range(episodes):

        state = env.reset()

        for _ in range(100):

            # Fixed pricing
            if strategy == "fixed":
                action = 1

            # Simple rule-based pricing
            elif strategy == "rule_based":

                if env.inventory < 200:
                    action = 2

                elif env.competitor_price > env.price + 50:
                    action = 2

                elif env.competitor_price < env.price - 50:
                    action = 0

                else:
                    action = 1

            # Reinforcement Learning
            elif strategy == "rl":
                action = get_rl_action(state)

            else:
                raise ValueError("Unknown strategy")

            next_state, reward, done = env.step(action)

            total_profit += reward

            # Estimate sales from the inventory change
            sales = (
                state[2] - next_state[2]
            )

            total_sales += max(0, sales)

            state = next_state

            if done:
                break

    return total_profit, total_sales


# Run all strategies
results = []

for strategy in [
    "fixed",
    "rule_based",
    "rl"
]:

    profit, sales = run_strategy(strategy)

    results.append({
        "Strategy": strategy,
        "Total Profit": profit,
        "Total Sales": sales
    })


results_df = pd.DataFrame(results)

print("\nPricing Strategy Comparison")
print("===========================")

print(
    results_df.to_string(index=False)
)

# Find best strategy
best_strategy = results_df.loc[
    results_df["Total Profit"].idxmax(),
    "Strategy"
]

print(
    f"\nBest strategy based on profit: "
    f"{best_strategy}"
)
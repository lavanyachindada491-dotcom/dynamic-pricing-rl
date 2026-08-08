import joblib

from src.pricing_environment import PricingEnvironment
from src.train_agent import discretize_state


# Load trained models
demand_model = joblib.load(
    "models/demand_model.pkl"
)

q_table = joblib.load(
    "models/q_table.pkl"
)

# Create environment
env = PricingEnvironment(demand_model)


# Example current market situation
env.price = 2000
env.competitor_price = 1900
env.inventory = 500
env.season_encoded = 1


# Get current state
state = env._get_state()

# Convert state into Q-learning state
state = discretize_state(state)


# Get learned Q-values
q_values = q_table.get(
    state,
    [0, 0, 0]
)


# Select best action
best_action = max(
    range(3),
    key=lambda action: q_values[action]
)


# Convert action into price decision
action_names = {
    0: "Decrease price",
    1: "Keep price",
    2: "Increase price"
}

new_price = env.price

if best_action == 0:
    new_price -= 50
elif best_action == 2:
    new_price += 50


print("Current Market Situation")
print("------------------------")
print("Current Price: ₹", env.price)
print("Competitor Price: ₹", env.competitor_price)
print("Inventory:", env.inventory)
print("Season: Festival")

print("\nRL Decision")
print("-----------")
print("Action:", action_names[best_action])
print("Recommended Price: ₹", new_price)

print("\nQ-values:")
print("Decrease:", q_values[0])
print("Keep:", q_values[1])
print("Increase:", q_values[2])
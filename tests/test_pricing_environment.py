import joblib
from src.pricing_environment import PricingEnvironment


# Load the trained demand model
demand_model = joblib.load("models/demand_model.pkl")

# Create the pricing environment
env = PricingEnvironment(demand_model)

# Start a new simulation
state = env.reset()

print("Initial State:")
print(state)

# Test each possible pricing action
for action in [0, 1, 2]:

    next_state, reward, done = env.step(action)

    print("\nAction:", action)
    print("Next State:", next_state)
    print("Reward:", reward)
    print("Done:", done)

    # Reset before testing the next action
    env.reset()
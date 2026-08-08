from stable_baselines3 import PPO
from pricing_environment import DynamicPricingEnv


# Create environment
env = DynamicPricingEnv()

# Load trained PPO model
model = PPO.load("models/dynamic_pricing_ppo")

# Reset environment
observation, info = env.reset()

total_revenue = 0
total_sales = 0
prices = []
steps = 0

print("\nDynamic Pricing RL Evaluation")
print("=============================")

while True:

    # Agent selects price
    action, _ = model.predict(
        observation,
        deterministic=True
    )

    # Apply action
    observation, reward, terminated, truncated, info = env.step(action)

    total_revenue += reward
    total_sales += info["sales"]
    prices.append(info["price"])

    steps += 1

    print(
        f"Step {steps}: "
        f"Price = ₹{info['price']:.0f}, "
        f"Sales = {info['sales']:.2f}, "
        f"Revenue = ₹{info['revenue']:.2f}"
    )

    if terminated or truncated:
        break


average_price = sum(prices) / len(prices)


print("\n=============================")
print("Performance Summary")
print("=============================")
print(f"Total Revenue       : ₹{total_revenue:,.2f}")
print(f"Total Sales         : {total_sales:.2f}")
print(f"Average Price       : ₹{average_price:.2f}")
print(f"Pricing Decisions   : {steps}")
print("=============================")
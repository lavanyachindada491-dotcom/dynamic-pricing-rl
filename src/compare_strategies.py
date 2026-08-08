from stable_baselines3 import PPO
from pricing_environment import DynamicPricingEnv
from baseline import calculate_fixed_price_revenue


def evaluate_rl_agent():
    env = DynamicPricingEnv()

    model = PPO.load("models/dynamic_pricing_ppo")

    observation, info = env.reset()

    total_revenue = 0

    while True:

        action, _ = model.predict(
            observation,
            deterministic=True
        )

        observation, reward, terminated, truncated, info = env.step(action)

        total_revenue += reward

        if terminated or truncated:
            break

    return total_revenue


if __name__ == "__main__":

    baseline_revenue = calculate_fixed_price_revenue()

    rl_revenue = evaluate_rl_agent()

    improvement = rl_revenue - baseline_revenue

    improvement_percentage = (
        improvement / baseline_revenue
    ) * 100

    print("\n==============================")
    print(" Dynamic Pricing Comparison")
    print("==============================")

    print(f"Fixed Price Revenue : ₹{baseline_revenue:.2f}")
    print(f"RL Revenue          : ₹{rl_revenue:.2f}")
    print(f"Revenue Improvement : ₹{improvement:.2f}")
    print(f"Improvement %       : {improvement_percentage:.2f}%")

    print("==============================")
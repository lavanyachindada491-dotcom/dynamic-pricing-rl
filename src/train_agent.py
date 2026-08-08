from stable_baselines3 import PPO
from pricing_environment import DynamicPricingEnv


# Create the environment
env = DynamicPricingEnv()

# Create the PPO reinforcement learning agent
model = PPO(
    "MlpPolicy",
    env,
    verbose=1
)

# Train the agent
model.learn(total_timesteps=10000)

# Save the trained model
model.save("models/dynamic_pricing_ppo")

print("Training completed!")
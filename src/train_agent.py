import joblib

from src.pricing_environment import PricingEnvironment
from src.q_learning import QLearningAgent


def discretize_state(state):
    """
    Convert continuous environment values
    into simple categories for Q-learning.
    """

    price, competitor_price, inventory, season = state

    # Price category
    if price < 1900:
        price_category = "low"
    elif price <= 2100:
        price_category = "medium"
    else:
        price_category = "high"

    # Competitor price relationship
    if competitor_price < price - 50:
        competitor_category = "lower"
    elif competitor_price > price + 50:
        competitor_category = "higher"
    else:
        competitor_category = "similar"

    # Inventory category
    if inventory < 200:
        inventory_category = "low"
    elif inventory < 500:
        inventory_category = "medium"
    else:
        inventory_category = "high"

    # Season
    season_category = "festival" if season == 1 else "normal"

    return (
        price_category,
        competitor_category,
        inventory_category,
        season_category
    )


# Load the trained demand model
demand_model = joblib.load(
    "models/demand_model.pkl"
)

# Create pricing environment
env = PricingEnvironment(demand_model)

# Create Q-learning agent
agent = QLearningAgent(
    actions=[0, 1, 2]
)

# Number of training episodes
EPISODES = 1000

rewards = []


for episode in range(EPISODES):

    # Start a new simulation
    state = env.reset()

    # Convert numerical state into categories
    state = discretize_state(state)

    total_reward = 0

    for step in range(100):

        # Choose an action
        action = agent.choose_action(state)

        # Environment responds
        next_state, reward, done = env.step(action)

        # Convert next state
        next_state = discretize_state(next_state)

        # Update Q-table
        agent.update(
            state,
            action,
            reward,
            next_state,
            done
        )

        total_reward += reward

        state = next_state

        if done:
            break

    # Reduce exploration over time
    agent.decay_exploration()

    rewards.append(total_reward)

    if (episode + 1) % 100 == 0:
        print(
            f"Episode {episode + 1}/{EPISODES} "
            f"| Reward: {total_reward:.2f} "
            f"| Exploration: {agent.exploration_rate:.3f}"
        )


# Save the trained Q-table
joblib.dump(
    dict(agent.q_table),
    "models/q_table.pkl"
)

print("\nTraining completed!")
print("Q-table saved to models/q_table.pkl")
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from src.pricing_environment import DynamicPricingEnv


st.set_page_config(
    page_title="Dynamic Pricing RL",
    page_icon="💰",
    layout="wide"
)

st.title("💰 Dynamic Pricing using Reinforcement Learning")

st.write(
    "This dashboard shows how a PPO reinforcement learning "
    "agent makes dynamic pricing decisions."
)


# Load historical data
data = pd.read_csv("data/pricing_data.csv")


# Load trained model
model = PPO.load("models/dynamic_pricing_ppo")


# -----------------------------------
# Historical Data
# -----------------------------------

st.header("📊 Historical Pricing Data")

st.dataframe(data, use_container_width=True)


# -----------------------------------
# Price and Demand Chart
# -----------------------------------

st.header("📈 Price vs Demand")

fig, ax = plt.subplots()

ax.plot(
    data["price"],
    data["demand"],
    marker="o"
)

ax.set_xlabel("Price")
ax.set_ylabel("Demand")
ax.set_title("Price vs Demand")

st.pyplot(fig)


# -----------------------------------
# RL Agent Evaluation
# -----------------------------------

st.header("🤖 RL Agent Pricing Decisions")

env = DynamicPricingEnv()

observation, info = env.reset()

results = []

for step in range(len(data)):

    action, _ = model.predict(
        observation,
        deterministic=True
    )

    observation, reward, terminated, truncated, info = env.step(action)

    results.append({
        "Step": step + 1,
        "Price": info["price"],
        "Sales": info["sales"],
        "Revenue": info["revenue"]
    })

    if terminated or truncated:
        break


results_df = pd.DataFrame(results)


st.dataframe(
    results_df,
    use_container_width=True
)


# -----------------------------------
# Revenue
# -----------------------------------

total_revenue = results_df["Revenue"].sum()

st.metric(
    "RL Agent Total Revenue",
    f"₹{total_revenue:,.2f}"
)
# -----------------------------------
# Performance Metrics
# -----------------------------------

total_sales = results_df["Sales"].sum()
average_price = results_df["Price"].mean()
pricing_decisions = len(results_df)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Sales",
        f"{total_sales:.2f}"
    )

with col2:
    st.metric(
        "Average Price",
        f"₹{average_price:.2f}"
    )

with col3:
    st.metric(
        "Pricing Decisions",
        pricing_decisions
    )
    # -----------------------------------
# RL vs Fixed Price
# -----------------------------------

fixed_price = 100

baseline_revenue = 0

for _, row in data.iterrows():

    historical_price = row["price"]
    historical_demand = row["demand"]

    estimated_demand = (
        historical_demand
        * historical_price
        / fixed_price
    )

    baseline_revenue += fixed_price * estimated_demand


revenue_difference = total_revenue - baseline_revenue

if baseline_revenue != 0:
    improvement_percentage = (
        revenue_difference / baseline_revenue
    ) * 100
else:
    improvement_percentage = 0


st.header("📊 RL vs Fixed-Price Strategy")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Fixed Price Revenue",
        f"₹{baseline_revenue:,.2f}"
    )

with col2:
    st.metric(
        "RL Revenue",
        f"₹{total_revenue:,.2f}"
    )

with col3:
    st.metric(
        "Revenue Improvement",
        f"{improvement_percentage:.2f}%"
    )


# -----------------------------------
# Revenue Chart
# -----------------------------------

st.header("💵 Revenue by Step")

fig2, ax2 = plt.subplots()

ax2.plot(
    results_df["Step"],
    results_df["Revenue"],
    marker="o"
)

ax2.set_xlabel("Step")
ax2.set_ylabel("Revenue")
ax2.set_title("RL Agent Revenue")

st.pyplot(fig2)
# -----------------------------------
# Strategy Comparison
# -----------------------------------

st.header("⚖️ Strategy Comparison")

baseline_revenue = 0

for _, row in data.iterrows():

    historical_price = row["price"]
    historical_demand = row["demand"]

    fixed_price = 100

    estimated_demand = (
        historical_demand
        * historical_price
        / fixed_price
    )

    baseline_revenue += fixed_price * estimated_demand


comparison = pd.DataFrame({
    "Strategy": [
        "Fixed Price (₹100)",
        "RL / PPO"
    ],
    "Revenue": [
        baseline_revenue,
        total_revenue
    ]
})

st.dataframe(
    comparison,
    use_container_width=True
)


fig3, ax3 = plt.subplots()

ax3.bar(
    comparison["Strategy"],
    comparison["Revenue"]
)

ax3.set_ylabel("Revenue (₹)")
ax3.set_title("Fixed Price vs RL Pricing")

st.pyplot(fig3)
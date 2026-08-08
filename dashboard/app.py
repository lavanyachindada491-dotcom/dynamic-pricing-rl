import sys
import os

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)
import streamlit as st
import pandas as pd
import joblib

from src.pricing_environment import PricingEnvironment
from src.train_agent import discretize_state


# -----------------------------
# Load trained models
# -----------------------------

demand_model = joblib.load(
    "models/demand_model.pkl"
)

q_table = joblib.load(
    "models/q_table.pkl"
)


# -----------------------------
# Page configuration
# -----------------------------

st.set_page_config(
    page_title="Dynamic Pricing AI",
    page_icon="💰",
    layout="centered"
)


# -----------------------------
# Title
# -----------------------------

st.title("💰 Dynamic Pricing AI")

st.write(
    "AI-powered e-commerce pricing using "
    "demand prediction and reinforcement learning."
)


# -----------------------------
# User inputs
# -----------------------------

st.subheader("Product Information")

current_price = st.number_input(
    "Current Price (₹)",
    min_value=1600,
    max_value=2400,
    value=2000,
    step=50
)

competitor_price = st.number_input(
    "Competitor Price (₹)",
    min_value=1500,
    max_value=2500,
    value=1900,
    step=50
)

inventory = st.number_input(
    "Inventory",
    min_value=10,
    max_value=1000,
    value=500,
    step=10
)

season = st.selectbox(
    "Season",
    ["Normal", "Festival"]
)


# -----------------------------
# Recommendation button
# -----------------------------

if st.button("Recommend Price"):

    season_encoded = (
        1 if season == "Festival" else 0
    )

    # Create environment
    env = PricingEnvironment(
        demand_model
    )

    # Set current situation
    env.price = current_price
    env.competitor_price = competitor_price
    env.inventory = inventory
    env.season_encoded = season_encoded

    # Get current state
    state = env._get_state()

    # Convert state
    state = discretize_state(state)

    # Get Q-values
    q_values = q_table.get(
        state,
        [0, 0, 0]
    )

    # Select best action
    best_action = max(
        range(3),
        key=lambda action: q_values[action]
    )

    # Calculate recommended price
    if best_action == 0:
        recommended_price = current_price - 50
        action_name = "Decrease Price"

    elif best_action == 1:
        recommended_price = current_price
        action_name = "Keep Price"

    else:
        recommended_price = current_price + 50
        action_name = "Increase Price"

    # Keep price within allowed range
    recommended_price = max(
        1600,
        min(2400, recommended_price)
    )

    # Predict demand
    prediction_input = pd.DataFrame({
        "price": [recommended_price],
        "competitor_price": [competitor_price],
        "inventory": [inventory],
        "season_encoded": [season_encoded]
    })

    predicted_demand = demand_model.predict(
        prediction_input
    )[0]

    predicted_demand = max(
        0,
        predicted_demand
    )

    # Sales cannot exceed inventory
    expected_sales = min(
        int(predicted_demand),
        inventory
    )

    # Cost price
    cost_price = 1500

    # Financial calculations
    expected_revenue = (
        recommended_price
        * expected_sales
    )

    expected_profit = (
        recommended_price
        - cost_price
    ) * expected_sales


    # -----------------------------
    # Display results
    # -----------------------------

    st.success(
        f"Recommended Action: {action_name}"
    )

    st.subheader("AI Recommendation")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Recommended Price",
            f"₹{recommended_price:,.0f}"
        )

    with col2:
        st.metric(
            "Predicted Demand",
            f"{predicted_demand:.0f} units"
        )

    col3, col4 = st.columns(2)

    with col3:
        st.metric(
            "Expected Sales",
            f"{expected_sales} units"
        )

    with col4:
        st.metric(
            "Expected Revenue",
            f"₹{expected_revenue:,.0f}"
        )

    st.metric(
        "Expected Profit",
        f"₹{expected_profit:,.0f}"
    )
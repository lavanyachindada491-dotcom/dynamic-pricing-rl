import random
from collections import defaultdict

import numpy as np


class QLearningAgent:

    def __init__(
        self,
        actions,
        learning_rate=0.1,
        discount_factor=0.95,
        exploration_rate=1.0,
        exploration_decay=0.995,
        min_exploration_rate=0.01
    ):
        self.actions = actions

        self.learning_rate = learning_rate
        self.discount_factor = discount_factor

        self.exploration_rate = exploration_rate
        self.exploration_decay = exploration_decay
        self.min_exploration_rate = min_exploration_rate

        self.q_table = defaultdict(
            lambda: np.zeros(len(actions))
        )

    def choose_action(self, state):

        # Exploration:
        # Try random actions to discover what works.
        if random.random() < self.exploration_rate:
            return random.choice(self.actions)

        # Exploitation:
        # Choose the action with the highest learned value.
        return int(
            np.argmax(self.q_table[state])
        )

    def update(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        current_q = self.q_table[state][action]

        if done:
            target = reward
        else:
            best_next_q = np.max(
                self.q_table[next_state]
            )

            target = (
                reward
                + self.discount_factor * best_next_q
            )

        self.q_table[state][action] += (
            self.learning_rate
            * (target - current_q)
        )

    def decay_exploration(self):

        self.exploration_rate = max(
            self.min_exploration_rate,
            self.exploration_rate
            * self.exploration_decay
        )
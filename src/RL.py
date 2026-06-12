"""Autorzy: Klaudia Niedziałkowska, Jakub Barszczewski."""

import numpy as np
import matplotlib.pyplot as plt


class QLearningAgent:
    """Q-learning agent for Differential Evolution parameter adaptation."""
    def __init__(self, beta, gamma, epsilon, actions):
        """beta - learning rate
        gamma - discount factor
        epsilon - exploration rate
        actions - list of available actions"""
        self.beta = beta
        self.gamma = gamma
        self.epsilon = epsilon
        self.actions = actions
        self.Q_table = np.zeros((3, 3, len(actions)))
        self.cumulative_reward = 0

    def categorise_diversity(self, d):
        """Map diversity numeric value to category."""
        return 0 if d < 10 else (1 if d <= 100 else 2)

    def categorise_success(self, s):
        """Map success numeric value to category."""
        return 0 if s < 0.05 else (1 if s <= 0.2 else 2)

    def get_state(self, diversity, success_rate):
        """Returns the state tuple based on calculated diversity and success rate."""
        d = self.categorise_diversity(diversity)
        s = self.categorise_success(success_rate)
        return (d, s)

    def choose_action(self, state):
        """Return chosen action based on current state using epsilon-greedy policy."""
        rand = np.random.randint
        if np.random.random() < self.epsilon:
            return self.actions[rand(0, len(self.actions))]
        else:
            action_idx = np.argmax(self.Q_table[state[0], state[1]])
            return self.actions[action_idx]

    def update(self, state, action, reward, next_state):
        """Updating Q-table values."""
        self.cumulative_reward += reward
        # delta = r + gamma * max_a' Q(s', a') - Q(s, a)
        delta = reward + self.gamma * max(self.Q_table[next_state[0], next_state[1]]) - self.Q_table[state[0], state[1], self.actions.index(action)]
        # Q(s, a) <-- Q(s, a) + beta * delta
        self.Q_table[state[0], state[1], self.actions.index(action)] += self.beta * delta

    def draw_Qtable(self, path='data/qtable_values.png'):
        """Draw and save Q-table policy plot."""
        best_actions = np.argmax(self.Q_table, axis=2)

        labels = np.empty((3, 3), dtype=object)
        for i in range(3):
            for j in range(3):
                action = self.actions[best_actions[i, j]]
                labels[i, j] = f"{action[0]}\nF={action[1]}"

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(best_actions, cmap='tab20')

        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(['mała', 'średnia', 'duża'])
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(['niski', 'średni', 'wysoki'])
        ax.set_xlabel('Diversity')
        ax.set_ylabel('Success rate')
        ax.set_title('Polityka agenta — najlepsza akcja per stan')

        for i in range(3):
            for j in range(3):
                ax.text(j, i, labels[i, j], ha='center', va='center', fontsize=8)

        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(path)
        plt.close()

    def draw_Qtable_values(self, path='data/qtable_values.png'):
        """Draw and save maximum Q-values plot."""
        best_values = np.max(self.Q_table, axis=2)

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(best_values, cmap='Greens')

        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(['mała', 'średnia', 'duża'])
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(['niski', 'średni', 'wysoki'])
        ax.set_xlabel('Diversity')
        ax.set_ylabel('Success rate')
        ax.set_title('Wartości Q maksymalne')

        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{best_values[i,j]:.2f}",
                    ha='center', va='center',
                    fontsize=11, color='black')

        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(path)
        plt.close()

    def load(self, path='data/Qtable.csv'):
        """Load flattened Q-table from CSV."""
        flat = np.loadtxt(path, delimiter=',')
        self.Q_table = flat.reshape(3, 3, 16)
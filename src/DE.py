"""Autorzy: Klaudia Niedziałkowska, Jakub Barszczewski."""

import numpy as np


class ClassicalDEAgent:
    """Fake agent for classic DE"""

    def get_state(self, diversity, success_rate):
        return (0, 0)

    def choose_action(self, state):

        return ("rand1", 0.8)

    def update(self, state, action, reward, next_state):
        pass


class DE:
    """Differential Evolution algorithm implementation."""

    def __init__(self, fitness_function, dimensionality=10):
        """CR - crossover probability
        F - differential weight
        mi - population size"""
        self.t_max = 100000
        self.CR = 0.5
        self.F = 0.8
        self.mi = 100
        self.alfa = 0.1
        self.D = dimensionality
        self.current_mutation_strategy = "rand1"
        self.fitness_func = fitness_function

    def evaluate(self, x):
        """
        Returns the individual's score using a function from the CEC2017 benchmark.
        """
        return self.fitness_func(x.flatten())

    def get_mutation_strategies(self):
        """Dictionary of mutation strategies."""
        return {
            "rand1": self._mutation_rand1,
            "current_to_best": self._mutation_current_to_best,
            "best_jitter": self._mutation_best_jitter,
            "current_to_p_best": self._mutation_current_to_p_best
        }

    def _get_indices(self, exclude_idx, n):
        """Helper function for generating unique indexes."""
        available = [idx for idx in range(self.mi) if idx != exclude_idx]
        return np.random.choice(available, n, replace=False)

    def _mutation_rand1(self, P, i, best_idx):
        r1, r2, r3 = self._get_indices(i, 3)
        return self.P[r1] + self.F * (self.P[r2] - self.P[r3])

    def _mutation_current_to_best(self, P, i, best_idx):
        r1, r2 = self._get_indices(i, 2)
        return self.P[i] + self.F * (self.P[best_idx] - self.P[i]) + self.F * (self.P[r1] - self.P[r2])

    def _mutation_best_jitter(self, P, i, best_idx):
        Fj = self.F + 0.0001 * np.random.uniform(0, 1)
        r1, r2 = self._get_indices(i, 2)
        return self.P[best_idx] + Fj * (self.P[r1] - self.P[r2])

    def _mutation_current_to_p_best(self, P, i, best_idx):
        """The starting point is the i-th individual, which is moved toward a
        randomly selected individual from among the ⌊p · μ⌋ best in the population, where p ∈ (0, 1]."""
        p = 0.1
        top_indices = np.argsort(self.fitness_values)[
            :max(1, int(p * self.mi))]
        p_best_idx = np.random.choice(top_indices)
        r1, r2 = self._get_indices(i, 2)
        return self.P[i] + self.F * (self.P[p_best_idx] - self.P[i]) + self.F * (self.P[r1] - self.P[r2])

    def initialize_p0(self):
        """Initialize population and evaluate it."""
        UPPER_BOUND = 100
        self.P = np.random.uniform(-UPPER_BOUND,
                                   UPPER_BOUND, size=(self.mi, self.D))
        self.fitness_values = np.array([self.evaluate(ind) for ind in self.P])
        return self.P

    def crossover_binomial(self, mutant, target):
        cross_points = np.random.rand(len(target)) < self.CR
        return np.where(cross_points, mutant, target)

    def findBest(self):
        """Return best individual."""
        best_idx = np.argmin(self.fitness_values)
        return self.P[best_idx], self.fitness_values[best_idx], best_idx

    def categorise_diversity(self, d):
        """Map diversity numeric value to category."""
        if d < 10:
            return 0
        elif d < 100:
            return 1
        else:
            return 2

    def categorise_success(self, s):
        """Map success numeric value to category."""
        if s < 0.05:
            return 0
        elif s < 0.2:
            return 1
        else:
            return 2

    def calculate_diveristy(self, P):
        """Calculating diversity of population"""
        centroid = np.mean(P, axis=0)  # calculate the population center vector
        # the distance of each individual from the population center vector
        dists = np.linalg.norm(P - centroid, axis=1)
        return np.mean(dists)  # avarage of dists

    def solve(self, agent, training=True):
        """Run the main loop of the evolution algorithm."""
        self.P = self.initialize_p0()
        t = 0
        replacements = 0
        diversity = self.calculate_diveristy(self.P)
        strategies = self.get_mutation_strategies()
        current_state = agent.get_state(diversity, 0)
        current_action = agent.choose_action(current_state)
        self.current_mutation_strategy, self.F = current_action

        convergence_history = []

        while t < self.t_max:
            _, _, best_idx = self.findBest()

            # saving fitness values
            if t % 1000 == 0:
                _, best_fitness_now, _ = self.findBest()
                convergence_history.append(best_fitness_now)

            for i in range(len(self.P)):
                strat_func = strategies[self.current_mutation_strategy]
                mutant = strat_func(self.P, i, best_idx)

                new_agent = self.crossover_binomial(mutant, self.P[i])
                o_new_agent = self.evaluate(new_agent)
                o_current_agent = self.fitness_values[i]

                # replacing if found better agent
                if o_new_agent <= o_current_agent:
                    self.P[i] = new_agent
                    self.fitness_values[i] = o_new_agent
                    replacements += 1

                t += 1

                # updating current_mutation_strategy and F
                if t % (20 * self.mi) == 0:
                    old_diversity = diversity
                    diversity = self.calculate_diveristy(self.P)
                    success_rate = replacements / (20 * self.mi)
                    reward = success_rate + self.alfa * \
                        np.abs(old_diversity -
                               diversity)  # Exploration-exploitation trade-off
                    new_state = agent.get_state(diversity, success_rate)
                    if training is True:
                        agent.update(current_state, current_action,
                                     reward, new_state)
                    current_action = agent.choose_action(new_state)
                    self.current_mutation_strategy, self.F = current_action
                    current_state = new_state

                    replacements = 0

        agent_best, o_best, _ = self.findBest()
        return agent_best, o_best, convergence_history

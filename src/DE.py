import numpy as np


class DE:
    """Differential Evolution algorithm implementation."""

    def __init__(self, fitness_function, dimensionality=10):
        """CR - crossover probability
        F - differential weight
        mi - population size"""
        self.CR = 0.5
        self.F = 0.8
        self.mi = 100
        self.D = dimensionality
        self.current_mutation_strtegy = "rand1"
        self.fitness_func = fitness_function

    def evaluate(self, x):
        """
        Zwraca ocenę osobnika przy użyciu funkcji z benchmarku CEC2017.
        Wartość ta jest różnicą między uzyskanym wynikiem a teoretycznym optimum.
        """
        # Benchmark CEC2017 w Pythonie zazwyczaj przyjmuje macierz (N, D)
        # Jeśli x jest pojedynczym osobnikiem (1, D), wynik będzie skalarem lub tablicą 1-elementową
        if x.ndim == 1:
            x = x.reshape(1, -1)
        return self.fitness_function(x)

    def get_mutation_strategies(self):
        """Słownik strategii mutacji dla łatwego przełączania."""
        return {
            "rand1": self._mutation_rand1,
            "current_to_best": self._mutation_current_to_best,
            "best_jitter": self._mutation_best_jitter,
            "current_to_p_best": self._mutation_current_to_p_best
        }

    def _get_indices(self, exclude_idx, n):
        """Pomocnicza funkcja do losowania unikalnych indeksów."""
        available = [idx for idx in range(self.mi) if idx != exclude_idx]
        return np.random.choice(available, n, replace=False)

    def _mutation_rand1(self, Pt, i, best_idx):
        r1, r2, r3 = self._get_indices(i, 3)
        return Pt[r1] + self.F * (Pt[r2] - Pt[r3])

    def _mutation_current_to_best(self, Pt, i, best_idx):
        r1, r2 = self._get_indices(i, 2)
        return Pt[i] + self.F * (Pt[best_idx] - Pt[i]) + self.F * (Pt[r1] - Pt[r2])

    def _mutation_best_jitter(self, Pt, i, best_idx):
        Fj = self.F + 0.0001 * np.random.unifrom(0, 1)
        r1, r2 = self._get_indices(i, 2)
        return Pt[best_idx] + Fj * (Pt[r1] - Pt[r2])

    def _mutation_current_to_p_best(self, Pt, i, best_idx):
        """Bazą jest osobnik i-ty, przesuwany w stronę losowo wybranego osobnika spośród ⌊p · μ⌋ 
        najlepszych w populacji, gdzie p ∈ (0, 1]"""
        p = 0.1
        top_indices = np.argsort([ind.fitness for ind in Pt])[
            :max(1, int(p * self.mi))]
        p_best_idx = np.random.choice(top_indices)
        r1, r2 = self._get_indices(i, 2)
        return Pt[i] + self.F * (Pt[p_best_idx] - Pt[i]) + self.F * (Pt[r1] - Pt[r2])

    def initialize_p0(self):
        UPPER_BOUND = 100
        DIMENSIONALITY = 10
        self.P = np.random.uniform(-UPPER_BOUND,
                                   UPPER_BOUND, size=(self.mi, DIMENSIONALITY))
        self.fitness_values = np.array([self.evaluate(ind) for ind in self.P])

    def crossover_binomial(self, mutant, target):
        cross_points = np.random.rand(len(target)) < self.CR
        return np.where(cross_points, mutant, target)

    def findBest(self, P, o):
        """Return best individual."""
        best_idx = np.argmin(o)
        return P[best_idx], o[best_idx], best_idx

    def solve(self, *args, **kwargs):
        """Run the main loop of the evolution algorithm."""
        p0 = self.initialize_p0(self.mi)
        t = 0
        o = self.evaluate(p0)
        Pt = p0

        strategies = self.get_mutation_strategies()
        while t < self.t_max:
            for i in range(len(Pt)):
                o = self.evaluate(Pt)
                mutant = strategies[self.current_mutation_strtegy](
                    Pt, i, self.findBest(Pt, o))

                new_agent = self.crossover_binomial(mutant, Pt[i])
                o_new_agent = self.evaluate(new_agent)
                o_current_agent = self.evaluate(Pt[i])
                if o_new_agent <= o_current_agent:
                    Pt[i] = new_agent
                t += 1
                if t % 100 == 0:
                    print(t)
        agent_best, o_best, i_best = self.findBest(Pt, o)
        return agent_best, o_best

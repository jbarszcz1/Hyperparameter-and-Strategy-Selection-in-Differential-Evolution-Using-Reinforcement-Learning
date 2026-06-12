"""Autorzy: Klaudia Niedziałkowska, Jakub Barszczewski."""

import sys
import os
import numpy as np
import pandas as pd
from DE import DE, ClassicalDEAgent
from RL import QLearningAgent
import matplotlib.pyplot as plt
import multiprocessing as mp
from functools import partial
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from cec2017.functions import f1, f4, f7, f11, f15, f21, f3, f10, f17, f29

train_dataset = [f1, f4, f7, f11, f15, f21]

test_dataset = [f3, f10, f17, f29]

theoretical_optima = {
    "f1": 100.0,
    "f3": 300.0,
    "f4": 400.0,
    "f7": 700.0,
    "f10": 1000.0,
    "f11": 1100.0,
    "f15": 1500.0,
    "f17": 1700.0,
    "f21": 2100.0,
    "f29": 2900.0
}


def run_single_optimization(run_idx, solver, agent, training):
    best_agent, best_fitness = solver.solve(agent, training=training)
    return best_fitness


def plot_cumulative_rewards(cumulative_rewards, path='data/cumulative_rewards.png'):
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(cumulative_rewards) + 1),
             cumulative_rewards, marker='o')
    plt.title('Nagroda skumulowana per epoka')
    plt.xlabel('Epoka')
    plt.ylabel('Suma nagród')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def test(agent, test_dataset, theoretical_optima, dataset_name):
    summary_results = []
    history_results = []
    agent.draw_Qtable_values()
    for func in test_dataset:
        func_name = func.__name__
        optimum = theoretical_optima[func_name]

        print(f"Start of optimisation of {func_name} (Optimum: {optimum}) ---")

        solver = DE(fitness_function=func, dimensionality=10)

        errors_for_func = []
        all_runs_history = []
        for run in range(25):
            best_agent, best_fitness, history = solver.solve(
                agent, training=False)

            # calculation of the final error
            error_e = best_fitness - optimum
            errors_for_func.append(error_e)
            all_runs_history.append(history)

            # print(f"Run {run+1}: E = {error_e:.6e}")

        stats = {
            "Function": func_name,
            "Mean": np.mean(errors_for_func),
            "Median": np.median(errors_for_func),
            "Std": np.std(errors_for_func),
            "Min_error": np.min(errors_for_func),
            "Max_error": np.max(errors_for_func)
        }
        summary_results.append(stats)

        mean_convergence = np.mean(all_runs_history, axis=0)
        np.savetxt(
            f'data/convergence_rl_de_{func_name}_{dataset_name}.csv', mean_convergence, delimiter=',')

        print(
            f"Results for {func_name}: Mean = {stats['Median']:.2e}, Std = {stats['Std']:.2e}")

        if dataset_name == "test_dataset":
            t = "trenujący"
        else:
            t = "testujący"

        plt.figure(figsize=(8, 5))
        plt.boxplot(errors_for_func)
        plt.title(
            f"Rozkład błędu E dla funkcji {func_name} zbiór {t} (25 uruchomień)")
        plt.ylabel("Błąd E")
        plt.savefig(f"data/{func_name}_{dataset_name}.png")
        plt.close()

    df = pd.DataFrame(summary_results)
    df.to_csv(f'data/summary_metrics_test_{dataset_name}.csv', index=False)


def train(agent, train_dataset, theoretical_optima, epochs):
    cumulative_rewards = []
    summary_results = []
    for epoch_number in range(epochs):
        agent.cumulative_reward = 0
        # agent.epsilon = 0.4
        agent.epsilon = max(0.1, 0.4 * (0.9 ** epoch_number))
        print(f'Epoch {epoch_number}, epsilon = {agent.epsilon} ')
        for func in train_dataset:
            func_name = func.__name__
            optimum = theoretical_optima[func_name]

            print(
                f"Start of optimisation of {func_name} (Optimum: {optimum}) ---")

            solver = DE(fitness_function=func, dimensionality=10)

            errors_for_func = []
            for run in range(25):
                best_agent, best_fitness, _ = solver.solve(
                    agent, training=True)

                # calculation of the final error
                error_e = best_fitness - optimum
                errors_for_func.append(error_e)

                print(f"Run {run+1}: E = {error_e:.6e}")

            stats = {
                "Function": func_name,
                "Mean": np.mean(errors_for_func),
                "Median": np.median(errors_for_func),
                "Std": np.std(errors_for_func),
                "Min_error": np.min(errors_for_func),
                "Max_error": np.max(errors_for_func)
            }
            summary_results.append(stats)

            print(
                f"Results for {func_name}: Mean = {stats['Median']:.2e}, Std = {stats['Std']:.2e}")

            plt.figure(figsize=(8, 5))
            plt.boxplot(errors_for_func)
            plt.title(f"Distribution of error E for {func_name} (25 runs)")
            plt.ylabel("Error E")
            plt.savefig(f"data/{func_name}.png")
            plt.close()

            agent.draw_Qtable(path=f"data/qtable_{epoch_number}.png")
            agent.draw_Qtable_values(
                path=f"data/qtable_values_{epoch_number}.png")

        df = pd.DataFrame(summary_results)
        df.to_csv(f'data/summary_metrics.csv', index=False)
        np.savetxt('data/Qtable.csv', agent.Q_table.flatten(), delimiter=',')
        cumulative_rewards.append(agent.cumulative_reward)
    plot_cumulative_rewards(cumulative_rewards=cumulative_rewards)


def run_classical_de(dataset, theoretical_optima, dataset_name):
    summary_results = []
    history_results = []
    dummy_agent = ClassicalDEAgent()

    for func in dataset:
        func_name = func.__name__
        optimum = theoretical_optima[func_name]

        solver = DE(fitness_function=func, dimensionality=10)

        errors_for_func = []
        all_runs_history = []

        for run in range(25):
            best_agent, best_fitness, history = solver.solve(
                dummy_agent, training=False)

            error_e = best_fitness - optimum
            errors_for_func.append(error_e)
            all_runs_history.append(history)

            print(f"Run {run+1}: E = {error_e:.6e}")

        stats = {
            "Function": func_name,
            "Mean": np.mean(errors_for_func),
            "Median": np.median(errors_for_func),
            "Std": np.std(errors_for_func),
            "Min_error": np.min(errors_for_func),
            "Max_error": np.max(errors_for_func)
        }
        summary_results.append(stats)
        mean_convergence = np.mean(all_runs_history, axis=0)
        np.savetxt(
            f'data/convergence_de_{func_name}_{dataset_name}.csv', mean_convergence, delimiter=',')

        print(
            f"Results for {func_name}: Mean = {stats['Median']:.2e}, Std = {stats['Std']:.2e}")

        if dataset_name == "test_dataset":
            t = "trenujący"
        else:
            t = "testujący"

        plt.figure(figsize=(8, 5))
        plt.boxplot(errors_for_func)
        plt.title(
            f"Klasyczny DE - Rozkład błędu dla funkcji {func_name} zbiór {t} (25 uruchomień)")
        plt.ylabel("Błąd E")
        plt.savefig(f"data/classical_{func_name}_{dataset_name}.png")
        plt.close()

    df = pd.DataFrame(summary_results)
    df.to_csv(
        f'data/classical_summary_metrics_{dataset_name}.csv', index=False)


def plot_combined_convergence(func_name, dataset_name):
    rl_de_data = np.loadtxt(
        f'data/convergence_rl_de_{func_name}_{dataset_name}.csv', delimiter=',')
    de_data = np.loadtxt(
        f'data/convergence_de_{func_name}_{dataset_name}.csv', delimiter=',')

    fes = range(0, 100000, 1000)

    plt.figure(figsize=(10, 6))

    # Linia dla DE + RL
    plt.plot(fes, rl_de_data, label='Hybryda DE + Q-Learning ', linewidth=2.5)

    # Linia dla Klasycznego DE
    plt.plot(fes, de_data, label='Klasyczne DE (rand/1/bin, F=0.8)',
             linestyle='--', linewidth=2.5)

    if dataset_name == "test_dataset":
        t = "testującym"
    else:
        t = "trenującym"

    plt.title(
        f"Krzywa zbieżności algorytmów dla funkcji {func_name} na zbiorze {t}", fontsize=14)
    plt.xlabel("Liczba wywołań funkcji celu (FEs)", fontsize=11)
    plt.ylabel("Średnia wartość oceny (skala logarytmiczna)", fontsize=11)

    plt.yscale('log')

    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.legend(fontsize=11, loc="upper right")
    plt.tight_layout()

    output_path = f"data/comparison_plot_{func_name}_{dataset_name}.png"
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_history(dataset, dataset_name):
    for func in dataset:
        func_name = func.__name__
        plot_combined_convergence(func_name, dataset_name)


def main():
    strategies = ["rand1", "current_to_best",
                  "best_jitter", "current_to_p_best"]
    F_values = [0.4, 0.6, 0.8, 1.0]
    actions = [(s, f) for s in strategies for f in F_values]
    agent = QLearningAgent(beta=0.1, gamma=0.9, epsilon=0.4, actions=actions)
    train(agent, train_dataset, theoretical_optima, epochs=30)

    # porównanie DE z QLDE na zbiorze testującym
    dataset_name = "test_dataset"
    agent2 = QLearningAgent(beta=0.1, gamma=0.9, epsilon=0, actions=actions)
    agent2.load()
    test(agent2, test_dataset, theoretical_optima, dataset_name)  # DE + RL tests
    run_classical_de(test_dataset, theoretical_optima,
                     dataset_name)  # classical DE tests
    plot_history(test_dataset, dataset_name)

    # porównanie DE z QLDE na zbiorze trenującym
    dataset_name = "train_dataset"
    test(agent2, train_dataset, theoretical_optima, dataset_name)  # DE + RL tests
    run_classical_de(train_dataset, theoretical_optima,
                     dataset_name)  # classical DE tests
    plot_history(train_dataset, dataset_name)


if __name__ == "__main__":
    main()

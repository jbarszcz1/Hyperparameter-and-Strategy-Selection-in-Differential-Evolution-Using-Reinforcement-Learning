import sys
import os
import numpy as np
import pandas as pd
from DE import DE
import matplotlib.pyplot as plt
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

def main():
    summary_results = []

    for func in train_dataset:
        func_name = func.__name__ 
        optimum = theoretical_optima[func_name]
        
        print(f"Start of optimisation of {func_name} (Optimum: {optimum}) ---")
        
        solver = DE(fitness_function=func, dimensionality=10)
        
        errors_for_func = []
        for run in range(25):
            best_agent, best_fitness = solver.solve()
            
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

        print(f"Results for {func_name}: Mean = {stats['Median']:.2e}, Std = {stats['Std']:.2e}")

        plt.figure(figsize=(8, 5))
        plt.boxplot(errors_for_func)
        plt.title(f"Distribution of error E for {func_name} (25 runs)")
        plt.ylabel("Error E")
        plt.savefig(f"data/{func_name}.png")
        plt.close() 

    df = pd.DataFrame(summary_results)
    df.to_csv('data/summary_metrics.csv', index=False)

if __name__ == "__main__":
    main()
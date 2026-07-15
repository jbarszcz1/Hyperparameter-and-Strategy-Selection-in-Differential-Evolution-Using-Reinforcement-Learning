# QLDE: Reinforcement Learning-based Parameter and Strategy Selection in Differential Evolution

This repository contains the implementation of a hybrid optimization algorithm (QLDE) that combines classic Differential Evolution (DE) with a Reinforcement Learning (RL) agent. The RL agent dynamically controls the mutation strategy and scaling factor $F$ based on the current state of the population.

The algorithm is tested and evaluated on the challenging CEC2017 benchmark.

## Project Description

In classic Differential Evolution, selecting appropriate hyperparameters (such as $F$) and mutation strategies is critical to search efficiency but often requires manual trial and error. This project implements a Q-learning agent to automate and optimize this process during execution.

### MDP Formulation
- **State Space:** Discretized representation of population state based on:
  - **Success Rate:** The ratio of generated mutants that survive selection.
  - **Population Diversity:** The average distance of individuals from the population center.
- **Action Space:** Combinations of mutation strategies (e.g., `best_jitter`, `current_to_p_best`, `current_to_best`) and scaling factor values ($F \in [0.4, 0.6, 1.0]$).
- **Reward Function:** Based on the success rate and absolute change in population diversity over a window of 20 generations, encouraging exploration and preventing premature convergence.

## Key Features

- **Adaptive Parameter Control:** Dynamic tuning of $F$ and mutation strategies in real-time.
- **Q-Learning Agent:** Trained over multiple episodes to maximize cumulative optimization rewards.
- **CEC2017 Benchmark Integration:** Evaluated on diverse function types (unimodal, simple multimodal, hybrid, and composite).
- **Comprehensive Evaluation:** Comparative statistics (mean, median, standard dev., min/max error) against standard DE (DE/rand/1/bin, $F = 0.8$).

## Getting Started

### Prerequisites

- Python 3.x
- NumPy
- Matplotlib
- CEC2017 Python wrapper (as specified in the benchmark guidelines)

### Running the Project

To train the Q-learning agent and run the benchmarks:

```bash
python main.py
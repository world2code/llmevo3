# Galaxy: GELL Implementation

## Overview
This repository contains the reference implementation of the **Guided Evolutionary Language Learner (GELL)** framework, as described in the paper "On LLM Evolution: A Theoretical Framework for Stable and Autonomous Learning".

The project simulates the co-evolutionary dynamics of a self-improving AI system, demonstrating how **Anchored Evolution** can mitigate common pathologies like concept drift and diversity collapse.

## Project Structure
The codebase is organized as follows:

- **`gell_simulation/`**: Core package containing the simulation logic.
  - **`gell.py`**: Defines the abstract base classes (`Agent`, `Environment`, `GELLFramework`) and the concrete `VectorSimulation` class which implements the theoretical model using high-dimensional vectors.
  - **`experiment.py`**: The main entry point. It configures and runs multiple experimental conditions (Unguided, Anchored, GELL, Ablations) and generates visualization plots.

## Installation
The project requires Python 3 and the following dependencies:
- `numpy`
- `matplotlib`

## Usage
To run the full suite of experiments and generate the results:

```bash
python -m gell_simulation.experiment
```

This will perform the following steps:
1.  Run simulations for 7 different configurations (including baselines and ablation studies).
2.  Save the raw numerical results to `experiment_results.json`.
3.  Generate a summary figure `gell_results.png`.

## Results
The simulation produces a 2x2 grid of plots (`gell_results.png`) illustrating key findings:

1.  **Concept Drift Mitigation**: Comparing Unguided (R-Zero), Anchored (R-FEW), and GELL methods.
2.  **Diversity Maintenance**: showing how GELL maintains curriculum diversity over time.
3.  **Effect of Anchoring Strength**: Analyzing the impact of different alpha values.
4.  **Ablation Studies**: value of Novelty and Complexity rewards.

## License
[License Information]
import numpy as np
import matplotlib.pyplot as plt
from gell import VectorSimulation
import os
import json

def run_experiment():
    iterations = 300


    base_config = {
        'dim': 10,
        'n_anchors': 50,
        'batch_size': 32,
        'lr_s': 0.1,
        'lr_c': 0.1,
        'audit_interval': 10,


        'k_max': 5,
        'lambda_k': 0.0,
        'alpha_max': 0.2,
        'lambda_alpha': 0.0,
        'w_K': 0.0,
        'w_N': 0.0,
        'w_D': 1.0
    }




    config_unguided = base_config.copy()
    config_unguided.update({
        'alpha_max': 0.0,
        'k_max': 0,
    })


    config_anchored = base_config.copy()
    config_anchored.update({
        'alpha_max': 0.2,
        'k_max': 5,
    })


    config_gell = base_config.copy()
    config_gell.update({
        'alpha_max': 0.2,
        'k_max': 5,
        'w_K': 2.0,
        'w_N': 2.0,
    })




    config_anchored_low = base_config.copy()
    config_anchored_low.update({
        'alpha_max': 0.05,
        'k_max': 5,
    })


    config_anchored_high = base_config.copy()
    config_anchored_high.update({
        'alpha_max': 0.5,
        'k_max': 5,
    })




    config_gell_no_novelty = base_config.copy()
    config_gell_no_novelty.update({
        'alpha_max': 0.2,
        'k_max': 5,
        'w_K': 2.0,
        'w_N': 0.0,
    })


    config_gell_no_complexity = base_config.copy()
    config_gell_no_complexity.update({
        'alpha_max': 0.2,
        'k_max': 5,
        'w_K': 0.0,
        'w_N': 2.0,
    })

    configs = {
        "unguided": config_unguided,
        "anchored": config_anchored,
        "gell": config_gell,
        "anchored_low": config_anchored_low,
        "anchored_high": config_anchored_high,
        "gell_no_novelty": config_gell_no_novelty,
        "gell_no_complexity": config_gell_no_complexity
    }

    results = {}

    for name, config in configs.items():
        print(f"Running {name} Simulation...")
        sim = VectorSimulation(config)
        sim.run(iterations)
        results[name] = {
            "truth_gap": sim.truth_gap_history,
            "diversity": sim.diversity_history
        }


    with open('experiment_results.json', 'w') as f:
        json.dump(results, f)

    print("Experiment complete. Results saved to experiment_results.json.")


    generate_plots(results)

def generate_plots(results):
    # Determine iterations from the first result
    iterations = range(len(next(iter(results.values()))['truth_gap']))

    plt.figure(figsize=(12, 10))

    plt.subplot(2, 2, 1)
    plt.plot(iterations, results['unguided']['truth_gap'], 'r--', label='Unguided', linewidth=2)
    plt.plot(iterations, results['anchored']['truth_gap'], 'b-', label='Anchored', linewidth=2)
    plt.plot(iterations, results['gell']['truth_gap'], 'g-', label='GELL', linewidth=2)
    plt.title('Main: Concept Drift Mitigation')
    plt.xlabel('Iterations')
    plt.ylabel('Truth Gap')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(2, 2, 2)
    plt.plot(iterations, results['unguided']['diversity'], 'r--', label='Unguided', linewidth=2)
    plt.plot(iterations, results['anchored']['diversity'], 'b-', label='Anchored', linewidth=2)
    plt.plot(iterations, results['gell']['diversity'], 'g-', label='GELL', linewidth=2)
    plt.title('Main: Diversity Maintenance')
    plt.xlabel('Iterations')
    plt.ylabel('Diversity')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(2, 2, 3)
    plt.plot(iterations, results['anchored_low']['truth_gap'], 'c--', label='Low Alpha (0.05)', linewidth=2)
    plt.plot(iterations, results['anchored']['truth_gap'], 'b-', label='Med Alpha (0.2)', linewidth=2)
    plt.plot(iterations, results['anchored_high']['truth_gap'], 'm-', label='High Alpha (0.5)', linewidth=2)
    plt.title('Effect of Anchoring Strength')
    plt.xlabel('Iterations')
    plt.ylabel('Truth Gap')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(2, 2, 4)
    plt.plot(iterations, results['gell']['diversity'], 'g-', label='GELL (Full)', linewidth=2)
    plt.plot(iterations, results['gell_no_novelty']['diversity'], 'y--', label='No Novelty', linewidth=2)
    plt.plot(iterations, results['gell_no_complexity']['diversity'], 'k:', label='No Complexity', linewidth=2)
    plt.title('Ablation: Components of Diversity')
    plt.xlabel('Iterations')
    plt.ylabel('Diversity')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig('gell_results.png')
    print("Plots saved to gell_results.png")

if __name__ == "__main__":
    run_experiment()



import matplotlib.pyplot as plt
import numpy as np
import csv

def plot_final_results(filename):
    CAPACITY = 2**26  # 64 MiB
    POP_SIZE = 10000  # Total population per generation,  (4 islands × 2500) in case of island-based ga

    all_data = []

    #  Load data from CSV
    with open(filename, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            all_data.append([float(val) for val in row])
    
    # Convert to NumPy array: shape (Generations, Runs)
    history_matrix = np.array(all_data)

    num_gens = history_matrix.shape[0]
    num_runs = history_matrix.shape[1]

    # Log-sampled indices for plotting
    log_steps = np.unique(np.logspace(0, np.log10(num_gens - 1), num=60, dtype=int))

    plt.figure(figsize=(12, 7))

    #  Plot all individual runs
    for r in range(num_runs):
        run_data = history_matrix[:, r]
        y_values = run_data[log_steps]
        x_values = (log_steps + 1) * POP_SIZE
        plt.plot(x_values, y_values, alpha=0.35, linewidth=1.1)

    # Plot the average convergence curve
    avg_fitness_per_gen = np.mean(history_matrix, axis=1)
    avg_y = avg_fitness_per_gen[log_steps]
    plt.plot((log_steps + 1) * POP_SIZE, avg_y, color='red', 
             linewidth=3.5, label=f'Average of {num_runs} runs')

    # Formatting
    plt.xscale('log')
    plt.yscale('log')
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.title("Cumulative minimum unused space – log-log scale")
    plt.xlabel("Iteration (fitness evaluations)")
    plt.ylabel("Best fitness value (unused bytes)")
    plt.legend()
    plt.tight_layout()

    # Best fitness and checking if condition is met
    best_overall_f = np.min(history_matrix)
    used_space = CAPACITY - best_overall_f
    usage_pct = (used_space / CAPACITY) * 100
    status_msg = (f"Condition f(x) <= 32 IS MET ({int(best_overall_f)} <= 32)"
                  if best_overall_f <= 32 
                  else f"Condition f(x) <= 32 NOT met ({int(best_overall_f)} > 32)")

    # Print results
    print("\n" + "═" * 70)
    print("OVERALL BEST SOLUTION")
    print(f"Used space : {int(used_space):,} bytes")
    print(f"Free space : {int(best_overall_f):,} bytes")
    print(f"STATUS     : {status_msg}")
    print("═" * 70)

    plt.show()


if __name__ == "__main__":
    # Ask user for CSV input filename
    filename = input("Enter the CSV file name containing GA results: ")
    plot_final_results(filename)
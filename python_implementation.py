import numpy as np
import matplotlib.pyplot as plt
import random
import time  # <-- for timing
import csv   # <-- for CSV export

# Start wall-clock timing
start_time = time.time()  # measures total runtime including all GA runs

# Array containing file sizes in bytes
# Each value represents one item that can be placed in the knapsack
s = np.array([
    173669, 275487, 1197613, 1549805, 502334, 217684, 1796841, 274708,
    631252, 148665, 150254, 4784408, 344759, 440109, 4198037, 329673,
    28602, 144173, 1461469, 187895, 369313, 959307, 1482335, 2772513,
    1313997, 254845, 486167, 2667146, 264004, 297223, 94694, 1757457,
    576203, 8577828, 498382, 8478177, 123575, 4062389, 3001419, 196884,
    617991, 421056, 3017627, 131936, 1152730, 2676649, 656678, 4519834,
    201919, 56080, 2142553, 326263, 8172117, 2304253, 4761871, 205387,
    6148422, 414559, 2893305, 2158562, 465972, 304078, 1841018, 1915571
], dtype=np.int64)

# Number of items (chromosome length)
D = len(s)

# Knapsack capacity: 64 MiB expressed in bytes
CAPACITY = 2**26  # 67108864 bytes

# Genetic algorithm parameters
POP_SIZE = 10000        # Number of individuals in the population
GENERATIONS = 100       # Number of generations per run
NUM_RUNS = 20           # Number of independent runs
PARENT_RATIO = 0.2      # Fraction of population selected as parents
NUM_PARENTS = int(POP_SIZE * PARENT_RATIO)
MUTATION_RATE = 0.015   # Probability of mutation for each gene (bit)
TOTAL_EVALS = GENERATIONS * POP_SIZE

def evaluate_f_x(population):
    # Compute total used space for each individual
    used = np.dot(population, s)

    # Remaining free space in the knapsack
    F = CAPACITY - used

    # Fitness function:
    # Feasible solutions (F >= 0) are evaluated by remaining free space
    # Infeasible solutions receive a penalty equal to CAPACITY
    scores = np.where(F >= 0, F, CAPACITY).astype(np.float64)

    return scores

def genetic_algorithm_run():
    # Initialize population with random binary chromosomes
    population = np.random.randint(0, 2, size=(POP_SIZE, D)).astype(np.int8)

    # List storing the best fitness value after each evaluation
    history = []

    # Best fitness value found so far
    best_f_so_far = float('inf')

    # Best chromosome found so far
    best_chrom = None

    # Main loop over generations
    for gen in range(GENERATIONS):

        # Evaluate fitness of the entire population
        f_values = evaluate_f_x(population)

        # Index of the best individual in the current generation
        min_idx = np.argmin(f_values)

        # Update the global best solution if improvement is found
        if f_values[min_idx] < best_f_so_far:
            best_f_so_far = f_values[min_idx]
            best_chrom = population[min_idx].copy()

        # Store the best-so-far fitness value once per evaluation
        for _ in range(POP_SIZE):
            history.append(best_f_so_far)

        # Sort individuals according to fitness (lower values are better)
        sorted_idx = np.argsort(f_values)

        # Select the best individuals as parents
        parents = population[sorted_idx[:NUM_PARENTS]]

        # Create a new population starting with elitism
        new_pop = [best_chrom]

        # Generate offspring until the population size is restored
        while len(new_pop) < POP_SIZE:

            # Randomly select two parents
            p1, p2 = parents[np.random.randint(NUM_PARENTS, size=2)]

            # Perform single-point crossover
            point = random.randint(1, D - 1)
            child = np.concatenate((p1[:point], p2[point:]))

            new_pop.append(child)

        # Replace the old population with the new one
        population = np.array(new_pop[:POP_SIZE])

        # Generate mutation mask
        mask = np.random.random(population.shape) < MUTATION_RATE

        # Prevent mutation of the elite individual
        mask[0, :] = False

        # Apply bit-flip mutation
        population[mask] = 1 - population[mask]

    # Compute total used space of the best chromosome
    final_used = np.dot(best_chrom, s)

    return history, best_chrom, int(best_f_so_far), int(final_used)

all_histories = []
best_overall_f = float('inf')
best_overall_chrom = None

print(f"Starting {NUM_RUNS} independent runs...\n")

# Execute the genetic algorithm multiple times
for r in range(1, NUM_RUNS + 1):

    history, chrom, free, used = genetic_algorithm_run()
    all_histories.append(history)

    # Keep track of the best solution across all runs
    if free < best_overall_f:
        best_overall_f = free
        best_overall_chrom = chrom


    # Print summary for each run
    print(f"Run {r:2d}  →  Used: {used:10,d} bytes  ")

# Export all histories to CSV
# Each row = one evaluation, columns = runs
with open("all_histories.csv", "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    # Loop over all evaluations
    for i in range(TOTAL_EVALS):
        row = [all_histories[r][i] for r in range(NUM_RUNS)]
        writer.writerow(row)

# End wall-clock timing
end_time = time.time()
total_time = end_time - start_time
print(f"\nTotal execution time: {total_time:.3f} seconds")  # Report total GA runtime

# Formatting values for the final report
binary_str = "".join(map(str, best_overall_chrom))
used_space = CAPACITY - best_overall_f
usage_pct = (used_space / CAPACITY) * 100
status_msg = f"Condition f(x) <= 32 IS MET ({best_overall_f} <= 32)" if best_overall_f <= 32 else f"Condition f(x) <= 32 NOT met ({best_overall_f} > 32)."

# Save results to ASCII file (result.txt) including the formatted report
with open("result.txt", "w", encoding="utf-8") as f:
    f.write(binary_str + "\n")
    f.write(str(best_overall_f) + "\n")
    f.write("═" * 70 + "\n")
    f.write("OVERALL BEST SOLUTION\n")
    f.write(f"Used space : {used_space:,} bytes\n")
    f.write(f"Free space : {best_overall_f:,} bytes\n")
    f.write(f"STATUS     : {status_msg}\n")
    f.write("═" * 70 + "\n")
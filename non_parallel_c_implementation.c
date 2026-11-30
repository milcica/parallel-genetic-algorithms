#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

// Array containing file sizes in bytes
// Each value represents one item that can be placed in the knapsack
#define D 64

// Knapsack capacity: 64 MiB expressed in bytes (2^26)
#define CAPACITY 67108864LL

// Genetic algorithm parameters
#define POP_SIZE 10000
#define GENERATIONS 100
#define NUM_RUNS 20
#define PARENT_RATIO 0.2
#define NUM_PARENTS ((int)(POP_SIZE * PARENT_RATIO))
#define MUTATION_RATE 0.015

// Total number of fitness evaluations per run
#define TOTAL_EVALS (GENERATIONS * POP_SIZE)

// File sizes (problem data)
const int64_t s[D] = {
    173669, 275487, 1197613, 1549805, 502334, 217684, 1796841, 274708,
    631252, 148665, 150254, 4784408, 344759, 440109, 4198037, 329673,
    28602, 144173, 1461469, 187895, 369313, 959307, 1482335, 2772513,
    1313997, 254845, 486167, 2667146, 264004, 297223, 94694, 1757457,
    576203, 8577828, 498382, 8478177, 123575, 4062389, 3001419, 196884,
    617991, 421056, 3017627, 131936, 1152730, 2676649, 656678, 4519834,
    201919, 56080, 2142553, 326263, 8172117, 2304253, 4761871, 205387,
    6148422, 414559, 2893305, 2158562, 465972, 304078, 1841018, 1915571
};

// Structure representing one individual
// genes   : binary chromosome (0 = item not selected, 1 = selected)
// fitness : unused space in the knapsack (lower is better)
typedef struct {
    int8_t genes[D];
    double fitness;
} Individual;

// Compute fitness of a chromosome
// Feasible solutions return remaining free space
// Infeasible solutions receive a penalty equal to CAPACITY
double evaluate_fitness(int8_t genes[D]) {
    int64_t used = 0;

    // Sum sizes of selected items
    for (int i = 0; i < D; i++) {
        if (genes[i]) {
            used += s[i];
        }
    }

    int64_t free_space = CAPACITY - used;

    return (free_space >= 0) ? (double)free_space : (double)CAPACITY;
}

// Comparison function for qsort
// Sorts individuals by increasing fitness
int compare_individuals(const void* a, const void* b) {
    Individual* indA = (Individual*)a;
    Individual* indB = (Individual*)b;

    if (indA->fitness < indB->fitness) return -1;
    if (indA->fitness > indB->fitness) return 1;
    return 0;
}

// Execute one full genetic algorithm run (serial execution)
void run_ga(int run_idx, double *history_flat) {

    // Allocate population arrays
    Individual *population = malloc(POP_SIZE * sizeof(Individual));
    Individual *new_pop    = malloc(POP_SIZE * sizeof(Individual));

    // Best solution found so far
    Individual best_ever;
    best_ever.fitness = (double)CAPACITY;

    // Initialize population with random binary chromosomes
    for (int i = 0; i < POP_SIZE; i++) {
        for (int j = 0; j < D; j++) {
            population[i].genes[j] = (int8_t)(rand() % 2);
        }
        population[i].fitness = evaluate_fitness(population[i].genes);
    }

    // Main loop over generations
    for (int gen = 0; gen < GENERATIONS; gen++) {

        // Sort population using qsort (serial sorting)
        qsort(population, POP_SIZE, sizeof(Individual), compare_individuals);

        // Update best-so-far solution
        if (population[0].fitness < best_ever.fitness) {
            memcpy(best_ever.genes, population[0].genes, D);
            best_ever.fitness = population[0].fitness;
        }

        // Store best fitness value once per evaluation
        for (int i = 0; i < POP_SIZE; i++) {
            history_flat[run_idx * TOTAL_EVALS + (gen * POP_SIZE + i)] =
                best_ever.fitness;
        }

        // Elitism: copy best individual unchanged
        memcpy(new_pop[0].genes, best_ever.genes, D);
        new_pop[0].fitness = best_ever.fitness;

        // Generate offspring via crossover
        for (int i = 1; i < POP_SIZE; i++) {

            int p1 = rand() % NUM_PARENTS;
            int p2 = rand() % NUM_PARENTS;

            int point = 1 + rand() % (D - 1);

            for (int j = 0; j < D; j++) {
                new_pop[i].genes[j] =
                    (j < point) ? population[p1].genes[j]
                                : population[p2].genes[j];
            }
        }

        // Apply mutation and evaluate fitness
        for (int i = 1; i < POP_SIZE; i++) {
            for (int j = 0; j < D; j++) {
                if (((double)rand() / RAND_MAX) < MUTATION_RATE) {
                    new_pop[i].genes[j] = 1 - new_pop[i].genes[j];
                }
            }
            new_pop[i].fitness = evaluate_fitness(new_pop[i].genes);
        }

        // Replace old population with new population
        memcpy(population, new_pop, POP_SIZE * sizeof(Individual));
    }

    printf("Run %d complete. Best Fitness: %.0f\n",
           run_idx + 1, best_ever.fitness);

    free(population);
    free(new_pop);
}

int main() {

    // Start timing (single-threaded execution)
    clock_t start_time = clock();

    // Seed random number generator
    srand((unsigned int)time(NULL));

    // Allocate memory for convergence histories
    double *all_histories =
        malloc(NUM_RUNS * TOTAL_EVALS * sizeof(double));

    if (!all_histories) {
        perror("Allocation failed");
        return 1;
    }

    printf("Starting GA runs...\n");

    // Execute runs sequentially
    for (int r = 0; r < NUM_RUNS; r++) {
        run_ga(r, all_histories);
    }

    // Write histories to CSV file
    FILE *fp = fopen("all_histories-non-pa.csv", "w");
    if (fp) {
        for (int i = 0; i < TOTAL_EVALS; i++) {
            for (int r = 0; r < NUM_RUNS; r++) {
                fprintf(fp, "%.0f%s",
                        all_histories[r * TOTAL_EVALS + i],
                        (r == NUM_RUNS - 1) ? "" : ",");
            }
            fprintf(fp, "\n");
        }
        fclose(fp);
    }

    free(all_histories);

    // End timing
    clock_t end_time = clock();
    double total_time =
        (double)(end_time - start_time) / CLOCKS_PER_SEC;

    printf("--------------------------\n");
    printf("NON PARALLEL EXECUTION SUMMARY\n");
    printf("Total Execution Time: %.4f seconds\n", total_time);
    printf("--------------------------\n");

    return 0;
}

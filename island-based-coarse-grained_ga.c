#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <omp.h>

// Array containing file sizes in bytes
// Each value represents one item that can be placed in the knapsack
#define D 64

// Knapsack capacity: 64 MiB expressed in bytes
#define CAPACITY 67108864LL

// Island GA parameters
#define NUM_ISLANDS 16                  // Number of islands in parallel GA
#define POP_SIZE_PER_ISLAND 625       // Population per island
#define GENERATIONS 100                // Number of generations per run
#define NUM_RUNS 20                    // Number of independent GA runs
#define PARENT_RATIO 0.2               // Fraction of population selected as parents
#define NUM_PARENTS ((int)(POP_SIZE_PER_ISLAND * PARENT_RATIO))
#define MUTATION_RATE 0.015            // Mutation probability per gene

// Migration configuration
#define MIGRATION_FREQUENCY 20         // Perform migration every 20 generations
#define MIGRATION_COUNT 5              // Number of top individuals to migrate

// Total number of fitness evaluations per run
#define TOTAL_EVALS (GENERATIONS * POP_SIZE_PER_ISLAND)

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

// Structure representing an individual
// genes   : binary chromosome (0 = item not selected, 1 = selected)
// fitness : unused space in the knapsack (lower is better)
typedef struct {
    int8_t genes[D];
    double fitness;
} Individual;

// Fitness evaluation function
// Feasible solutions return remaining free space
// Infeasible solutions get a penalty equal to CAPACITY
double evaluate_fitness(int8_t genes[D]) {
    int64_t used = 0;
    for (int i = 0; i < D; i++) if (genes[i]) used += s[i];
    int64_t free_space = CAPACITY - used;
    return (free_space >= 0) ? (double)free_space : (double)CAPACITY;
}

// Comparison function for qsort
// Sorts individuals by increasing fitness (best first)
int compare_individuals(const void* a, const void* b) {
    Individual* indA = (Individual*)a;
    Individual* indB = (Individual*)b;
    if (indA->fitness < indB->fitness) return -1;
    if (indA->fitness > indB->fitness) return 1;
    return 0;
}

// One GA run with islands, migration, and OpenMP parallelism
// Also records all fitness history for CSV
void run_island_ga(int run_idx, double *all_histories) {

    // Allocate population arrays for all islands
    Individual *islands[NUM_ISLANDS];
    for (int i = 0; i < NUM_ISLANDS; i++)
        islands[i] = malloc(POP_SIZE_PER_ISLAND * sizeof(Individual));

    // Track the best solution found globally across all islands
    double global_best = (double)CAPACITY;

    // Parallel region: one thread per island
    #pragma omp parallel num_threads(NUM_ISLANDS)
    {
        int id = omp_get_thread_num();                   // Island/thread ID
        unsigned int seed = (unsigned int)(time(NULL) ^ id ^ (run_idx << 8)); // Unique seed per island/thread/run combining current time, thread ID, and run index
        Individual *new_pop = malloc(POP_SIZE_PER_ISLAND * sizeof(Individual)); // Temp population

        // Initialize population randomly for this island
        for (int i = 0; i < POP_SIZE_PER_ISLAND; i++) {
            for (int j = 0; j < D; j++)
                islands[id][i].genes[j] = rand_r(&seed) % 2;  // Random 0/1
            islands[id][i].fitness = evaluate_fitness(islands[id][i].genes);
        }

        // Main loop over generations
        for (int gen = 0; gen < GENERATIONS; gen++) {

            // Sort population by fitness (best individuals first)
            qsort(islands[id], POP_SIZE_PER_ISLAND, sizeof(Individual), compare_individuals);

            // Update global best fitness across islands
            #pragma omp critical
            if (islands[id][0].fitness < global_best)
                global_best = islands[id][0].fitness;

            // Record fitness history for CSV
            for (int i = 0; i < POP_SIZE_PER_ISLAND; i++) {
                int idx = run_idx * TOTAL_EVALS + gen * POP_SIZE_PER_ISLAND + i;
                all_histories[idx] = global_best;
            }

            // Migration: exchange top individuals with neighbor island
            if (gen > 0 && gen % MIGRATION_FREQUENCY == 0) {
                #pragma omp barrier                          // Synchronize all threads before migration
                int target = (id + 1) % NUM_ISLANDS;        // Ring topology: each island sends top individuals to next, last wraps to first
                for (int m = 0; m < MIGRATION_COUNT; m++) { // Copy top individuals to neighbor
                    memcpy(islands[target][POP_SIZE_PER_ISLAND - 1 - m].genes,
                           islands[id][m].genes, D);
                    islands[target][POP_SIZE_PER_ISLAND - 1 - m].fitness =
                        islands[id][m].fitness;
                }
                #pragma omp barrier                          // Ensure migration complete
            }

            // Elitism: carry best individual forward unchanged
            memcpy(new_pop[0].genes, islands[id][0].genes, D);
            new_pop[0].fitness = islands[id][0].fitness;

            // Crossover and mutation for remaining population
            for (int i = 1; i < POP_SIZE_PER_ISLAND; i++) {
                int p1 = rand_r(&seed) % NUM_PARENTS;      // Parent 1 index
                int p2 = rand_r(&seed) % NUM_PARENTS;      // Parent 2 index
                int pt = 1 + rand_r(&seed) % (D - 1);      // One-point crossover
                for (int j = 0; j < D; j++)
                    new_pop[i].genes[j] = (j < pt) ? islands[id][p1].genes[j]
                                                   : islands[id][p2].genes[j];

                for (int j = 0; j < D; j++)                // Mutation
                    if (((double)rand_r(&seed) / RAND_MAX) < MUTATION_RATE)
                        new_pop[i].genes[j] = 1 - new_pop[i].genes[j];

                new_pop[i].fitness = evaluate_fitness(new_pop[i].genes); // Fitness evaluation
            }

            // Replace old population with new one
            memcpy(islands[id], new_pop, POP_SIZE_PER_ISLAND * sizeof(Individual));
        }

        free(new_pop); // Free temporary population buffer
    }

    // Report best fitness found in this run
    printf("Run %d complete. Best Fitness: %.0f\n", run_idx + 1, global_best);

    // Free memory for islands
    for (int i = 0; i < NUM_ISLANDS; i++) free(islands[i]);
}

int main() {

    double start_time = omp_get_wtime(); // Start wall-clock timing

    srand((unsigned int)time(NULL));     // Seed RNG 

    printf("Starting Island GA runs (Parallel)...\n");

    // Allocate memory to store all convergence histories
    double *all_histories =
        malloc(NUM_RUNS * TOTAL_EVALS * sizeof(double));
    if (!all_histories) {
        perror("Allocation failed");
        return 1;
    }

    // Execute multiple independent GA runs sequentially
    for (int r = 0; r < NUM_RUNS; r++)
        run_island_ga(r, all_histories);

    // Export results to CSV
    FILE *fp = fopen("all_histories-island.csv", "w");
    if (fp) {
        for (int i = 0; i < TOTAL_EVALS; i++) {
            for (int r = 0; r < NUM_RUNS; r++)
                fprintf(fp, "%.0f%s",
                        all_histories[r * TOTAL_EVALS + i],
                        (r == NUM_RUNS - 1) ? "" : ",");
            fprintf(fp, "\n");
        }
        fclose(fp);
    }

    free(all_histories);

    double total_time = omp_get_wtime() - start_time; // Wall-clock elapsed time

    printf("--------------------------\n");
    printf("ISLAND GA EXECUTION -  SUMMARY\n");  
    printf("Total Execution Time (Wall Clock): %.4f seconds\n", total_time);
    printf("--------------------------\n");

    return 0;
}

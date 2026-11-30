# Parallel Genetic Algorithms for Memory Optimization

## Overview

This project explores sequential and parallel genetic algorithms
for a combinatorial optimization problem involving memory utilization.

The objective is to select an optimal subset of 64 files to maximize
the utilization of a 64 MiB memory space without exceeding its capacity.

## Implementations

- Sequential Python implementation
- Sequential C implementation
- Master-Slave parallel implementation using OpenMP
- Island-based parallel implementation using OpenMP

## Key Concepts

- Genetic algorithms
- Parallel computing
- Multithreading and synchronization
- Fitness function optimization
- Static workload scheduling
- Critical sections and barriers
- Ring-topology migration
- Performance and convergence analysis

## Performance Results

| Implementation | Execution Time |
|---|---:|
| Sequential Python | 170.438 s |
| Sequential C | 16.8167 s |
| Master-Slave | 20.1668 s |
| Island-based | 8.4045 s |

The island-based implementation achieved approximately:

- 20x speedup compared to sequential Python
- 2x speedup compared to sequential C

The Master-Slave implementation demonstrated the impact
of parallelization overhead on computational performance.

## Convergence Analysis

Results were collected across 20 independent runs.

### Sequential Python

![Python](python-ga.png)

### Sequential C

![Sequential C](non-parallel-ga.png)

### Master-Slave

![Master-Slave](master-slave-ga.png)

### Island-based

![Island-based](island-ga.png)

## Technologies

C, Python, OpenMP, GCC, Matplotlib

## Compilation

```bash
gcc -O2 non_parallel_c_implementation.c -o ga_non_parallel -lm

gcc -O2 -fopenmp master-slave_ga.c -o ga_master-slave -lm

gcc -O2 -fopenmp island-based-coarse-grained_ga.c -o ga_island -lm
```

## Academic Context

Developed as part of the Optimization Algorithms in Engineering
course at the School of Electrical Engineering,
University of Belgrade.

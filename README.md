# graph-t-sne — the t-SNE gradient on large graphs, in parallel

Computes one gradient of **t-SNE** for sparse graphs with up to half a million
nodes and 30 million edges, using **Barnes–Hut** for the repulsive forces. The code
comes in four versions: **sequential**, **OpenMP**, **OpenCilk** and **Pthreads**.

![MNIST embedding computed by t-SNE](figures/mnist-embedding.png)

*Homework 1 of Parallel & Distributed Computer Systems (ECE, AUTh, 2026).
The original problem statement is in [`ASSIGNMENT.md`](ASSIGNMENT.md).*

## Highlights

- **~7× speed-up** on an 8-core laptop. The three parallel versions are within a few percent of each other.
- **Barnes–Hut is ~40× faster** than the direct O(n²) sum on 38k points (0.05 s vs 1.78 s, sequential).
- **Same results in every version**: they differ by less than 1e-13, only because additions run in a different order. ThreadSanitizer finds no data race.
- **Every phase is measured on its own**: P, attraction, tree build, centres of mass and tree walk. This shows where the scaling stops and why (memory bandwidth, load imbalance, hyper-threads).

## How it works

1. **P matrix.** Each row is calibrated by bisection to the target perplexity. Rows are handed out dynamically, because on `coPapersDBLP` some rows are 3,000× longer than others.
2. **Attraction.** A sparse sum over the edges, one row at a time.
3. **Repulsion (Barnes–Hut).** The points go into a quadtree built level by level from Morton keys (radix sort). Every point then walks the tree on its own, with θ = 0.5.
4. **Gradient.** `4 · (attraction − repulsion)`.

All the computation is written once, in `src/tsne.h`. Each parallel version only
decides how the loops are split among threads.

## Results

AMD Ryzen 7 6800HS (8 cores / 16 threads), gcc 13.3 and OpenCilk 3.0, `-O3 -march=native`, median of 7 runs.

| graph | nodes | edges | sequential | OpenMP | OpenCilk | Pthreads |
|---|---:|---:|---:|---:|---:|---:|
| `k49_norm_10NN` | 38,547 | 618,158 | 125 ms | 17 ms | 17 ms | 17 ms |
| `com-Amazon` | 334,863 | 1,851,744 | 644 ms | 85 ms | 82 ms | 87 ms |
| `coPapersDBLP` | 540,486 | 30,491,458 | 1851 ms | 270 ms | 258 ms | 269 ms |

The parallel versions use 16 threads.

![Speed-up of each phase](figures/scaling.png)

- The **tree walk** scales best, because each point works on its own and the tree fits in cache.
- The **attraction** stops at about 5×, because 4–8 threads already use almost all of the memory bandwidth (~39 GB/s).
- **Going past 8 threads** adds only 15–20%, because the extra hyper-threads share the same 8 cores.

The full analysis, including a model that predicted the times on the largest graph from the two smaller ones, is in
[`report/report.pdf`](report/report.pdf). The raw timings of every run are in [`results/raw/`](results/raw).

## Build and run

Requirements: gcc, [MATIO](https://github.com/tbeu/matio), and
[OpenCilk 3.0](https://www.opencilk.org/) (only for the Cilk version, expected at `/opt/opencilk-3.0.0`).

```bash
make                                                  # builds all versions into bin/
./bin/tsne_seq data/k49_norm_10NN                     # sequential
./bin/tsne_omp data/coPapersDBLP -p 8 -r 5 -o results # OpenMP, 8 threads, 5 runs
CILK_NWORKERS=8 ./bin/tsne_cilk data/coPapersDBLP -r 5 -o results
./bin/tsne_pthreads data/coPapersDBLP -p 8 -r 5 -o results
./bin/compare results/coPapersDBLP-seq.mat results/coPapersDBLP-omp.mat
```

All the options, the file layout and how to reproduce every experiment are in [`HOWTO.md`](HOWTO.md).

## Repository layout

| path | content |
|---|---|
| `src/` | the shared kernels (`tsne.h`), the driver and the four versions |
| `scripts/` | benchmarks, the prediction model and the plots |
| `results/` | the output of every version and the raw timings |
| `report/`, `slides/` | the report (PDF) and the presentation |
| `data/` | the three input graphs and the reference results |

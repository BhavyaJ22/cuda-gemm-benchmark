#!/usr/bin/env bash
set -e

mkdir -p results
make clean && make
./gemm_bench --sweep -r 10 -a gelu -o results/benchmark_results.csv | tee results/execution.log
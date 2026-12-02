# CUDA Tiled GEMM & Fused Activation Benchmark vs. cuBLAS

## Overview
In this project, we implement and benchmark single-precision General Matrix Multiplication (SGEMM) and fused neural-network epilogues (Bias + ReLU/GELU) in CUDA C++, comparing custom kernels against NVIDIA's `cuBLAS` library across matrix sizes from $512 \times 512$ to $4096 \times 4096$.

## Kernels Implemented
1. **`Naive_GEMM`**: Baseline global-memory matrix multiplication where each thread computes one output element.
2. **`Tiled_GEMM`**: $32 \times 32$ shared-memory tiled SGEMM that reduces global memory traffic by reusing tiles across thread blocks.
3. **`Tiled_Fused_GEMM`**: Fuses bias addition and activation (`ReLU` or `GELU`) directly into the tiled GEMM writeback step, avoiding an extra global-memory read/write pass.
4. **`cuBLAS_SGEMM` & `cuBLAS_Plus_Act`**: NVIDIA `cuBLAS` reference baselines (with and without a separate post-processing kernel for Bias + Activation).

## Project Structure
- `include/gemm_kernels.h` — Kernel and host-wrapper declarations.
- `src/gemm_kernels.cu` — CUDA kernel implementations and error-checking utilities.
- `src/main.cu` — CLI parser, CUDA event timing harness, and CSV logger.
- `Makefile` — Compilation rules using `nvcc` and `-lcublas`.
- `run.sh` — Automated build and full benchmark sweep script.
- `results/` — Saved `benchmark_results.csv` and `execution.log` artifacts.

## Build & Run
```bash
chmod +x run.sh
./run.sh

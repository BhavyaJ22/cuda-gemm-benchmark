#ifndef GEMM_KERNELS_H_
#define GEMM_KERNELS_H_

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <string>

constexpr int kTileSize = 32;

enum class ActivationType {
  kNone = 0,
  kReLU = 1,
  kGELU = 2
};

struct BenchmarkResult {
  int m;
  int n;
  int k;
  std::string kernel_name;
  std::string activation;
  float avg_time_ms;
  double gflops;
  float max_abs_error;
};

// Custom CUDA kernels
__global__ void GemmNaiveKernel(const float* a, const float* b, float* c,
                                int m, int n, int k);

__global__ void GemmTiledKernel(const float* a, const float* b, float* c,
                                int m, int n, int k);

__global__ void GemmTiledFusedKernel(const float* a, const float* b,
                                     const float* bias, float* c,
                                     int m, int n, int k,
                                     ActivationType act);

__global__ void ApplyBiasActivationKernel(float* c, const float* bias,
                                          int m, int n, ActivationType act);

// Host wrappers and utilities
void LaunchGemmNaive(const float* d_a, const float* d_b, float* d_c,
                     int m, int n, int k);

void LaunchGemmTiled(const float* d_a, const float* d_b, float* d_c,
                     int m, int n, int k);

void LaunchGemmTiledFused(const float* d_a, const float* d_b,
                          const float* d_bias, float* d_c,
                          int m, int n, int k, ActivationType act);

void LaunchCublasGemm(cublasHandle_t handle, const float* d_a,
                      const float* d_b, const float* d_bias, float* d_c,
                      int m, int n, int k, ActivationType act);

float ComputeMaxAbsError(const float* ref, const float* test, int size);
std::string ActivationToString(ActivationType act);

#endif  // GEMM_KERNELS_H_
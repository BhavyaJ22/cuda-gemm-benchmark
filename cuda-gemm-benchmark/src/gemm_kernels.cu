#include "gemm_kernels.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

__device__ __forceinline__ float ApplyActivation(float val, ActivationType act) {
  if (act == ActivationType::kReLU) {
    return val > 0.0f ? val : 0.0f;
  }
  if (act == ActivationType::kGELU) {
    // Fast tanh approximation of GELU
    const float kSqrt2OverPi = 0.7978845608f;
    const float kCoeff = 0.044715f;
    float inner = kSqrt2OverPi * (val + kCoeff * val * val * val);
    return 0.5f * val * (1.0f + tanhf(inner));
  }
  return val;
}

}  // namespace

__global__ void GemmNaiveKernel(const float* a, const float* b, float* c,
                                int m, int n, int k) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;

  if (row < m && col < n) {
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
      sum += a[row * k + i] * b[i * n + col];
    }
    c[row * n + col] = sum;
  }
}

__global__ void GemmTiledKernel(const float* a, const float* b, float* c,
                                int m, int n, int k) {
  __shared__ float tile_a[kTileSize][kTileSize];
  __shared__ float tile_b[kTileSize][kTileSize];

  int row = blockIdx.y * kTileSize + threadIdx.y;
  int col = blockIdx.x * kTileSize + threadIdx.x;
  float sum = 0.0f;

  int num_tiles = (k + kTileSize - 1) / kTileSize;
  for (int t = 0; t < num_tiles; ++t) {
    int tiled_col = t * kTileSize + threadIdx.x;
    int tiled_row = t * kTileSize + threadIdx.y;

    tile_a[threadIdx.y][threadIdx.x] =
        (row < m && tiled_col < k) ? a[row * k + tiled_col] : 0.0f;
    tile_b[threadIdx.y][threadIdx.x] =
        (tiled_row < k && col < n) ? b[tiled_row * n + col] : 0.0f;

    __syncthreads();

    #pragma unroll
    for (int i = 0; i < kTileSize; ++i) {
      sum += tile_a[threadIdx.y][i] * tile_b[i][threadIdx.x];
    }

    __syncthreads();
  }

  if (row < m && col < n) {
    c[row * n + col] = sum;
  }
}

__global__ void GemmTiledFusedKernel(const float* a, const float* b,
                                     const float* bias, float* c,
                                     int m, int n, int k,
                                     ActivationType act) {
  __shared__ float tile_a[kTileSize][kTileSize];
  __shared__ float tile_b[kTileSize][kTileSize];

  int row = blockIdx.y * kTileSize + threadIdx.y;
  int col = blockIdx.x * kTileSize + threadIdx.x;
  float sum = 0.0f;

  int num_tiles = (k + kTileSize - 1) / kTileSize;
  for (int t = 0; t < num_tiles; ++t) {
    int tiled_col = t * kTileSize + threadIdx.x;
    int tiled_row = t * kTileSize + threadIdx.y;

    tile_a[threadIdx.y][threadIdx.x] =
        (row < m && tiled_col < k) ? a[row * k + tiled_col] : 0.0f;
    tile_b[threadIdx.y][threadIdx.x] =
        (tiled_row < k && col < n) ? b[tiled_row * n + col] : 0.0f;

    __syncthreads();

    #pragma unroll
    for (int i = 0; i < kTileSize; ++i) {
      sum += tile_a[threadIdx.y][i] * tile_b[i][threadIdx.x];
    }

    __syncthreads();
  }

  if (row < m && col < n) {
    float val = sum + (bias != nullptr ? bias[col] : 0.0f);
    c[row * n + col] = ApplyActivation(val, act);
  }
}

__global__ void ApplyBiasActivationKernel(float* c, const float* bias,
                                          int m, int n, ActivationType act) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = m * n;
  if (idx < total) {
    int col = idx % n;
    float val = c[idx] + (bias != nullptr ? bias[col] : 0.0f);
    c[idx] = ApplyActivation(val, act);
  }
}

void LaunchGemmNaive(const float* d_a, const float* d_b, float* d_c,
                     int m, int n, int k) {
  dim3 block(kTileSize, kTileSize);
  dim3 grid((n + kTileSize - 1) / kTileSize, (m + kTileSize - 1) / kTileSize);
  GemmNaiveKernel<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
}

void LaunchGemmTiled(const float* d_a, const float* d_b, float* d_c,
                     int m, int n, int k) {
  dim3 block(kTileSize, kTileSize);
  dim3 grid((n + kTileSize - 1) / kTileSize, (m + kTileSize - 1) / kTileSize);
  GemmTiledKernel<<<grid, block>>>(d_a, d_b, d_c, m, n, k);
}

void LaunchGemmTiledFused(const float* d_a, const float* d_b,
                          const float* d_bias, float* d_c,
                          int m, int n, int k, ActivationType act) {
  dim3 block(kTileSize, kTileSize);
  dim3 grid((n + kTileSize - 1) / kTileSize, (m + kTileSize - 1) / kTileSize);
  GemmTiledFusedKernel<<<grid, block>>>(d_a, d_b, d_bias, d_c, m, n, k, act);
}

void LaunchCublasGemm(cublasHandle_t handle, const float* d_a,
                      const float* d_b, const float* d_bias, float* d_c,
                      int m, int n, int k, ActivationType act) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
              n, m, k, &alpha, d_b, n, d_a, k, &beta, d_c, n);

  if (act != ActivationType::kNone || d_bias != nullptr) {
    int total = m * n;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    ApplyBiasActivationKernel<<<blocks, threads>>>(d_c, d_bias, m, n, act);
  }
}

float ComputeMaxAbsError(const float* ref, const float* test, int size) {
  float max_err = 0.0f;
  for (int i = 0; i < size; ++i) {
    float err = std::fabs(ref[i] - test[i]);
    if (err > max_err) {
      max_err = err;
    }
  }
  return max_err;
}

std::string ActivationToString(ActivationType act) {
  switch (act) {
    case ActivationType::kReLU: return "relu";
    case ActivationType::kGELU: return "gelu";
    default: return "none";
  }
}

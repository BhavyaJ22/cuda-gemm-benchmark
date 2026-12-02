#include "gemm_kernels.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t err = call;                                                  \
    if (err != cudaSuccess) {                                                \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,       \
              cudaGetErrorString(err));                                      \
      exit(EXIT_FAILURE);                                                    \
    }                                                                        \
  } while (0)

struct Config {
  int m = 1024;
  int n = 1024;
  int k = 1024;
  int repeats = 10;
  bool sweep = false;
  ActivationType activation = ActivationType::kReLU;
  std::string csv_path = "results/benchmark_results.csv";
};

Config ParseArgs(int argc, char** argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "-m" && i + 1 < argc) {
      cfg.m = std::atoi(argv[++i]);
    } else if (arg == "-n" && i + 1 < argc) {
      cfg.n = std::atoi(argv[++i]);
    } else if (arg == "-k" && i + 1 < argc) {
      cfg.k = std::atoi(argv[++i]);
    } else if (arg == "-r" && i + 1 < argc) {
      cfg.repeats = std::atoi(argv[++i]);
    } else if (arg == "--sweep") {
      cfg.sweep = true;
    } else if (arg == "-a" && i + 1 < argc) {
      std::string act = argv[++i];
      if (act == "relu") cfg.activation = ActivationType::kReLU;
      else if (act == "gelu") cfg.activation = ActivationType::kGELU;
      else cfg.activation = ActivationType::kNone;
    } else if (arg == "-o" && i + 1 < argc) {
      cfg.csv_path = argv[++i];
    } else if (arg == "-h" || arg == "--help") {
      printf("Usage: %s [-m M] [-n N] [-k K] [-r REPEATS] [-a none|relu|gelu] [--sweep] [-o CSV_PATH]\n",
             argv[0]);
      exit(EXIT_SUCCESS);
    }
  }
  return cfg;
}

template <typename Func>
float TimeKernel(Func fn, int repeats) {
  // Warmup
  fn();
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < repeats; ++i) {
    fn();
  }
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));

  float total_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  return total_ms / repeats;
}

void RunBenchmarkForSize(int m, int n, int k, int repeats, ActivationType act,
                         cublasHandle_t handle,
                         std::vector<BenchmarkResult>& results) {
  size_t bytes_a = static_cast<size_t>(m) * k * sizeof(float);
  size_t bytes_b = static_cast<size_t>(k) * n * sizeof(float);
  size_t bytes_c = static_cast<size_t>(m) * n * sizeof(float);
  size_t bytes_bias = static_cast<size_t>(n) * sizeof(float);

  std::vector<float> h_a(m * k), h_b(k * n), h_bias(n);
  std::vector<float> h_ref(m * n), h_out(m * n);

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (float& v : h_a) v = dist(rng);
  for (float& v : h_b) v = dist(rng);
  for (float& v : h_bias) v = dist(rng);

  float *d_a, *d_b, *d_c, *d_bias;
  CUDA_CHECK(cudaMalloc(&d_a, bytes_a));
  CUDA_CHECK(cudaMalloc(&d_b, bytes_b));
  CUDA_CHECK(cudaMalloc(&d_c, bytes_c));
  CUDA_CHECK(cudaMalloc(&d_bias, bytes_bias));

  CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes_a, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes_b, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), bytes_bias, cudaMemcpyHostToDevice));

  double flops = 2.0 * static_cast<double>(m) * n * k;
  std::string act_str = ActivationToString(act);

  // 1. cuBLAS baseline (no activation) for verifying pure GEMM
  float cublas_plain_ms = TimeKernel([&]() {
    LaunchCublasGemm(handle, d_a, d_b, nullptr, d_c, m, n, k, ActivationType::kNone);
  }, repeats);
  CUDA_CHECK(cudaMemcpy(h_ref.data(), d_c, bytes_c, cudaMemcpyDeviceToHost));
  results.push_back({m, n, k, "cuBLAS_SGEMM", "none", cublas_plain_ms,
                     (flops / (cublas_plain_ms * 1e-3)) / 1e9, 0.0f});

  // 2. Naive GEMM
  float naive_ms = TimeKernel([&]() {
    LaunchGemmNaive(d_a, d_b, d_c, m, n, k);
  }, repeats);
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_c, bytes_c, cudaMemcpyDeviceToHost));
  float naive_err = ComputeMaxAbsError(h_ref.data(), h_out.data(), m * n);
  results.push_back({m, n, k, "Naive_GEMM", "none", naive_ms,
                     (flops / (naive_ms * 1e-3)) / 1e9, naive_err});

  // 3. Tiled Shared-Memory GEMM
  float tiled_ms = TimeKernel([&]() {
    LaunchGemmTiled(d_a, d_b, d_c, m, n, k);
  }, repeats);
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_c, bytes_c, cudaMemcpyDeviceToHost));
  float tiled_err = ComputeMaxAbsError(h_ref.data(), h_out.data(), m * n);
  results.push_back({m, n, k, "Tiled_GEMM", "none", tiled_ms,
                     (flops / (tiled_ms * 1e-3)) / 1e9, tiled_err});

  // 4. cuBLAS + separate Bias/Activation kernel
  float cublas_act_ms = TimeKernel([&]() {
    LaunchCublasGemm(handle, d_a, d_b, d_bias, d_c, m, n, k, act);
  }, repeats);
  CUDA_CHECK(cudaMemcpy(h_ref.data(), d_c, bytes_c, cudaMemcpyDeviceToHost));
  results.push_back({m, n, k, "cuBLAS_Plus_Act", act_str, cublas_act_ms,
                     (flops / (cublas_act_ms * 1e-3)) / 1e9, 0.0f});

  // 5. Fused Tiled GEMM + Bias + Activation
  float fused_ms = TimeKernel([&]() {
    LaunchGemmTiledFused(d_a, d_b, d_bias, d_c, m, n, k, act);
  }, repeats);
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_c, bytes_c, cudaMemcpyDeviceToHost));
  float fused_err = ComputeMaxAbsError(h_ref.data(), h_out.data(), m * n);
  results.push_back({m, n, k, "Tiled_Fused_GEMM", act_str, fused_ms,
                     (flops / (fused_ms * 1e-3)) / 1e9, fused_err});

  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_c));
  CUDA_CHECK(cudaFree(d_bias));
}

int main(int argc, char** argv) {
  Config cfg = ParseArgs(argc, argv);

  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("Running on GPU: %s (Compute Capability %d.%d)\n",
         prop.name, prop.major, prop.minor);

  cublasHandle_t handle;
  cublasCreate(&handle);

  std::vector<BenchmarkResult> results;
  if (cfg.sweep) {
    std::vector<int> sizes = {512, 1024, 2048, 4096};
    for (int s : sizes) {
      printf("Benchmarking %dx%dx%d (activation=%s, repeats=%d)...\n",
             s, s, s, ActivationToString(cfg.activation).c_str(), cfg.repeats);
      RunBenchmarkForSize(s, s, s, cfg.repeats, cfg.activation, handle, results);
    }
  } else {
    printf("Benchmarking %dx%dx%d (activation=%s, repeats=%d)...\n",
           cfg.m, cfg.n, cfg.k, ActivationToString(cfg.activation).c_str(),
           cfg.repeats);
    RunBenchmarkForSize(cfg.m, cfg.n, cfg.k, cfg.repeats, cfg.activation, handle,
                        results);
  }

  printf("\n%-6s %-18s %-6s %-10s %-10s %-12s\n",
         "Size", "Kernel", "Act", "Time(ms)", "GFLOPS", "MaxErr");
  printf("--------------------------------------------------------------------\n");

  std::ofstream csv(cfg.csv_path);
  csv << "M,N,K,Kernel,Activation,AvgTimeMs,GFLOPS,MaxAbsError\n";
  for (const auto& r : results) {
    printf("%-6d %-18s %-6s %-10.3f %-10.2f %-12.2e\n",
           r.m, r.kernel_name.c_str(), r.activation.c_str(),
           r.avg_time_ms, r.gflops, r.max_abs_error);
    csv << r.m << "," << r.n << "," << r.k << "," << r.kernel_name << ","
        << r.activation << "," << r.avg_time_ms << "," << r.gflops << ","
        << r.max_abs_error << "\n";
  }

  printf("\nResults saved to %s\n", cfg.csv_path.c_str());
  cublasDestroy(handle);
  return 0;
}
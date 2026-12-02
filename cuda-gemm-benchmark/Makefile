NVCC := nvcc
CXXFLAGS := -O3 --std=c++17 -Iinclude
LDFLAGS := -lcublas
TARGET := gemm_bench

all: $(TARGET)

$(TARGET): src/main.cu src/gemm_kernels.cu include/gemm_kernels.h
	$(NVCC) $(CXXFLAGS) src/main.cu src/gemm_kernels.cu -o $(TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGET)

.PHONY: all clean
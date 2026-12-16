NVCC ?= nvcc
CXX ?= g++
ARCH ?= sm_86
NVCCFLAGS := -O3 -std=c++20 -arch=$(ARCH) --use_fast_math -lineinfo -Xcompiler -pthread
CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -pthread
LDFLAGS_CUDA := -lcublas

.PHONY: all cuda cpu clean

all: cuda cpu

cuda: kyutai_turbo

cpu: kyutai_turbo_cpu

kyutai_turbo: main.cu engine.cuh kernels.cuh server.hpp safetensors.hpp tokenizer.hpp
	$(NVCC) $(NVCCFLAGS) main.cu -o kyutai_turbo $(LDFLAGS_CUDA)

kyutai_turbo_cpu: main_cpu.cpp engine_cpu.hpp server.hpp safetensors.hpp tokenizer.hpp
	$(CXX) $(CXXFLAGS) main_cpu.cpp -o kyutai_turbo_cpu

clean:
	rm -f kyutai_turbo kyutai_turbo_cpu

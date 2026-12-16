NVCC ?= nvcc
ARCH ?= sm_86
NVCCFLAGS := -O3 -std=c++20 -arch=$(ARCH) --use_fast_math -lineinfo -Xcompiler -pthread
LDFLAGS := -lcublas

all: kyutai_turbo

kyutai_turbo: main.cu engine.cuh kernels.cuh server.hpp safetensors.hpp tokenizer.hpp
	$(NVCC) $(NVCCFLAGS) main.cu -o kyutai_turbo $(LDFLAGS)

clean:
	rm -f kyutai_turbo

# Convenience targets. CMake is the real build.
BUILD ?= build
CMAKE_ARGS ?=
CUDA_HOME ?=
NVCC ?= $(if $(CUDA_HOME),$(CUDA_HOME)/bin/nvcc,nvcc)
CUDA_ARCH_FLAGS ?= -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_90,code=sm_90
CUDA_INC_FLAGS := $(if $(CUDA_HOME),-I$(CUDA_HOME)/include,)
CUDA_LIB_FLAGS := $(if $(CUDA_HOME),-L$(CUDA_HOME)/lib64 -Xlinker=-rpath -Xlinker=$(CUDA_HOME)/lib64,)

.PHONY: all kernels gpu install test clean

all: kernels

kernels:
	cmake -S . -B $(BUILD) $(CMAKE_ARGS)
	cmake --build $(BUILD) -j

gpu:
	mkdir -p bin
	$(NVCC) -O3 -std=c++17 $(CUDA_ARCH_FLAGS) $(CUDA_INC_FLAGS) $(CUDA_LIB_FLAGS) cpp/sw_fast_0p_gpu.cu -o bin/sw_fast_0p_gpu -lcublas -lcudart

install: kernels
	pip install -e ".[test]"

test:
	python -m pytest -q

clean:
	rm -rf $(BUILD) bin

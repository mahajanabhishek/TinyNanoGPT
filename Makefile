CXX ?= c++
CXXFLAGS ?= -O2
BUILD_DIR ?= build

HOST_OS := $(shell uname -s)
METAL ?= $(if $(filter Darwin,$(HOST_OS)),1,0)
ACCELERATE ?= $(if $(filter Darwin,$(HOST_OS)),1,0)
OPENMP ?= 0

ifeq ($(METAL),1)
ifneq ($(HOST_OS),Darwin)
$(error METAL=1 requires macOS)
endif
BACKEND_FLAGS += -DTINYNANOGPT_USE_METAL -fobjc-arc
BACKEND_LIBS += -framework Foundation -framework Metal -framework MetalPerformanceShaders
BACKEND_SOURCES += metal_backend.mm
endif

ifeq ($(ACCELERATE),1)
ifneq ($(HOST_OS),Darwin)
$(error ACCELERATE=1 requires macOS)
endif
BACKEND_FLAGS += -DTINYNANOGPT_USE_ACCELERATE -DACCELERATE_NEW_LAPACK
BACKEND_LIBS += -framework Accelerate
endif

ifeq ($(OPENMP),1)
ifeq ($(HOST_OS),Darwin)
OPENMP_FLAGS ?= -Xpreprocessor -fopenmp
OPENMP_LIBS ?= -lomp
else
OPENMP_FLAGS ?= -fopenmp
OPENMP_LIBS ?= -fopenmp
endif
BACKEND_FLAGS += $(OPENMP_FLAGS)
BACKEND_LIBS += $(OPENMP_LIBS)
endif

.PHONY: all
all: $(BUILD_DIR)/train $(BUILD_DIR)/generate

# Use the LibTorch libraries shipped with the active CUDA PyTorch installation.
PYTHON ?= python3
TORCH_DIR = $(shell $(PYTHON) -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')
TORCH_ABI = $(shell $(PYTHON) -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')
.PHONY: cuda-train cuda-generate
cuda-train: $(BUILD_DIR)/cuda/train
cuda-generate: $(BUILD_DIR)/cuda/generate

$(BUILD_DIR)/cuda/%: %.cpp cuda_training.h cuda_precision.h model.h matrix_backend.h Makefile
	mkdir -p $(@D)
	$(CXX) -std=c++20 -O2 -DTINYNANOGPT_CUDA -D_GLIBCXX_USE_CXX11_ABI=$(TORCH_ABI) \
	  -isystem "$(TORCH_DIR)/include" -isystem "$(TORCH_DIR)/include/torch/csrc/api/include" \
	  $< -L"$(TORCH_DIR)/lib" -Wl,-rpath,"$(TORCH_DIR)/lib" -Wl,--no-as-needed \
	  -ltorch_cuda -ltorch_cpu -ltorch -lc10 -ldl -o $@

$(BUILD_DIR)/%: %.cpp model.h matrix_backend.h $(BACKEND_SOURCES) Makefile | $(BUILD_DIR)
	$(CXX) -std=c++17 $(CPPFLAGS) $(CXXFLAGS) $(BACKEND_FLAGS) $< $(BACKEND_SOURCES) $(LDFLAGS) $(BACKEND_LIBS) $(LDLIBS) -o $@

$(BUILD_DIR):
	mkdir -p $@

ifeq ($(HOST_OS),Darwin)
.PHONY: metal-benchmark
metal-benchmark: $(BUILD_DIR)/metal-train-bench

$(BUILD_DIR)/metal-train-bench: benchmarks/metal_train_bench.mm model.h matrix_backend.h Makefile | $(BUILD_DIR)
	$(CXX) -std=c++17 $(CPPFLAGS) $(CXXFLAGS) -fobjc-arc -I. $< $(LDFLAGS) \
	  -framework Foundation -framework Metal -framework MetalPerformanceShaders \
	  -framework MetalPerformanceShadersGraph $(LDLIBS) -o $@
endif

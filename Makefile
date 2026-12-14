# qengine build. On a DGX Spark:
#   make image          Docker image (reproducible, pinned): what production runs
#   make                native binary ./qengine (NCCL fetched from NVIDIA's pinned wheel into .nccl/)
#   make NCCL_DIR=DIR   native binary against an NCCL already on the machine: DIR holds nccl.h and
#                       libnccl.so, either directly or under DIR/include and DIR/lib
#   make clean
# The compile line is the one the measured binaries were built with:
#   nvcc -O3 -std=c++17 -arch=sm_121a --extended-lambda -I<nccl> -L<nccl> -lnccl -libverbs -o qengine engine.cu
# Needs the libibverbs headers (Ubuntu: libibverbs-dev): src/rdma.cuh is always compiled in.
# QE_BUILD_ID (a hash of the sources) is compiled in: the two ranks compare it at start-up, so both
# nodes must build the same sources (src/handshake.cuh).
NVCC     ?= /usr/local/cuda/bin/nvcc
ARCH     ?= sm_121a
NCCL_VER ?= 2.31.2
IMAGE    ?= qengine:latest
SRC       = $(sort $(wildcard src/*.cu src/*.cuh src/*.hpp))
BUILD_ID := src-$(shell cat $(SRC) | sha256sum | cut -c1-16)

ifdef NCCL_DIR
  NCCL_INC ?= $(if $(wildcard $(NCCL_DIR)/include/nccl.h),$(NCCL_DIR)/include,$(NCCL_DIR))
  NCCL_LIB ?= $(if $(wildcard $(NCCL_DIR)/lib/libnccl.so*),$(NCCL_DIR)/lib,$(NCCL_DIR))
  NCCL_DEP  =
else
  NCCL      = .nccl/nvidia/nccl
  NCCL_INC ?= $(NCCL)/include
  NCCL_LIB ?= $(NCCL)/lib
  NCCL_DEP  = $(NCCL)/lib/libnccl.so
endif

qengine: $(SRC) $(NCCL_DEP)
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) --extended-lambda -I$(NCCL_INC) -L$(NCCL_LIB) -lnccl -libverbs \
	    -DQE_BUILD_ID='"$(BUILD_ID)"' -Xlinker -rpath=$(abspath $(NCCL_LIB)) -o $@ src/engine.cu

.nccl/nvidia/nccl/lib/libnccl.so:
	python3 -m pip install --quiet --no-deps --target .nccl nvidia-nccl-cu13==$(NCCL_VER)
	ln -sf libnccl.so.2 $@

image:
	docker build -t $(IMAGE) .

clean:
	rm -rf qengine .nccl

.PHONY: image clean

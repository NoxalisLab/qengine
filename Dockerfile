# qengine: Qwen4-35B-A3B BF16 inference engine for NVIDIA DGX Spark (GB10, sm_121a), one or two nodes.
# Every dependency is pinned; the image holds no model weights (mount the checkpoint at run time).
#
# Two images can be built from this file, on a Spark (aarch64):
#
#   docker build -t qengine:latest .                             (default target: "image-built")
#     The binary is compiled in the build stage, from src/, with the pinned CUDA and NCCL. Self-contained:
#     this is what deploy/compose.yml runs. Build it on both nodes from the same sources (the ranks
#     compare a hash of the sources at start-up).
#
#   docker build --target host-built -t qengine:dev .
#     The same run-time image without a binary and without NCCL: both are mounted at run time from the
#     host, where the binary was built with `make NCCL_DIR=...` (or the nvcc line in the Makefile):
#       docker run ... -v /path/to/build:/se:ro -e QE_ENGINE=/se/qengine -e LD_LIBRARY_PATH=/se/nccl \
#                  qengine:dev server
#     Put data/mtp_hot64.txt in /path/to/build/data/ (the engine reads it next to its binary; package/install.sh
#     does this). For development: a new binary needs no image build. The host-built binary needs glibc and
#     libstdc++ no newer than this image's (Ubuntu 24.04, as DGX OS 7).
#
# How the measurements of 2026-12-13 were run: image qengine:dev, built on 2026-12-10 from this file as it
# was then (single target, equivalent to "image-built"), with the binary under test, the host's NCCL
# directory and the server file mounted over the image's own as in the second command. The binary those
# runs measured was therefore host-built, not the one inside the image.

ARG CUDA_VERSION=13.0.1
ARG UBUNTU=ubuntu24.04

# ---- build stage: compiles the engine ---------------------------------------------------------
FROM nvcr.io/nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU} AS build
# libibverbs-dev: src/rdma.cuh (direct RDMA exchange between the two ranks) is always compiled in
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip libibverbs-dev && rm -rf /var/lib/apt/lists/*
# NCCL from NVIDIA's wheel (same library the reference vLLM image ships)
RUN pip install --no-cache-dir --break-system-packages --target /opt/nccl nvidia-nccl-cu13==2.31.2
ENV NCCL=/opt/nccl/nvidia/nccl
COPY src /src
WORKDIR /src
# Same compile line as the Makefile and as the measured binaries. QE_BUILD_ID: hash of the sources,
# compared between the ranks at start-up (both nodes must build the same sources).
RUN ln -sf libnccl.so.2 $NCCL/lib/libnccl.so && \
    ID=src-$(cat $(LC_ALL=C ls *.cu *.cuh *.hpp) | sha256sum | cut -c1-16) && \
    nvcc -O3 -std=c++17 -arch=sm_121a --extended-lambda -I$NCCL/include -L$NCCL/lib -lnccl -libverbs \
         -DQE_BUILD_ID="\"$ID\"" -Xlinker -rpath=/opt/qengine/lib -o /qengine engine.cu

# ---- run-time base: everything but the binary and NCCL -----------------------------------------
FROM nvcr.io/nvidia/cuda:${CUDA_VERSION}-runtime-${UBUNTU} AS runtime
# libibverbs1 + ibverbs-providers: run-time side of the RDMA exchange (and of NCCL's own RoCE transport)
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv libibverbs1 ibverbs-providers librdmacm1 curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*
COPY server/requirements.txt /opt/qengine/requirements.txt
RUN python3 -m venv /opt/qengine/venv && \
    /opt/qengine/venv/bin/pip install --no-cache-dir -r /opt/qengine/requirements.txt
COPY server/qengine_server.py /opt/qengine/qengine_server.py
# --chmod: the file may have lost its execute bit in a checkout or an archive made on another system
COPY --chmod=755 deploy/entrypoint.sh /opt/qengine/entrypoint.sh
ENV PATH=/opt/qengine:/opt/qengine/venv/bin:$PATH \
    LD_LIBRARY_PATH=/opt/qengine/lib \
    QE_ENGINE=/opt/qengine/qengine \
    PYTHONUNBUFFERED=1
HEALTHCHECK --interval=30s --timeout=5s --start-period=900s CMD /opt/qengine/entrypoint.sh health
ENTRYPOINT ["/opt/qengine/entrypoint.sh"]
CMD ["server"]

# ---- host-built: binary and NCCL mounted from the host (see the top of this file) -------------
FROM runtime AS host-built

# ---- image-built (default): binary and NCCL from the build stage ------------------------------
FROM runtime AS image-built
COPY --from=build /opt/nccl/nvidia/nccl/lib/libnccl.so.2 /opt/qengine/lib/libnccl.so.2
COPY --from=build /qengine /opt/qengine/qengine
# the draft head's hot vocabulary, read next to the binary (QE_MTP_HOT)
COPY data/mtp_hot64.txt /opt/qengine/data/mtp_hot64.txt

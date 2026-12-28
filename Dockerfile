# Runtime image, for a machine without an NVIDIA graphics card:
#   docker build --target runtime -t moment-miner .
# With one, also as a Vast.ai instance image: add --build-arg BASE=cuda
ARG BASE=cpu

# Both bases are Ubuntu 24.04 with the same PyTorch, because the Ubuntu release
# brings the ffmpeg, and an index is only comparable with one ffmpeg and PyTorch.
FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09 AS cpu
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3-pip python-is-python3 \
    && rm -rf /var/lib/apt/lists/*
COPY constraints.txt /tmp/
# Named with their build, because PyPI's own torch brings the CUDA libraries.
RUN pip install --no-cache-dir --break-system-packages -c /tmp/constraints.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    torch==2.14.1+cpu torchvision==0.29.1+cpu

FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime@sha256:1262abc856a428933c0477b4be87079173a0b087b7691c47fcb396b7b5775c56 AS cuda

FROM $BASE AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Both bases keep torch in the system Python, which pip leaves alone unless
# told otherwise.
ENV PIP_BREAK_SYSTEM_PACKAGES=1

WORKDIR /app
COPY pyproject.toml constraints.txt ./
COPY moment_miner ./moment_miner
RUN pip install --no-cache-dir -c constraints.txt -e ".[asr,caption,rank,siglip,smartcut]"

# Mount archive at /videos (read-only) and a persistent volume at /data.
ENTRYPOINT ["mm", "--data-dir", "/data"]
CMD ["--help"]

# Dev/test image (default build target):  docker build -t moment-miner:dev .
FROM runtime AS dev
COPY tests ./tests
COPY data-folder.sh ./
RUN pip install --no-cache-dir -c constraints.txt -e ".[asr,caption,rank,siglip,smartcut,dev]"
ENTRYPOINT []
CMD ["pytest", "-v"]

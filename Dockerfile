# Runtime image: works locally (docker run --gpus all) and as a Vast.ai
# instance image. Build with:  docker build --target runtime -t moment-miner .
FROM pytorch/pytorch:2.14.1-cuda12.6-cudnn9-runtime@sha256:1262abc856a428933c0477b4be87079173a0b087b7691c47fcb396b7b5775c56 AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg git \
    && rm -rf /var/lib/apt/lists/*

# The base image keeps torch in the system Python, which pip leaves alone
# unless told otherwise.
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
RUN pip install --no-cache-dir -c constraints.txt -e ".[asr,caption,rank,siglip,smartcut,dev]"
ENTRYPOINT []
CMD ["pytest", "-v"]

# Installing without `make`

On a Windows computer, follow [Moment Miner on Windows](windows.md) instead.

## Docker

```bash
docker build --target runtime -t moment-miner .
docker run --rm -v /path/to/archive:/videos:ro -v mm_data:/data -v mm_cache:/root/.cache moment-miner index /videos
docker run --rm -v /path/to/archive:/videos:ro -v mm_data:/data -v mm_cache:/root/.cache moment-miner search "kong vault"
```

With an NVIDIA graphics card, add `--build-arg BASE=cuda` to `docker build` and `--gpus all` to `docker run`. The image then takes 13.6 GB instead of 3.5 GB. `mm_cache` keeps the models between runs. The projects of a search stay inside the volume `mm_data`; to open them in LosslessCut, use `make`.

`make` does the same and keeps the index in `~/.mm_data` and the model weights in `~/.cache/moment-miner`, as files that you own. `DATA` and `CACHE` name other absolute paths, for example on the drive that holds the footage.

## A rented GPU (Vast.ai)

Build the image with `--build-arg BASE=cuda`, push it to a registry and use it as the instance image. Or start from a `pytorch/pytorch` template with this on-start script. Its first line is for newer templates, which keep Python packages in the system Python.

```bash
export PIP_BREAK_SYSTEM_PACKAGES=1
apt-get update && apt-get install -y ffmpeg
git clone <repo-url> /app && pip install -e "/app[asr,caption,rank,siglip,smartcut]"
```

The GPU is found by itself.

## A Python environment

It needs `ffmpeg` and `ffprobe` on the machine, version 6.1, the one the image has, or newer.

The `torch` line is for a machine without a GPU.

```bash
python -m venv venv && . venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
pytest
```

| Extra in `pyproject.toml` | For |
|---|---|
| `siglip` | indexing and search |
| `gemma` | the same with `--backend gemma`, on a graphics card |
| `asr` | speech recognition |
| `caption` | `mm caption`, `mm process` and `mm mark` |
| `smartcut` | cuts on the exact frame |
| `rank` | `mm probe --ranker laya` |
| `dev` | the tests |

## Updating the image's versions

The image installs exact versions: the two base images are named by their digest in the `Dockerfile`, PyTorch by its version there, every other Python package in `constraints.txt`. `ffmpeg` comes from the base image's Ubuntu release.

To update one package, write its new version into `constraints.txt` and build. To change PyTorch or the base images, change both bases to the same PyTorch and Ubuntu versions, empty `constraints.txt`, build, and write the new list:

```bash
make dev-image
docker run --rm moment-miner:dev pip list --format=freeze --exclude moment-miner --exclude torch --exclude torchvision | sort -f > constraints.txt
```

`pip` keeps every version the base image already has, so a newer one, as for Pillow, is written in by hand and the image built again.

`torch`, `transformers`, `pillow` and `ffmpeg` compute the embeddings, so an update can make a new index differ from an old one. `make test` does not show that, nor does `make eval`, which embeds only the queries. Index a few videos, one of them filmed upright, with the old and the new image into two data folders and compare the vectors.

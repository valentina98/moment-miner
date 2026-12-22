# Installing without `make`

## Docker

```bash
docker build --target runtime -t moment-miner .
docker run --rm --gpus all -v /path/to/archive:/videos:ro -v mm_data:/data -v mm_cache:/root/.cache moment-miner index /videos
docker run --rm --gpus all -v /path/to/archive:/videos:ro -v mm_data:/data -v mm_cache:/root/.cache moment-miner search "kong vault"
```

Leave out `--gpus all` on a machine without a GPU. `mm_cache` keeps the models between runs.

`make` does the same and keeps the index in `~/.mm_data` and the model weights in `~/.cache/moment-miner`, as files that you own. `DATA` and `CACHE` name other absolute paths, for example on the drive that holds the footage.

## A rented GPU (Vast.ai)

Push the image to a registry and use it as the instance image. Or start from a `pytorch/pytorch` template with this on-start script:

```bash
export PIP_BREAK_SYSTEM_PACKAGES=1   # newer templates keep Python packages in the system Python
apt-get update && apt-get install -y ffmpeg
git clone <repo-url> /app && pip install -e "/app[asr,caption,rank,siglip,smartcut]"
```

The GPU is found by itself.

## A Python environment

It needs `ffmpeg` and `ffprobe` on the machine.

```bash
python -m venv venv && . venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # without a GPU
pip install -r requirements-dev.txt
pytest
```

| Extra in `pyproject.toml` | For |
|---|---|
| `siglip` | indexing and search |
| `asr` | speech recognition |
| `caption` | `mm caption` and `mm mark` |
| `smartcut` | cuts on the exact frame |
| `rank` | `mm probe --ranker laya` |
| `dev` | the tests |

## Updating the image's versions

The image installs exact versions: the base image is named by its digest in the `Dockerfile`, every Python package by its version in `constraints.txt`. `ffmpeg` comes from the base image's Ubuntu release.

To update one package, write its new version into `constraints.txt` and build. To change the base image, change it in the `Dockerfile`, empty `constraints.txt`, build, and write the new list:

```bash
make dev-image
docker run --rm moment-miner:dev pip list --format=freeze --exclude moment-miner | sort -f > constraints.txt
```

`pip` keeps every version the base image already has, so a newer one, as for Pillow, is written in by hand and the image built again.

`torch`, `transformers`, `pillow` and `ffmpeg` compute the embeddings, so an update can make a new index differ from an old one. `make test` does not show that, nor does `make eval`, which embeds only the queries. Index a few videos, one of them filmed upright, with the old and the new image into two data folders and compare the vectors.

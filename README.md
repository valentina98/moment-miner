# Moment Miner

Search any large video archive with natural language, get back exact ranked timestamps, and export the moments as lossless clips. No AI-edited output — the source files are never re-encoded.

Nothing in the tool is specific to one kind of footage. The worked examples below search a parkour archive, because that is what it was built and measured against; sports, events, talks, travel and family archives work the same way, and `mm annotate` ships label templates for several of them. Read "kong vault" throughout as "whatever you would type".

## Quickstart

Everything runs in Docker — no local Python or ffmpeg needed (only Docker and make):

```bash
make test                    # build the image + run the test suite
make index VIDEOS=footage/src  # index a folder (first run downloads models
                             #   into ~/.cache/moment-miner, ~4 GB)
make search Q="kong vault" OUT=clips  # ranked hits + one LosslessCut project
                             #   per video in clips/
make cut PROJECT=clips/<video>-kong-vault.llc  # its segments as lossless clips
make shell                   # bash inside the container, mm on PATH
```

The `mm` CLI itself — inside `make shell`, on a GPU box, or any machine with the package and ffmpeg installed (`pip install -e ".[asr,caption,rank,siglip,smartcut]"`):

```
$ mm index /archive/parkour
$ mm search "athlete performs a kong vault"
/archive/parkour/video_001.mp4
  00:12:15 - 00:12:28  (score 0.0312)
project: ~/.mm_data/cuts/athlete-performs-a-kong-vault_<timestamp>/video_001-athlete-performs-a-kong-vault.llc
$ mm cut ~/.mm_data/cuts/athlete-performs-a-kong-vault_<timestamp>/video_001-athlete-performs-a-kong-vault.llc
                                 # every segment as a lossless clip, best match
                                 # first: 01_video_001-00.12.15.000-00.12.28.000.mp4
                                 # in ~/.mm_data/cuts/video_001-athlete-performs-a-kong-vault_<timestamp>/
```

`mm search` cuts nothing. It prints the hits, each widened by `--pad` (1 s), and writes one LosslessCut project per video with those hits as segments. Open a project in LosslessCut to check or move the cuts, then cut it there or with `mm cut`, which cuts exactly what the project says and adds no margin. `mm cut` takes a project LosslessCut saved too. A `.llc` project names its video by a path relative to the project file, which is how LosslessCut resolves it, so open it where it was written.

## Commands

| Command | Purpose |
|---|---|
| `mm index FOLDER` | scan recursively, index new, changed and previously failed videos under FOLDER and any whose segment geometry changed, drop videos no longer on disk from every model's index (unless all of them are, which looks like an unplugged drive) and leave out those matching `--skip` and, for this run, those longer than `--max-duration SECONDS`; other folders are only reported, never touched; prints an ETA first and a progress bar over segments while it runs; never captions (`--skip`, `--max-duration`, `--reindex`, `--no-asr`, `--backend`, `--no-estimate`) |
| `mm calibrate VIDEO` | measure this machine's index speed on the first 24 s of VIDEO, for the ETA; `mm index` runs it by itself the first time. On a 4K 50 fps CPU box it reads 8–15% above the full-run rate, so the ETA errs long |
| `mm search QUERY` | ranked timestamps, each widened by `--pad`, with the searchable text (caption, and speech when transcribed) of every segment a hit merged, best text match first, and one LosslessCut project per video; cuts nothing (`-k`, `-o`, `--pad`, `--json`, `--static`/`--moving`, `--static-max`) |
| `mm cut PROJECT.llc…` | every segment of each project as a lossless clip, exactly as the project says, from `mm search` or saved in LosslessCut; a failed or taken clip does not stop the rest (`-o`, `--no-smart`, `--re-encode` with `--size`, `--codec`, `--crf`, `--fps`, `--no-audio`) |
| `mm locate -q Q -v VIDEO` | where inside one video the action is (`--labels`/`--videos` to sweep a CSV, `--fps`, `--locator`, `--duration`, `-k`, `-o`) |
| `mm annotate FOLDER` | interactive ground-truth labeling (`--template`) |
| `mm eval` | recall@k + MRR against hand labels (`--labels`, default `<data-dir>/labels.csv`) |
| `mm caption FOLDER` | caption already-indexed segments under FOLDER, or of the one video it names, without re-embedding; spends, as `mm mark` does (`--model`, `--caption-set`, `--allow-paid --paid-budget-usd`, `--stills-per-second`, `--force`, `--only-marked`) |
| `mm mark FOLDER` | mark which indexed segments under FOLDER, or of one video, are worth captioning, one request per video, so `mm caption --only-marked` leaves the rest out; optional (`--model`, `--allow-paid --paid-budget-usd`, `--force`) |
| `mm caption-compare SET SET…` | several caption sets from the cache as one blind judging page (`-o`, `--frames-dir`) |
| `mm caption-export [SET]` | one caption set as `SET.csv`, for use outside the tool (`-o`) |
| `mm serve` | resident HTTP search daemon (`/search`, `/health`) |
| `mm status` | index statistics and the caption sets in the cache (`--errors` lists failed files, and those that break off part-way with the time from which they cannot be read) |
| `mm prune [FOLDER]` | remove indexed videos whose file is gone, after asking, including a folder `mm index` keeps because every video in it is missing; every model's rows go, captions stay in the cache; indexes nothing, deletes no file (`--yes`) |
| `mm help [COMMAND]` | this list / per-command help (also `--version`) |

All commands take `--data-dir` (default `~/.mm_data`) before the subcommand.

### Profiles

A profile holds the defaults of each command's options for one kind of footage, so a parkour archive and a wedding archive need no retyped flags. Every command but `help` takes `--profile NAME`: it reads `<data-dir>/profiles/NAME.yaml`, or a shipped profile of that name (today `parkour`), or a `.yaml` path. An option typed on the command line still wins; without `--profile` the built-in defaults apply. One section per command, its keys the long option names `mm <command> --help` shows, without the dashes:

```yaml
index:
  stride: 4.0
caption:
  model: claude-haiku-5-5
  caption-prompt: parkour
annotate:
  template: parkour
```

A profile also widens what a search matches. `mm search "kong vault"` matches the words in the caption parts every video has; `mm search "kong vault" --profile parkour` also matches them in the parts that profile's caption prompt adds (parkour's move names). `--profile parkour,wedding` adds both profiles' parts, `--profile all` every profile's; several profiles set no option, because two profiles' defaults can disagree. So a profile's own parts never change a search without `--profile`. Footage captioned with a profile still lacks any part its prompt does not ask: `parkour` does not ask `things`, which the default prompt does. `mm eval` and `mm serve` take the same.

A misspelt command or option stops the command and lists the valid names. In Docker, `make <target> PROFILE=parkour` passes it to any target; `CAPTION_MODEL`, `CAPTION_PROMPT` and `TEMPLATE` are passed only when set, so they never hide what the profile says. API keys never go into a profile.

### What it writes, and where

The tool never changes or replaces a footage file, and every `make` target mounts the footage `:ro`. Everything it writes goes to the data folder or to a folder you name, which may be a footage folder, its subfolder or a sibling:

| What | Where | Override |
|---|---|---|
| the index (`manifest.db`, `lance/`) and the measured speed (`calibration.json`) | data folder | — |
| caption cache, every caption set | `<data>/captions.db` | `--caption-set` names a set inside it |
| an exported caption set | `<data>/cuts/caption-export_<timestamp>/<set>.csv` | `-o` |
| labels from `mm annotate` | `<data>/labels.csv` | `--labels` |
| `.llc` projects from `mm search`, `<video>-<query>.llc` | `<data>/cuts/<query>_<timestamp>/` | `-o`, `OUT=` |
| clips from `mm cut`, `<rank>_<video>-<from>-<to><ext>` | `<data>/cuts/<project>_<timestamp>/` | `-o`, `OUT=` |
| the `mm caption-compare` page and its key | `<data>/cuts/caption-compare_<timestamp>/` | `-o` |
| the `mm locate` page | only with `-o` | — |

Clip names follow LosslessCut's default, `<video>-<from>-<to><ext>` with the exact cut times, and a segment ranked by `mm search` gets its rank in front, so a folder sorts best match first (`02_2M4A8050-00.01.12.345-00.01.20.678.MP4`). An existing file is never replaced: a clip, `.llc` or page whose name is taken is skipped, and the run ends listing what it skipped, with exit code 1. `mm index` never indexes a clip the tool exported, wherever it sits. Anything else is left out with `--skip PATTERN`, repeatable, written as in `.gitignore` and matched against the path under FOLDER: `edited/` for a folder of copies, `2M4A7515.MP4` for one clip, and `*-??.??.??.*-??.??.??.*` plus `*-merged-[0-9]*` for LosslessCut's exports in its default timecode format, which hold the same moments as their source and would return each moment twice. A video already indexed that matches is removed from the index; its captions stay cached. The run prints how many it skipped per folder. `--max-duration SECONDS` leaves out longer videos for one run, so a few long takes do not hold up a folder of short clips: they stay pending and a run without the limit indexes them, and a video already indexed stays in the index, as it was. With `--reindex`, or after a change of file or segment length, a long video is redone by that later run and is searched as last indexed until then. A clip is written as `.partial-<name>` and renamed when complete, so a stopped or failed cut leaves no truncated clip; a `.partial-` file that a crash left behind is never indexed and can be deleted. A video whose file breaks off part-way is indexed up to the break. The end of `mm index` and `mm status` count such videos as partly unreadable, and one is read again only when its file changes or with `--reindex`. This works for files that record how long the picture is, as MP4, MOV and MKV do; a cut-off AVI, FLV, MPG, TS or WMV file is not noticed. A loss of less than a second at the very end can go unnoticed, or of a few seconds with a much longer `--window`. The data folder may sit on any drive, footage folders included. Deleting the index costs a re-index; deleting `captions.db` costs the captions again. Model weights are downloaded by their libraries into `~/.cache`, outside the tool's control.

Every write passes one check, `moment_miner/guard.py`. It refuses to replace an existing video, and a path outside the data folder and the outputs named to the command. A refused write stops the command and names the path.

**Static vs moving is a filter, not a search term.** Nobody types "the camera moves", so it never enters the caption text — each segment carries a motion value instead, and `mm search "..." --static` or `--moving` narrows a result set by it. The value is the fraction of pixels that change between frames, 0.0 to 1.0, which is a proxy: it reads a whip-pan and a close-up filling the frame alike. Segments with no motion value drop out of a filtered search rather than being guessed at. The measurement is in `moment_miner/motion.py`.

**The measurement is stored; the judgement is not.** Motion is a column on each segment's row in `segments_<backend>`, so `--static` and `--moving` filter inside LanceDB's hybrid query, before the vector and full-text rankings are cut to their top 50. It is a property of the decoded frames, not of the embedding, so each backend's table holds its own copy — the price of filtering in the query. The static/moving cut is applied at search time via `--static-max` (default 0.35), so retuning it costs nothing; it used to be baked in at index time, which made retuning cost a full re-index. The default separates cut clips from raw camera clips cleanly on the reference footage, but it was calibrated on one shooter's material — a good default, not a constant.

## Architecture: two-tier "index cheap, verify smart"

```
folder scan ─► SQLite manifest (size/mtime/partial-hash → incremental, resumable;
  records the window/stride/raster/backend each video was indexed under, so
  changing any of them re-indexes it without --reindex; scoped to the folder
  given, and a deleted video's rows are dropped unless the whole folder is gone)
  ├─ ffprobe metadata
  ├─ ASR: faster-whisper → transcript with a time per phrase
  ├─ TIER 1: embeddings per 8s overlapping window ─► LanceDB (vector + FTS)
  ├─ TIER 1.5: mm locate re-scores one shortlisted video frame by frame and
  │    picks the region to cut — same embedding, no re-index, resolution
  │    chosen per query rather than baked into the segment geometry
  └─ TIER 2 (planned): Qwen3-VL verifies/reranks top candidates only,
       writes descriptions + confidence

query (text | example clip) ─► ANN + BM25 ─► reciprocal-rank fusion
  ─► overlap merge ─► ranked (video, t0, t1, snippet)

  ─► one LosslessCut project per video, hits widened by --pad

mm cut PROJECT.llc ─► smartcut: frame-accurate at both ends, only the boundary GOPs
  recoded, interior passed through bit-identically · --no-smart falls back
  to ffmpeg -c copy snapped to a keyframe (may start one GOP early)
```

Transcripts are filtered: Whisper segments with `no_speech_prob` of 0.66 or more, or `avg_logprob` of -1.0 or less, are dropped (`moment_miner/asr.py`), because Whisper invents captions over music. Change the thresholds only with an `mm eval` run to compare.

Embedding backends are pluggable (`moment_miner/embeddings/`):

| Backend  | What                                          | Use                                  |
|----------|-----------------------------------------------|--------------------------------------|
| `siglip` | SigLIP2 frame embeddings, mean-pooled per segment | CPU/GPU baseline, zero-shot       |
| `mock`   | deterministic hash vectors                    | tests                                |
| planned  | Meta PE-AV / InternVideo2 (native video+audio)| motion-defined actions (flips, vaults)|

## Lossless export: smart cut by default

A stream copy can only begin on a keyframe, so cutting by copy alone snaps the start backwards and opens with up to one GOP of footage nobody asked for — 0.48 s on the Canon 4K sources here.

`mm cut` therefore uses [smartcut](https://github.com/skeskinen/smartcut) (MIT) by default: it recodes only the GOPs at each boundary and passes everything between them through untouched. Measured on `footage/src/canon_50fps/2M4A2436.MP4`, asking for `1.2` to `3.0` (1.80 s):

| | start | clip duration | interior |
|---|---|---|---|
| default (smart) | **1.200 s exact** | 1.808 s | decodes bit-identically to source |
| `--no-smart` | 1.000 s | 2.122 s | whole clip byte-identical |
| `--re-encode` | **1.200 s exact** | 1.808 s | whole clip encoded again |

Boundary GOPs are recoded at `NEAR_LOSSLESS` (CRF 3). Verify start accuracy by pixel alignment on the copied interior, never by duration alone — a clip can be several frames out and still have a plausible duration, which is exactly how an earlier hand-rolled version passed its own tests while cutting four frames early.

**The end is recoded too, because a copy cannot stop on an exact frame.** The Canon sources are IBBP: each P-frame is decoded before the two B-frames shown just ahead of it, and those B-frames need it. ffmpeg's stream copy, which LosslessCut also uses, keeps every packet decoded before the cut, so it always carries one P-frame that is shown after it. Measured frame by frame against the sources on 42 clips exported by LosslessCut in keyframe mode (`footage/cuts/`): all 42 end on one frame from past the cut, and in 23 of them the clip jumps 1 or 2 frames to reach it; 40 also start early, by up to 22 frames (0.44 s). Recoding the last partial GOP is what lets smartcut end on the requested frame. Today it ends one frame short instead: issue #42.

`--no-smart` remains available and is the faster, fully byte-identical path when a keyframe-aligned start is good enough.

**Dependency note:** smartcut is an optional extra (`pip install -e ".[smartcut]"`, pinned to `1.7`). The package was deprecated in February 2026 but is MIT, pure Python, and depends on PyAV, numpy and tqdm; if a future PyAV breaks it, vendoring the five modules used here (1,836 lines) is the escape hatch. Core `mm index` / `mm search` never pull it in.

## Changing the clip: `--re-encode`

`--re-encode` is for a clip that has to change: a smaller frame (`--size 1920x1080`), another codec (`--codec h264` for phones and the web, `h265` smaller, `prores` for editing, written as `.mov`), a frame rate (`--fps`), or no sound (`--no-audio`). Each setting left out keeps the source's own; the bitrate too, unless `--crf` sets a constant quality instead (lower is better and bigger, 18 looks lossless). Timecode and creation time are kept, the timecode moved on to the clip's first frame. On the 1.2–3.0 s cut above it gives 90 frames, the first and last equal to source frames 60 and 149, at 1.2× the source's bitrate. It is slow: those 1.8 s of 4K took 40 s on a laptop CPU.

## Finding the cut: `mm locate`

Search ranks whole segments. It says *which* eight seconds are worth looking at, never where inside them the action starts. `mm locate` answers the second question by scoring one video frame by frame against the query and picking the region worth cutting:

```bash
mm locate -q "kong vault over an obstacle" -v footage/src/2M4A2407.MP4 --fps 5
mm locate --labels footage/labels.csv --videos footage/src -o curves.html
```

It needs no re-index and no finer segmentation. The per-frame vectors already exist — `embed_segment` is the mean of `embed_frames`, and the mean is the only reason they were unreachable. Resolution is a `--fps` knob set per query rather than a segment geometry baked into the index, which is the point: halving the stride would double index size and embedding time for every video, forever, to buy resolution you need on the handful of clips you are actually cutting.

**Region finders are interchangeable** (`moment_miner/locate.py`), because extent is content-dependent — one pull-up or ten, three corks or fifteen:

| `--locator` | What it does |
|---|---|
| `maxsub` (default) | longest contiguous run beating the clip's own baseline; length comes from the curve, never asserted |
| `window` | highest-scoring window of exactly `--duration` seconds, for when you know the length and want it fixed |

`maxsub` is a max-subarray (Kadane) over the baseline-centered curve. Mean over a window always prefers the single best frame and sum always prefers the whole clip; centering makes above-baseline frames pay in and below-baseline frames pay out, so a run ends where the action does. For a repetition query that length *is* the answer — no single frame distinguishes three corks from fifteen, only how long the run lasts.

**The baseline defaults to the mean, not the median.** Most of a clip is not the action, so on a flat floor the median lands *on* it: every floor frame centers to exactly zero, a zero neither extends a run nor ends one, and two separate bumps merge across the dead stretch between them. The mean is pulled above the floor by the bump. Pass a percentile instead when the action fills most of the clip, which is the case the mean gets wrong.

Absolute cosines carry almost no information here — a live search returned top-three scores five ten-thousandths apart — so every locator reads the shape of the curve after centering, never a raw threshold.


## Install

Dependencies are declared once in `pyproject.toml`; `requirements.txt` / `requirements-dev.txt` select the extras (`asr` = faster-whisper, `siglip` = torch+transformers+pillow, `smartcut` = frame-accurate export, `dev` = pytest). System `ffmpeg`/`ffprobe` are required in every variant.

The image installs exact versions: the base image is named by its digest in the `Dockerfile`, every Python package by its version in `constraints.txt`. `ffmpeg` comes from the base image's Ubuntu release.

To update one package, write its new version into `constraints.txt` and build. To change the base image, change it in the `Dockerfile`, empty `constraints.txt`, build, and write the new list:

```bash
make dev-image
docker run --rm moment-miner:dev pip list --format=freeze --exclude moment-miner | sort -f > constraints.txt
```

`pip` keeps every version the base image already has, so a newer one, as for Pillow, is written in by hand and the image built again.

`torch`, `transformers`, `pillow` and `ffmpeg` compute the embeddings, so an update can make a new index differ from an old one. `make test` does not show that, nor does `make eval`, which embeds only the queries. Index a few videos, one of them filmed upright, with the old and the new image into two data folders and compare the vectors.

**Docker (recommended — same image locally and on Vast.ai):**

```bash
docker build --target runtime -t moment-miner .
docker run --rm --gpus all \
  -v /path/to/archive:/videos:ro -v mm_data:/data \
  moment-miner index /videos
docker run --rm --gpus all -v mm_data:/data moment-miner search "kong vault"

docker build -t moment-miner:dev .   # dev image (adds tests + pytest)
docker run --rm moment-miner:dev     # run the test suite
```

Footage is mounted read-only and never copied. `make` keeps its data in `~/.mm_data` and the model weights in `~/.cache/moment-miner`, and runs the container as you, so both hold ordinary files you own. `DATA` and `CACHE` take a docker volume name or an absolute path, so the index and the model weights can sit on the same drive as the footage rather than on the system disk.

Day to day, the Makefile wraps all of this: `make test`, `make index VIDEOS=/path`, `make search Q="kong vault" OUT=clips`, `make cut PROJECT=clips/<file>.llc`, `make caption VIDEOS=/path ARGS="--allow-paid --paid-budget-usd 2"` (or `SUB=<one video>`), `make annotate TEMPLATE=parkour` (or `PROFILE=parkour` on any target), `make eval`, `make probe PROMPTS=my.txt`, `make serve`, `make shell` — add `GPUS=--gpus=all` on a GPU box. API keys go in `.env`, git-ignored; copy `.env.example` and fill in what you need.

**Vast.ai:** either push the image (`docker tag moment-miner <user>/moment-miner && docker push <user>/moment-miner`) and use it as the instance image, or launch a stock `pytorch/pytorch` template and put this in the on-start script:

```bash
apt-get update && apt-get install -y ffmpeg
git clone <repo-url> /app && pip install -e "/app[asr,caption,rank,siglip,smartcut]"
```

CUDA is picked up automatically by both faster-whisper and torch. RTX 4090 ≈ $0.29–0.59/hr (2026).

**Local virtualenv (no Docker):**

```bash
python -m venv venv && . venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu  # CPU box
pip install -r requirements-dev.txt
```

## Self-hosted vs cloud APIs

| | Self-hosted (this project) | Twelve Labs (Marengo+Pegasus) | Gemini-based (e.g. SentrySearch cloud mode) |
|---|---|---|---|
| Cost per 100 h footage | ≈ $3–8 GPU time (tier 1) | ≈ $252 indexing + recurring infra | ≈ $284 (~$2.84/h indexed) |
| Data locality | footage never leaves your machines | upload TBs to their cloud | frames go to Google |
| Quality | good baseline; VLM rerank tier planned | best-in-class out of the box | strong |
| Search-by-example | native (same embedding space) | supported | limited |
| Custom taxonomy (e.g. kong vs dash vault) | prototype vectors + linear probe on your labels | no | no |
| Effort | you run the pipeline | trivial | low |

Reference projects studied (cloned under `refs/`, git-ignored): [SentrySearch](https://github.com/ssrajadh/sentrysearch), [GSoC video-search-engine](https://github.com/AkashKumar7902/video-seach-engine), [VideoRAG](https://arxiv.org/abs/2502.01549).

## Performance

Measured on ~50 s of real 4K footage (5 Canon clips, 937 MB, ~110 Mbps) inside the dev container. Laptop = AMD Ryzen 5 3500U, 6 cores exposed to WSL2, 12 GB RAM, no GPU (Docker on WSL2). GPU column to be filled from the first Vast.ai run.

These figures were taken **2026-09-02** and have not been re-taken since. Two changes have landed that move indexing in opposite directions and roughly cancel: the extraction raster went 320x180 → 456x256 (+4.3%, measured), and frame extraction became one decode pass per video instead of one per window (−7% on a 10-minute corpus, indicative). Treat the table as the right order of magnitude, not as current.

**Full indexing (whisper-small ASR + SigLIP2 embeddings) by footage duration** (single 4K file, built by lossless concat of the example clips):

| Footage | Laptop (CPU) | ×realtime | RTX 4090 (Vast.ai) |
|---|---|---|---|
| 15 s | 77 s | 5.2× | pending |
| 30 s | 79 s | 2.7× | pending |
| 1 min | 2 m 54 s | 2.9× | pending |
| 5 min | 13 m 08 s | 2.6× | pending |
| 10 min | 25 m 02 s | 2.5× | pending |

Cost is roughly *fixed overhead + ~2.5× realtime*: model loading (~40 s) plus per-file pipeline setup dominate short files, while long footage converges to ~2.5× realtime on this CPU. Extrapolated, 100 h of archive ≈ 250 CPU-hours — this is exactly what the GPU rental is for.

**Per-action breakdown** (~50 s across 5 separate 4K files — per-file overhead makes this slower than the single-file numbers above):

| Action | Laptop (CPU) | ×realtime | RTX 4090 (Vast.ai) |
|---|---|---|---|
| Scan + fingerprint (5 files, 937 MB) | 0.2 s | — | — (IO-bound) |
| Index: SigLIP2 embeddings only | 161 s | 3.2× | pending |
| Index: full (whisper-small ASR + embeddings) | 222 s | 4.5× | pending |
| &nbsp;&nbsp;└ ASR share (whisper-small) | ≈61 s | 1.2× | pending |
| Search, one CLI invocation | 16–20 s | — | pending |
| Export 3 s lossless clip (stream copy) | 3.6 s | — | — (CPU/IO-bound) |

Search latency is almost entirely SigLIP model load — each CLI call starts a fresh process. A resident daemon (planned alongside the M2 web UI) brings warm queries under a second. On the indexing side, decoding 4K sources is a large share of the cost; GPU NVDEC + batched inference is where a rented card pays off.

## Roadmap

- [x] **M0** — manifest + incremental scan, ASR, tier-1 embeddings, hybrid CLI
      search, keyframe-snapped lossless export
- [ ] **M0.5** — eval harness (~20 hand-labeled moments, recall@10) + real
      GPU-hrs/hr-footage cost table on Vast.ai
- [ ] **M1** — Qwen3-VL rerank + temporal grounding (`--full-captioning`
      ingest option), confidence scores, descriptions
- [ ] **M2** — search-by-example + prototype move classes, minimal web UI
  - [x] smart cut: frame-accurate export, via the `smartcut` package
- [ ] **M3** — feedback capture → linear probe for a custom class taxonomy
      (parkour moves as the worked example), highlight scoring (audio
      salience + VLM judge)

## Search daemon

Each `mm search` CLI call reloads the models (~20 s on CPU). `mm serve` loads them once and answers over HTTP — warm queries are sub-second:

```bash
mm serve --port 7700          # or containerized: make serve
curl "localhost:7700/search?q=kong+vault&k=5"   # results: path, t0, t1, score, captions [{t0, t1, text}], best text match first
curl localhost:7700/health    # backend, device, segment count
```

## Evaluating search quality

`mm eval` scores the index against hand-labeled ground truth (recall@k + MRR):

```bash
mm eval                              # <data-dir>/labels.csv; columns: query,video,start,end
mm eval --labels other-labels.csv    # any other file
```

It prints which labels file it scored before the scores.

### How to label videos

`mm annotate` writes to `<data-dir>/labels.csv` (`--labels` names another), the file `mm eval` scores by default. Templates (shipped in `moment_miner/templates/`) are read-only blueprints; they get copied, never edited.

Labels are ground truth and stay hand-written. `examples/` is a different thing and holds no labels: it is for **exemplar clips**, one folder per label (`examples/kong_vault/clip1.mp4`), used to search by example rather than by text. An exemplar must never cover a moment that `labels.csv` also marks — the run would score higher for free and measure nothing.

The guided way — `mm annotate` creates the file from a template and appends rows interactively (watch the video in any player, type the times here). Containerized: `make annotate VIDEOS=footage TEMPLATE=parkour` mounts the footage read-only and writes to the data folder, and `make eval` scores that file. Neither gets API keys: they call no hosted model.

```text
$ mm annotate footage --template parkour
created /home/me/.mm_data/labels.csv from template 'parkour'
videos:
  [1] 2M4A2341.MP4
  [2] 2M4A2377.MP4
query (empty to finish): kong vault over an obstacle
video [1-2]: 2
start (M:SS or seconds): 0:04
end   (M:SS or seconds): 0:09
added (1 this session)
query (empty to finish):
done — 1 label(s) appended to /home/me/.mm_data/labels.csv
```

Or by hand: copy a template (`cp moment_miner/templates/labels_parkour.csv ~/.mm_data/labels.csv`) and fill in `video,start,end` per moment in any editor:

```csv
query,category,video,start,end
backflip,flips,2M4A2341.MP4,0:04,0:09
kong vault over an obstacle,PK,2M4A2407.MP4,0:02,0:06
kong vault over an obstacle,PK,2M4A2407.MP4,0:12,0:16
```

`query,video,start,end` are the required columns. Extra ones are carried along and ignored by `mm eval` — the parkour template ships a `category` column so a long vocabulary stays navigable while you fill it in, and `mm annotate` appends against whatever header the file already has. CSV has no comment syntax, so group your ideas with that column rather than with `#` lines, which parse as data rows.

**Duplicate the row for every additional occurrence** of the same query. Rows you never fill are skipped automatically — no need to delete them. Add your own query rows freely; delete queries you can't label confidently.

Rules that keep the metric honest:

- Label **every** matching moment for each query you use — an unlabeled true moment counts as a miss and silently corrupts recall. If you can't enumerate all instances of a query, drop that query.
- Time ranges tight but generous: start just before the action, end just after. Scoring is overlap-based, so ±1–2 s doesn't matter. That padding is deliberate and it makes these labels **edit points, not action extents** — they measure whether search found the moment, and cannot measure whether a proposed cut is tight. Judging `mm locate` needs a separate file of boundaries drawn to the action itself.
- Mix moment types: specific actions, outcomes (fails/crashes), context (talking to camera, crowd reactions), and 2–3 paraphrases of one thing.
- Queries with only 1–2 true moments across many files test discrimination best; 15–20 filled queries over 30+ minutes of footage give stable numbers.
- Videos are matched by filename, so keep filenames unique across folders.

Available templates (`moment_miner/templates/`, also listed by `mm annotate --template nope`): parkour, wedding, concert, conference, travel (planned: skate/BMX, team sports, climbing, birthdays/family).

### Captioning with a VLM

Hand labels are ground truth for `mm eval`. Captions are the other half: `mm caption <folder> --allow-paid --paid-budget-usd 2` writes one sentence per indexed segment into the searchable text, without re-embedding, so silent footage is findable by word and not only by pixel similarity. Captions are cached in the data folder, kept through a re-index, and never bought twice. `mm caption-compare a.csv b.csv --videos <folder>` renders several caption sets as one blind judging page, marking where the models disagree. Method, API key and cost per hour: [docs/captions.md](docs/captions.md).

## Tests

```bash
pytest            # ffmpeg-dependent tests auto-skip if ffmpeg is missing
```

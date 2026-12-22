# Moment Miner

Search a large video archive in plain language, get exact ranked timestamps, and export the moments as lossless clips. Your footage is never changed.

It works for any kind of footage: sports, weddings, talks, travel, family archives. The examples search a parkour archive, because the tool was built and measured on one.

## Quickstart

You need Docker and `make`. There is no Python or ffmpeg to install.

```bash
make index VIDEOS=footage/src                     # the first run downloads about 4 GB of models
make search Q="kong vault" OUT=clips              # ranked hits, and one LosslessCut project per video
make cut PROJECT=clips/<video>-kong-vault.llc     # the project's segments as lossless clips
```

`make shell` opens a shell in the container with `mm`, the command behind every target:

```
$ mm search "kong vault"
/archive/parkour/video_001.mp4
  00:12:15 - 00:12:28  (score 0.0312)
project: ~/.mm_data/cuts/kong-vault_<timestamp>/video_001-kong-vault.llc
$ mm cut ~/.mm_data/cuts/kong-vault_<timestamp>/video_001-kong-vault.llc
```

`mm search` cuts nothing. Open the project in [LosslessCut](https://github.com/mifi/lossless-cut) to check or move the cuts, then cut there or with `mm cut`. Open it where it was written, because it names its video by a relative path.

## Commands

| Command | What it does |
|---|---|
| `mm index FOLDER` | index the new and changed videos under a folder |
| `mm search QUERY` | print the ranked moments and write one LosslessCut project per video |
| `mm cut PROJECT.llc…` | cut every segment of a project into a clip ([cutting](docs/cutting.md)) |
| `mm locate -q QUERY -v VIDEO` | find where inside one video the action is ([cutting](docs/cutting.md#finding-the-cut-mm-locate)) |
| `mm caption FOLDER` | describe each indexed segment in words, so that search finds it by word; costs money ([captions](docs/captions.md)) |
| `mm mark FOLDER` | mark the segments worth captioning, for `mm caption --only-marked`; costs money |
| `mm caption-compare SET SET…` | show several caption sets side by side for judging |
| `mm caption-export [SET]` | write a caption set as a CSV file |
| `mm annotate FOLDER` | mark moments by hand, for `mm eval` ([labels](docs/labels.md)) |
| `mm eval` | score search against those labels |
| `mm probe PROMPTS` | try your own prompts against the captions ([probe](docs/probe.md)) |
| `mm serve` | answer searches over HTTP without loading the models each time |
| `mm status` | show what is indexed; `--errors` lists the videos that failed or break off |
| `mm prune [FOLDER]` | remove videos from the index whose file is gone |
| `mm calibrate VIDEO` | measure this machine's speed, for the time estimate of `mm index` |

`mm <command> --help` lists every option. Each target of the same name in the `Makefile` runs the command in Docker: `VIDEOS` is the footage folder, `SUB` one folder or video in it, `ARGS` any further options, and `GPUS=--gpus=all` uses the GPU.

`mm serve` listens on port 7700: `curl "localhost:7700/search?q=kong+vault&k=5"`.

## Profiles

A profile holds the option defaults for one kind of footage. `--profile NAME` reads `<data>/profiles/NAME.yaml`, or a profile that ships with the tool, today `parkour`. An option typed on the command line wins.

```yaml
index:
  asr: false          # no speech recognition
caption:
  caption-prompt: parkour
```

Each section is a command, each key one of its long option names. With `--profile`, `mm search` also searches the caption parts that only this profile asks for, such as the move names of `parkour`. `--profile parkour,wedding` or `--profile all` searches the parts of several profiles and sets no option.

## What it writes, and where

Everything goes to the data folder, `~/.mm_data` unless `mm --data-dir` (`DATA=` with `make`) names another, or to the folder you name with `-o` (`OUT=`).

| What | Where |
|---|---|
| index | `manifest.db`, `lance/` |
| captions and marks | `captions.db` |
| labels | `labels.csv` |
| projects, clips and pages | `cuts/<name>_<timestamp>/`, or the folder of `-o` |

- An existing file is never replaced. A name that is taken is skipped and listed at the end.
- `mm index` leaves out the clips the tool cut. Leave out others with `--skip PATTERN`, written as in `.gitignore`. For LosslessCut's own exports these are `*-??.??.??.*-??.??.??.*` and `*-merged-[0-9]*`.
- A deleted index costs a new index run. A deleted `captions.db` costs the captions again.
- API keys go into `.env`; copy `.env.example`. Only `mm caption`, `mm mark` and `mm probe --ranker jev` use one.

How indexing and search work, and what happens with changed, long or damaged videos: [docs/how-it-works.md](docs/how-it-works.md).

## Install

`make` builds the Docker image by itself. Running it without `make`, on a rented GPU or in a Python environment, and updating its versions: [docs/install.md](docs/install.md).

## Speed

On a 6-core laptop without a GPU:

- **Indexing** takes about 10 seconds for each 8-second segment, two to four times the length of the footage. Speech recognition adds about 1.2 times the length.
- **A search** takes 16 to 20 seconds, most of it loading the model. With `mm serve` it takes less than a second.

## Evaluating search quality

`mm eval` searches for the moments you labelled by hand and reports how many it finds in the first 10 hits (recall@10) and how high they rank (MRR):

```bash
mm annotate footage --template parkour   # add labels to <data>/labels.csv
mm eval                                  # score the index against them
```

How to write labels that give an honest score: [docs/labels.md](docs/labels.md).

## Not built yet

- Search by meaning, for a query whose words no caption uses ([#87](https://github.com/valentina98/moment-miner/issues/87))
- A second look at the best hits by a vision model ([#88](https://github.com/valentina98/moment-miner/issues/88))
- Captions from OpenAI ([#89](https://github.com/valentina98/moment-miner/issues/89)) and Gemini ([#90](https://github.com/valentina98/moment-miner/issues/90))
- Vertical videos in their own shape; today they are squashed to 16:9 ([#39](https://github.com/valentina98/moment-miner/issues/39))
- Search by an example clip

## Tests

```bash
make test
```

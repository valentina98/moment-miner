# Moment Miner

Search a large video archive in plain language, get exact ranked timestamps, and export the moments as lossless clips. Your footage is never changed.

Indexing and search run on your computer. Only the paid commands send anything to a model's company: small stills from your videos, or your search with what was said and captioned in them ([what is sent](docs/how-it-works.md#what-it-sends)).

It works for any kind of footage: sports, weddings, talks, travel, family archives. The examples search a parkour archive, because the tool was built and measured on one.

## Quickstart

**On Windows, follow [Moment Miner on Windows](docs/windows.md)**, which starts from an empty computer. The steps here use `make`, which Windows does not have. On Ubuntu it also [runs without Docker](docs/install.md#ubuntu-without-docker).

You need Docker and `make`. There is no Python or ffmpeg to install. On a Mac, install and start [Docker Desktop](https://docs.docker.com/desktop/setup/install/mac-install/), and type `xcode-select --install` in the Terminal for `make`.

Download Moment Miner once:

```bash
cd ~
curl -L -o moment-miner.zip https://github.com/valentina98/moment-miner/archive/refs/heads/main.zip
unzip moment-miner.zip
cd moment-miner-main
```

Then type in this folder:

```bash
export VIDEOS=~/Videos
make index
make search Q="kong vault" OUT=clips
make cut OUT=clips PROJECT=clips/<video>-kong-vault.llc
```

1. `VIDEOS` is the folder of your footage, a path without spaces, on a Mac for example `~/Movies`. Set it again in every new terminal.
2. The first `make index` asks [where to keep the index and the clips](#what-it-writes-and-where), builds a 3.5 GB image and downloads about 2 GB of models.
3. `make search` finds the moments that fit your words best and writes one project file per video. To search the same words again, name another `OUT`, because an existing project is not replaced.
4. `make cut` writes the moments of the project you name as clips.

The search prints where the moments are and writes the projects:

```
/home/me/Videos/video_001.mp4
  00:12:15 - 00:12:28
project: /home/me/moment-miner/clips/video_001-kong-vault.llc
```

`make search` cuts nothing. Open the project in [LosslessCut](https://github.com/mifi/lossless-cut) to check or move the cuts, then cut there or, after [exporting the project over the same file](docs/cutting.md), with `make cut`. Leave the project where it was written, because it names its video by a relative path.

## Commands

For every day:

| Command | What it does |
|---|---|
| `mm process FOLDER` | do everything that is set up for a folder and its subfolders, with each video read once: index it and, when a budget is set, caption it ([how](docs/captions.md#everything-in-one-run)) |
| `mm index FOLDER` | index the new and changed videos under a folder |
| `mm search QUERY` | print the ranked moments and write one LosslessCut project per video; `--clips` adds [a small clip of each hit](docs/cutting.md); `--light sunny` keeps only those whose caption says so; `--rerank` puts them in a better order by what is said and captioned, paid ([how](docs/how-it-works.md)); `--example PROJECT.llc` in place of QUERY finds [moments like those of a project](docs/how-it-works.md#more-like-these) |
| `mm overview FOLDER` | show on one page what the indexed videos hold, a few pictures for each day, when you do not know what to search for ([overview](docs/how-it-works.md#footage-nobody-has-watched)) |
| `mm cut PROJECT.llc…` | cut every segment of a project into a clip, or with `--join` all of them into one video ([cutting](docs/cutting.md)) |
| `mm locate -q QUERY -v VIDEO` | find where inside one video the action is ([cutting](docs/cutting.md#finding-the-cut-mm-locate)) |
| `mm caption FOLDER` | describe each indexed segment in words, so that search finds it by word; paid, half the price with `--batch` ([captions](docs/captions.md)) |
| `mm mark FOLDER` | find the long parts of each video in which nothing is going on, for `mm shorten` and `mm caption --only-marked`; paid |
| `mm shorten FOLDER` | suggest a shorter version of each video with a long part in which nothing is going on, and list the videos that could go ([shortening](docs/shorten.md)) |
| `mm best VIDEO` | keep only the best part of one video ([shortening](docs/shorten.md#only-the-best-part-of-one-video)) |
| `mm rotate-suggest FOLDER` | list the videos that seem to lie on their side, with a picture of each ([turning](docs/rotating.md)) |
| `mm rotate LIST` | use the videos of that list upright from now on, or with `--by` one video; their files stay as they are |
| `mm status` | show what is indexed and which captions are on the way; `--errors` lists the videos that failed or break off |
| `mm prune [FOLDER]` | remove videos from the index whose file is gone |
| `mm models` | show the default model of each step, what it needs, and whether it runs on this machine |
| `mm serve` | answer searches over HTTP without loading the models each time |

To measure the search or your machine, and to work with several sets of captions:

| Command | What it does |
|---|---|
| `mm annotate FOLDER` | write down by hand which moment answers which query, for `mm eval` ([labels](docs/labels.md)) |
| `mm eval` | score search against those labels |
| `mm probe PROMPTS` | try your own prompts against the captions; paid with `--ranker jev` ([probe](docs/probe.md)) |
| `mm calibrate VIDEO` | measure this machine's speed, for the time estimate of `mm index` |
| `mm caption-compare SET SET…` | show several caption sets side by side for judging |
| `mm caption-export [SET]` | write a caption set as a CSV file |
| `mm caption-use SET` | let search read another caption set, for example a second model's ([captions](docs/captions.md#captions-of-two-models)) |
| `mm caption-drop AXIS` | delete a caption part that is no longer in use ([captions](docs/captions.md#where-captions-live)), or a whole set with `--caption-set` |

With Docker, `mm` lives in the container. Most commands have a `make` target of the same name, which takes:

| Variable | Meaning |
|---|---|
| `VIDEOS` | the footage folder; one index can hold several, each indexed on its own ([how](docs/how-it-works.md#indexing)) |
| `SUB` | one folder in it; for `caption`, `mark`, `shorten`, `prune`, `overview` and `rotate-suggest` also one video |
| `K` | the number of hits, for `search` |
| `ARGS` | any other option, such as `ARGS="--no-asr"` to index without speech recognition |
| `GPUS=--gpus=all` | use an NVIDIA graphics card; export it, because a target without it builds the smaller image again. The image takes 13.6 GB instead of 3.5 GB |

For the others, and to see every option, open a shell in the container with `make shell`. There the command is `mm --data-dir /data`, and a path in `VIDEOS` or the data folder is typed as on your computer, for example `mm --data-dir /data search --help`.

A paid command needs an API key and a limit, `--paid-budget-usd`. The key is `ANTHROPIC_API_KEY` for the default model, `OPENAI_API_KEY` with `--model gpt-6-luna` (`--rerank-model gpt-6-luna` for a search), or `TYPESAFE_API_KEY` for `--ranker jev`. It says what it will buy and waits for a yes; `--yes` skips the question. `mm search --rerank` spends about $0.0005 with the default model and does not ask. For `make`, keys go into the file `.env`: `cp .env.example .env`, then write yours into it.

`make serve` answers on port 7700: `curl "localhost:7700/search?q=kong+vault&k=5"`. `k` goes up to 100. Only your computer can reach it, with Docker Engine 28 or newer. It asks for no password, so open it to others only in a network you trust: `make serve LISTEN=0.0.0.0`. They then ask by your computer's IP address, not by its name.

## Your own defaults

What you would type every time goes into `config.yaml` in the data folder: which picture model to use, whether to listen for speech, which language is spoken. An example with a description of each choice is [config.yaml](moment_miner/templates/config.yaml):

```bash
cp moment_miner/templates/config.yaml ~/.mm_data/
```

On Windows, save it as `config.yaml` in the data folder, which is `%USERPROFILE%\.mm_data` if you did not pick another one. Every command reads it. A model is downloaded only when a command uses it. An option typed on the command line wins, and so does a profile. A switch that is on in the file is turned off with its opposite, which `--help` names, such as `--no-batch`. With `make`, the port of `serve` and who can reach it come from `PORT` and `LISTEN`, not from the file.

## Profiles

A profile holds the option defaults for one kind of footage. `--profile NAME` (`PROFILE=NAME` with `make`) reads `<data>/profiles/NAME.yaml`, or a profile that ships with the tool, today `parkour`. A path to a `.yaml` file works too. An option typed on the command line wins.

```yaml
index:
  asr: false  # no speech recognition
caption:
  caption-prompt: parkour
```

Each section is a command, each key one of its long option names. The section `all` sets the `backend` of all commands at once. With `--profile`, `mm search` also searches the caption parts that only this profile asks for, such as the move names of `parkour`. `--profile parkour,mine` or `--profile all` searches the parts of several profiles and sets no option.

## What it writes, and where

Everything goes to the data folder, or to the folder you name with `-o` (`OUT=`).

The first command asks for the data folder, unless `~/.mm_data` is there already. Enter takes `~/.mm_data`. The answer is one line in `~/.config/moment-miner/data-folder`, on Windows `%APPDATA%\moment-miner\data-folder`; edit it to change the folder. A folder on the drive with your videos can be used on another computer too: name it there and run `index` once more, which recognizes the videos instead of indexing them again. `mm --data-dir` (`DATA=` with `make`) names another one for a single command.

| What | Where |
|---|---|
| index | `manifest.db`, `lance/` |
| captions and marks | `captions.db` |
| your own caption parts, if you add any | `axes.yaml` ([how](docs/captions.md#what-the-label-carries-and-how-to-change-it)) |
| labels | `labels.csv` |
| your own defaults, if you copy them there | `config.yaml` ([how](#your-own-defaults)) |
| projects, clips, pages and the lists of `mm shorten` and `mm rotate-suggest` | `cuts/<name>_<timestamp>/`, or the folder of `-o` |

- An existing file is never replaced. A name that is taken is skipped and listed at the end.
- `mm index` leaves out the clips the tool cut, as long as they stay in the folder where it wrote them, also when that folder is renamed, moved or copied with its videos, also those of an `mm cut` that was stopped. Leave out others with `--skip PATTERN`, written as in `.gitignore`, on every run or in a profile. The patterns for LosslessCut's own exports are `*-??.??.??.*-??.??.??.*` and `*-merged-[0-9]*`.
- A deleted index costs a new index run, and forgets what `mm rotate` set: keep its list, which can be given again. A deleted `captions.db` costs the captions again.
- The models are outside the data folder: with `make` in `~/.cache/moment-miner`, installed without Docker in `~/.cache/huggingface`, and with `mm.cmd` in the Docker volume `moment-miner-models`.
- To remove everything, **first move out what you want to keep:** your own videos if you put any into `examples/`; clips, labels, profiles, caption parts and paid captions from the data folder; clips from where `OUT` put them, such as `clips/` in this repository. Cut a project before that, because it finds its video only from where it was written. Then:
  1. Run `docker image rm moment-miner`, also `docker image rm moment-miner:dev` if you ever ran `make shell` or `make test`.
  2. Delete the data folder. **If it also holds your videos or anything else, delete in it only the files and folders of the table above, `profiles/`, `calibration.json` and what ends in `.lock`.**
  3. Delete the models, the folder `moment-miner` with the file that names the data folder, and the folder of this repository.

How indexing and search work, and what happens with changed, long or damaged videos: [docs/how-it-works.md](docs/how-it-works.md).

## Install

`make` builds the Docker image by itself. Running it without `make`, on a rented GPU or in a Python environment, and updating its versions: [docs/install.md](docs/install.md).

## Speed

On a 6-core laptop without a GPU:

- **Indexing** takes about 5 seconds a segment for a small web video and 10 seconds for 4K, and a new segment starts every 4 seconds: 1.3 to 2.5 times the length of the footage. Speech recognition adds about 1.2 times the length.
- **A search** takes 16 to 20 seconds, most of it loading the model. With `mm serve` it takes less than a second.

## Evaluating search quality

`mm eval` searches for the moments you labelled by hand and reports how many it finds in the first 10 hits (recall@10) and how high they rank (MRR):

```bash
make annotate TEMPLATE=parkour
make eval
```

The first adds labels to `<data>/labels.csv`, the second scores the index against them.

How to write labels that give an honest score: [docs/labels.md](docs/labels.md).

## Report a problem

[Open an issue](https://github.com/valentina98/moment-miner/issues/new). A free GitHub account is enough. Write:

1. what you typed, and whether on Windows, a Mac or Linux
2. what you expected, and what happened instead
3. the last lines on the screen
4. what `make status` and `make models` print, on Windows `.\mm.cmd status` and `.\mm.cmd models`: how much is indexed, your processor and your memory, and no file names

Everyone can read an issue. Replace your user name and the names of videos and folders in the lines you copy, and never attach `.env` or an API key. `mm status --errors` lists the full paths of your videos, so look through it before you copy a line.

Wishes and questions are welcome there too.

## Not built yet

- Search by meaning, for a query whose words no caption uses ([#87](https://github.com/valentina98/moment-miner/issues/87))
- A second look at the best hits by a vision model ([#88](https://github.com/valentina98/moment-miner/issues/88))
- Half-price batches for GPT models ([#89](https://github.com/valentina98/moment-miner/issues/89)), and captions from Gemini ([#90](https://github.com/valentina98/moment-miner/issues/90))
- Vertical videos in their own shape; today they are squashed to 16:9 ([#39](https://github.com/valentina98/moment-miner/issues/39))
- Search by an example clip on its own; `--example` takes a LosslessCut project of an indexed video

## Tests

```bash
make test
```

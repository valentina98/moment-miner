IMAGE   ?= moment-miner
VIDEOS  ?= examples
Q        ?=
K        ?=
# Where `search` writes its projects and `cut` its clips, any host folder, a
# footage folder included [default: DATA/cuts/<name>_<time>/].
OUT      ?=
# The .llc project `cut` cuts, any host path. Its video must be under VIDEOS.
PROJECT  ?=
# The rotate.csv that `rotate` applies, any host path; without it SUB, one video, and
# ARGS="--by 90".
LIST     ?=
# Both take a docker volume name or an absolute host path, so an index and the
# model weights can live on the drive that holds the footage. Both are host
# folders by default: labels, clips and .llc projects are opened from DATA, and
# a container running as you can write to neither volume docker created as root.
# DATA is the folder picked at the first start, or ~/.mm_data. Run once here, not each
# time DATA is read, and it asks only for a command that uses the folder: a shell that
# completes the names of the targets runs make too.
USE_DATA = calibrate index caption process mark shorten best overview rotate-suggest rotate search cut \
	annotate eval status models prune probe serve shell
ifeq ($(origin DATA),undefined)
DATA     := $(shell sh data-folder.sh $(if $(filter $(USE_DATA),$(MAKECMDGOALS)),ask))
$(if $(DATA),,$(error no folder for the index and the clips))
endif
CACHE    ?= $(HOME)/.cache/moment-miner
SUB      ?= .
# SUB is the folder under VIDEOS a command works on (a video, for `calibrate`;
# one video, for `best` and `rotate`; a folder or one video, for `caption`, `mark`,
# `shorten`, `prune`, `overview` and `rotate-suggest`).
# It reaches mm as make gets it: `make index "SUB=my clips"` or `SUB=my\ clips`
# both work, while a backslash inside quotes (`"SUB=my\ clips"`) reaches mm.
# LABELS is the labels file `annotate` writes, `eval` scores and `shorten` reads, a host path under
# DATA or VIDEOS [default: DATA/labels.csv].
LABELS   ?=
# One prompt per line. Relative to the repo, not to VIDEOS, which often points
# at an external drive.
PROMPTS  ?= prompts.txt
AXIS     ?= action
RANKER   ?= mock
ARGS     ?=
# make resolves these paths and mounts them, and it reads a space as the gap
# between two paths at every such step, so one that holds a space would reach
# docker as two mounts. Each target checks only the paths it uses, when its
# recipe runs: make also takes these names from the environment, where an
# unrelated PROJECT or OUT must not stop `make test`. SUB is handed to mm
# whole and may hold a space.
empty :=
space := $(empty) $(empty)
comma := ,
no_space = $(if $(findstring $(space),$($(1))),$(error $(1) holds a space: "$($(1))". make would split it into two paths. Give a path without a space: rename it or link the top folder to a name without one and reach everything under it through that link))
# Each footage folder has a place of its own in the container, so an index can hold several.
IN = /videos$(abspath $(VIDEOS))
THERE = $(shell test -d "$(abspath $(VIDEOS))" && echo yes)
# Host paths let the tool print and take the paths you use, let projects name
# their video from the host, and let the tool see that an OUT inside VIDEOS is
# the same place, so it never indexes its own clips. VIDEOS is named once more by
# itself, because the longest path wins and DATA or OUT can hold it. A volume has
# no host path and keeps its own.
DATA_PATH = $(if $(filter /%,$(DATA)),$(DATA),/data)
HOST_PATHS = -e MM_HOST_PATHS="/videos=/$(if $(OUT),;/out=$(abspath $(OUT)),);$(IN)=$(abspath $(VIDEOS));/data=$(DATA_PATH)"
OUT_OPT = $(if $(OUT),-o $(abspath $(OUT)),)
# The local time for the names of new folders, as POSIX writes it: UTC-01:00 is an hour ahead.
TIME_ZONE = $(shell date +%z | sed -E 's/(.)(..)(..)/UTC\1\2:\3/; y/+-/-+/')
# The folder of a file, at the place where HOST_PATHS looks for it, unless one of the
# three above holds it. The whole folder, because a project names the video beside it, and
# mm would take one of the same name from another folder if it did not see that one.
folder_there = $(if $(filter $(addsuffix /%,$(abspath $(VIDEOS) $(OUT) $(DATA_PATH))),$(abspath $(1))),,-v "$(abspath $(dir $(1))):/videos$(abspath $(dir $(1))):ro")
LABELS_OPT = $(call no_space,LABELS)$(if $(LABELS),--labels $(abspath $(LABELS)),)
PORT     ?= 7700
# Who can reach `serve`, which asks for no password: this computer only.
# LISTEN=0.0.0.0 opens it to everyone in the network. Docker would take an empty one for that too.
LISTEN   ?= 127.0.0.1
# Left empty, these leave the option to PROFILE or to the command's own default.
TEMPLATE ?=
CAPTION_MODEL ?=
# Caption prompt: a shipped name (general, parkour) or a file path. The
# container sees only DATA, VIDEOS and OUT, so a prompt file must sit under one.
CAPTION_PROMPT ?=
# A profile (shipped: parkour), or your own in DATA/profiles/<name>.yaml: every
# target passes it, and it sets the defaults of that command's options.
PROFILE  ?=
PROFILE_OPT = $(if $(PROFILE),--profile $(PROFILE),)
GPUS     ?=

# For targets that call no hosted model, so they never hold a key. Runs as you,
# so what lands in DATA and OUT is yours rather than root's; that user has no
# home in the image, hence HOME=/tmp and the cache at /cache. A host folder is
# created first, or docker would create it owned by root.
# --init: the container's PID 1 gets only the signals it handles, so an init
# takes that place and passes TERM and HUP on, whatever the image runs; a
# closed terminal then ends the run.
# exec: make passes TERM only to the recipe's shell, so the shell becomes the
# docker client, which passes the signal on to the container.
RUN_NO_KEYS = $(foreach v,VIDEOS DATA CACHE OUT,$(call no_space,$(v)))$(if $(filter /%,$(DATA) $(CACHE) $(abspath $(OUT))),mkdir -p $(filter /%,$(DATA) $(CACHE) $(abspath $(OUT))) &&,) \
	exec docker run --rm --init $(GPUS) \
	--user $(shell id -u):$(shell id -g) -e HOME=/tmp -e XDG_CACHE_HOME=/cache -e TZ=$(TIME_ZONE) \
	$(HOST_PATHS) \
	$(if $(THERE),-v "$(abspath $(VIDEOS)):$(IN):ro") \
	-v $(CACHE):/cache \
	-v $(DATA):/data \
	$(if $(OUT),-v $(abspath $(OUT)):/out,)
# Keys come from .env when it exists, so a fresh checkout needs no exports;
# docker lets an exported variable of the same name win over the file.
RUN = $(RUN_NO_KEYS) \
	$(if $(wildcard .env),--env-file .env,) \
	-e ANTHROPIC_API_KEY \
	-e OPENAI_API_KEY \
	-e TYPESAFE_API_KEY

# Asked for here, before a recipe builds the image, which takes minutes.
$(if $(filter $(USE_DATA),$(MAKECMDGOALS)),$(foreach v,VIDEOS DATA CACHE OUT,$(call no_space,$(v))))
NEED_VIDEOS = index caption process mark shorten best overview rotate-suggest rotate annotate calibrate prune
ifeq ($(if $(strip $(VIDEOS)),$(origin VIDEOS),file),file)
$(foreach t,$(filter $(NEED_VIDEOS),$(MAKECMDGOALS)),$(error name the folder with your videos: make $(t) VIDEOS=/path/to/your/videos))
endif
# Docker would make a folder that is not there. Only prune takes one that is gone.
$(if $(filter $(filter-out prune,$(NEED_VIDEOS)),$(MAKECMDGOALS)),$(call no_space,VIDEOS)$(if $(THERE),,$(error no folder $(abspath $(VIDEOS)); is its drive connected?))$(if $(shell test -e "$(abspath $(VIDEOS))/$(SUB)" && echo yes),,$(error no $(SUB) in $(abspath $(VIDEOS)))))
ifeq ($(if $(strip $(Q)),$(origin Q),file)$(findstring --example,$(ARGS)),file)
$(if $(filter search,$(MAKECMDGOALS)),$(error say what to search for: make search Q="two people hugging"))
endif
# need_file,VARIABLE,what it is,what to do. A project or list in a volume is seen only by mm.
need_file = $(call no_space,$(1))$(if $(and $(filter PROJECT LIST,$(1)),$(filter-out /%,$(DATA)),$(filter /data/%,$($(1))))$(shell test -f "$($(1))" && echo yes),,$(error no $(2)$(if $($(1)), at $($(1))): $(3)))
$(if $(filter cut,$(MAKECMDGOALS)),$(call need_file,PROJECT,project,make cut PROJECT=<path to a .llc file>))
$(if $(filter probe,$(MAKECMDGOALS)),$(call need_file,PROMPTS,prompts file,write one$(comma) or pass PROMPTS=<path>))
ifneq ($(filter rotate,$(MAKECMDGOALS)),)
$(if $(LIST),$(call need_file,LIST,list,make rotate LIST=<path to a rotate.csv>)$(if $(filter %.csv %.CSV,$(LIST)),,$(error $(LIST) is no list: its name has to end in .csv)))
$(if $(LIST)$(filter-out .,$(SUB)),,$(error name a list or one video: make rotate LIST=<path to a rotate.csv>$(comma) or SUB=<video> ARGS="--by 90"))
endif

.PHONY: image dev-image test calibrate index caption mark shorten best overview rotate-suggest rotate search cut annotate eval status models prune probe serve shell process

# The NVIDIA libraries are three quarters of the image, so they come only with GPUS.
BASE_OPT = $(if $(GPUS),--build-arg BASE=cuda,)

image:
	docker build $(BASE_OPT) --target runtime -t $(IMAGE) .

dev-image:
	docker build $(BASE_OPT) -t $(IMAGE):dev .

test: dev-image
	exec docker run --rm --init $(IMAGE):dev

# Each target runs the mm command of the same name; ARGS adds options to any of them.
# Measures this machine once on 24 s of SUB (a video), so `index` can print an ETA; index runs it itself when missing.
calibrate: image
	$(RUN_NO_KEYS) $(IMAGE) calibrate "$(IN)/$(SUB)" $(PROFILE_OPT) $(ARGS)

# Asks before it indexes videos again or adds speech to indexed ones; ARGS=--yes does so
# without asking. It gets the input only in the foreground of a terminal: a shell loop
# over folders keeps its own, and a run in the background is not stopped for reading the
# terminal.
index: image
	$(RUN_NO_KEYS) $(if $(ASK),$$(test -t 0 && ps -o stat= -p $$$$ | grep -q + && echo $(ASK))) $(IMAGE) index "$(IN)/$(SUB)" $(PROFILE_OPT) $(ARGS)

# A command that can spend asks first, which needs the terminal's input. With --yes it
# does not, and leaves the input alone, so that a shell loop can call it.
ASK = $(if $(filter --yes,$(ARGS)),,-i)

# Captions an index that already exists. Can spend, as `mark` and `probe RANKER=jev` can;
# ARGS=--yes spends without asking.
caption: image
	$(RUN) $(ASK) $(IMAGE) caption "$(IN)/$(SUB)" $(if $(CAPTION_MODEL),--model $(CAPTION_MODEL),) $(if $(CAPTION_PROMPT),--caption-prompt "$(CAPTION_PROMPT)",) $(PROFILE_OPT) $(ARGS)

# Everything that is set up, with each video read once: `index` and, with a budget,
# `caption`. Asks once, at the start.
process: image
	$(RUN) $(ASK) $(IMAGE) process "$(IN)/$(SUB)" $(if $(CAPTION_MODEL),--model $(CAPTION_MODEL),) $(if $(CAPTION_PROMPT),--caption-prompt "$(CAPTION_PROMPT)",) $(PROFILE_OPT) $(ARGS)

# Finds the parts in which nothing is going on, for `shorten` and `mm caption --only-marked`.
mark: image
	$(RUN) $(ASK) $(IMAGE) mark "$(IN)/$(SUB)" $(if $(CAPTION_MODEL),--model $(CAPTION_MODEL),) $(PROFILE_OPT) $(ARGS)

# Projects without those parts, and a list of the videos that could go; deletes nothing.
shorten: image
	$(RUN_NO_KEYS) $(IMAGE) shorten "$(IN)/$(SUB)" $(OUT_OPT) $(LABELS_OPT) $(PROFILE_OPT) $(ARGS)

# A project with only the best part of one video, SUB.
best: image
	$(RUN_NO_KEYS) $(IMAGE) best "$(IN)/$(SUB)" $(OUT_OPT) $(PROFILE_OPT) $(ARGS)

# One page with pictures of what the videos hold, day by day; changes nothing.
overview: image
	$(RUN_NO_KEYS) $(IMAGE) overview "$(IN)/$(SUB)" $(OUT_OPT) $(PROFILE_OPT) $(ARGS)

# Lists the videos that seem to lie on their side, with a picture of each; changes nothing.
rotate-suggest: image
	$(RUN_NO_KEYS) $(IMAGE) rotate-suggest "$(IN)/$(SUB)" $(OUT_OPT) $(PROFILE_OPT) $(ARGS)

rotate: image
	$(RUN_NO_KEYS) $(if $(LIST),$(call folder_there,$(LIST))) $(IMAGE) rotate "$(if $(LIST),$(abspath $(LIST)),$(IN)/$(SUB))" $(PROFILE_OPT) $(ARGS)

# Examples in ARGS take the place of the words, so then only a Q typed on the
# command line is passed on, for mm to refuse both together.
search: image
	$(if $(findstring --rerank,$(ARGS))$(PROFILE)$(if $(filter /%,$(DATA)),$(wildcard $(DATA)/config.yaml),volume),$(RUN),$(RUN_NO_KEYS)) $(IMAGE) search $(if $(findstring --example,$(ARGS)),$(if $(filter command,$(origin Q)),"$(Q)"),"$(Q)") $(if $(K),-k $(K)) $(OUT_OPT) $(PROFILE_OPT) $(ARGS)

cut: image
	$(RUN_NO_KEYS) $(call folder_there,$(PROJECT)) $(IMAGE) cut "$(abspath $(PROJECT))" $(OUT_OPT) $(PROFILE_OPT) $(ARGS)

# Interactive.
annotate: image
	$(RUN_NO_KEYS) -it $(IMAGE) annotate "$(IN)/$(SUB)" $(if $(TEMPLATE),--template $(TEMPLATE),) $(LABELS_OPT) $(PROFILE_OPT) $(ARGS)

eval: image
	$(RUN_NO_KEYS) $(IMAGE) eval $(LABELS_OPT) $(PROFILE_OPT) $(ARGS)

status: image
	$(RUN_NO_KEYS) $(IMAGE) status $(PROFILE_OPT) $(ARGS)

# Gets the keys, to say whether the one for captions is set.
models: image
	$(RUN) $(IMAGE) models $(PROFILE_OPT) $(ARGS)

# Asks before removing (-i for the answer); ARGS=--yes removes without asking. Looks
# only at VIDEOS, because the videos of every other folder are out of reach in this run.
prune: image
	$(RUN_NO_KEYS) -i $(IMAGE) prune "$(IN)/$(SUB)" $(ARGS)

# Keys only for the hosted ranker.
probe: image
	$(if $(filter jev,$(RANKER)),$(RUN) $(ASK),$(RUN_NO_KEYS)) -v "$(abspath $(PROMPTS))":/prompts.txt:ro $(IMAGE) probe /prompts.txt --axis $(AXIS) --ranker $(RANKER) -k $(or $(K),10) $(PROFILE_OPT) $(ARGS)

serve: image
	$(RUN_NO_KEYS) -p $(or $(strip $(LISTEN)),127.0.0.1):$(PORT):$(PORT) $(IMAGE) serve --host 0.0.0.0 --port $(PORT) $(PROFILE_OPT) $(ARGS)

shell: dev-image
	$(RUN) -it -e HOME=$(HOME) --entrypoint bash $(IMAGE):dev

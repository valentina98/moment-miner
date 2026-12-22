IMAGE   ?= moment-miner
VIDEOS  ?= examples
Q        ?= kong vault
K        ?= 10
# Where `search` writes its projects and `cut` its clips, any host folder, a
# footage folder included [default: DATA/cuts/<name>_<time>/].
OUT      ?=
# The .llc project `cut` cuts: a host path under DATA, VIDEOS or OUT, the
# folders the container sees. Its video must be under VIDEOS.
PROJECT  ?=
# Both take a docker volume name or an absolute host path, so an index and the
# model weights can live on the drive that holds the footage. Both are host
# folders by default: labels, clips and .llc projects are opened from DATA, and
# a container running as you can write to neither volume docker created as root.
DATA     ?= $(HOME)/.mm_data
CACHE    ?= $(HOME)/.cache/moment-miner
SUB      ?= .
# SUB is the folder under VIDEOS a command works on (a video, for `calibrate`;
# a folder or one video, for `caption`).
# It reaches mm as make gets it: `make index "SUB=my clips"` or `SUB=my\ clips`
# both work, while a backslash inside quotes (`"SUB=my\ clips"`) reaches mm.
# LABELS is the labels file `annotate` writes and `eval` scores, a host path under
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
no_space = $(if $(findstring $(space),$($(1))),$(error $(1) holds a space: "$($(1))". make would split it into two paths. Give a path without a space: rename it or link the top folder to a name without one and reach everything under it through that link))
# Host paths let the tool print and take the paths you use, let projects name
# their video from the host, and let the tool see that an OUT inside VIDEOS is
# the same place, so it never indexes its own clips. Only a DATA that is a host
# folder has a host path.
HOST_PATHS = -e MM_HOST_PATHS="/videos=$(abspath $(VIDEOS))$(if $(OUT),;/out=$(abspath $(OUT)),)$(if $(filter /%,$(DATA)),;/data=$(DATA),)"
OUT_OPT = $(if $(OUT),-o $(abspath $(OUT)),)
LABELS_OPT = $(call no_space,LABELS)$(if $(LABELS),--labels $(abspath $(LABELS)),)
PORT     ?= 7700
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

# The subscription token reaches only `caption` and `mark`, and never as
# the credentials file itself: that file also holds refresh tokens and every MCP
# server's OAuth token. The host copies the one value resolve_credentials()
# reads, claudeAiOauth.accessToken, into a private temp file (or `{}` when there
# is none, leaving the API key route to decide), mounts it read-only, and
# deletes it however the run ends. Claude Code refreshes that token during a
# long run and revokes the old one, so while the run lasts the host copies it
# again every 5 s, rewriting the file in place: a file mounted on its own does
# not follow a rename. `caption` runs docker in the background and waits on it,
# so these traps still run: they stop the docker client, wait until it and the
# container are gone, and remove the token file, which an exec of docker would
# skip. ref and run start empty so the trap never kills a pid from the caller's
# environment.
CLAUDE_CREDS ?= $(HOME)/.claude/.credentials.json
TOKEN_COPY = python3 -c 'import json, os, sys; p = sys.argv[1]; sys.excepthook = lambda t, v, tb: print(f"Error: cannot read the credentials file {p} ({v}). Run the command again in case Claude Code was rewriting it; if it stays so, sign in to Claude Code again", file=sys.stderr); e = (json.load(open(p)) if os.path.exists(p) else {}).get("claudeAiOauth") or {}; t = e.get("accessToken"); json.dump({"claudeAiOauth": {"accessToken": t}} if isinstance(t, str) and t else {}, sys.stdout)' "$(CLAUDE_CREDS)"
TOKEN_FILE = ref= && run= && tok=$$(mktemp) && new=$$(mktemp) && trap 'kill $$ref $$run 2>/dev/null; [ -z "$$run" ] || wait $$run; rm -f "$$tok" "$$new"' EXIT && trap 'exit 129' HUP && trap 'exit 130' INT TERM && \
	$(TOKEN_COPY) > "$$tok" && \
	{ while sleep 5 && kill -0 $$$$ 2>/dev/null; do $(TOKEN_COPY) > "$$new" && { cmp -s "$$new" "$$tok" || cat "$$new" > "$$tok"; }; done </dev/null >/dev/null 2>&1 & ref=$$!; } &&
TOKEN_MOUNT = -v "$$tok":/tmp/.claude/.credentials.json:ro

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
	--user $(shell id -u):$(shell id -g) -e HOME=/tmp -e XDG_CACHE_HOME=/cache \
	$(HOST_PATHS) \
	-v $(abspath $(VIDEOS)):/videos:ro \
	-v $(CACHE):/cache \
	-v $(DATA):/data \
	$(if $(OUT),-v $(abspath $(OUT)):/out,)
# Keys come from .env when it exists, so a fresh checkout needs no exports;
# docker lets an exported variable of the same name win over the file.
RUN = $(RUN_NO_KEYS) \
	$(if $(wildcard .env),--env-file .env,) \
	-e ANTHROPIC_API_KEY \
	-e TYPESAFE_API_KEY

.PHONY: image dev-image test calibrate index caption mark search cut annotate eval status prune probe serve shell

image:
	docker build --target runtime -t $(IMAGE) .

dev-image:
	docker build -t $(IMAGE):dev .

test: dev-image
	exec docker run --rm --init $(IMAGE):dev

# Each target runs the mm command of the same name; ARGS adds options to any of them.
# Measures this machine once on 24 s of SUB (a video), so `index` can print an ETA; index runs it itself when missing.
calibrate: image
	$(RUN_NO_KEYS) $(IMAGE) calibrate "/videos/$(SUB)" $(PROFILE_OPT) $(ARGS)

index: image
	$(RUN_NO_KEYS) $(IMAGE) index "/videos/$(SUB)" $(PROFILE_OPT) $(ARGS)

# Captions an index that already exists; with `mark`, the only targets that can spend.
caption: image
	$(TOKEN_FILE) { $(RUN) $(TOKEN_MOUNT) $(IMAGE) caption "/videos/$(SUB)" $(if $(CAPTION_MODEL),--model $(CAPTION_MODEL),) $(if $(CAPTION_PROMPT),--caption-prompt "$(CAPTION_PROMPT)",) $(PROFILE_OPT) $(ARGS) & } && run=$$! && wait $$run

# Marks the segments worth captioning, for `make caption ARGS=--only-marked`.
mark: image
	$(TOKEN_FILE) { $(RUN) $(TOKEN_MOUNT) $(IMAGE) mark "/videos/$(SUB)" $(if $(CAPTION_MODEL),--model $(CAPTION_MODEL),) $(PROFILE_OPT) $(ARGS) & } && run=$$! && wait $$run

search: image
	$(RUN_NO_KEYS) $(IMAGE) search "$(Q)" -k $(K) $(OUT_OPT) $(PROFILE_OPT) $(ARGS)

cut: image
	@test -n "$(PROJECT)" || { echo "name the project: make cut PROJECT=<path to a .llc file>"; exit 1; }
	$(call no_space,PROJECT)$(RUN_NO_KEYS) $(IMAGE) cut "$(abspath $(PROJECT))" $(OUT_OPT) $(PROFILE_OPT) $(ARGS)

# Interactive.
annotate: image
	$(RUN_NO_KEYS) -it $(IMAGE) annotate "/videos/$(SUB)" $(if $(TEMPLATE),--template $(TEMPLATE),) $(LABELS_OPT) $(PROFILE_OPT) $(ARGS)

eval: image
	$(RUN_NO_KEYS) $(IMAGE) eval $(LABELS_OPT) $(PROFILE_OPT) $(ARGS)

status: image
	$(RUN_NO_KEYS) $(IMAGE) status $(PROFILE_OPT) $(ARGS)

# Asks before removing (-i for the answer); ARGS=--yes removes without asking. VIDEOS
# must be the folder the index was built from, or every video looks missing.
prune: image
	$(RUN_NO_KEYS) -i $(IMAGE) prune $(ARGS)

# Keys only for the hosted ranker.
probe: image
	@test -f "$(PROMPTS)" || { echo "no prompts file at $(PROMPTS) -- write one, or pass PROMPTS=<path>"; exit 1; }
	$(call no_space,PROMPTS)$(if $(filter jev,$(RANKER)),$(RUN),$(RUN_NO_KEYS)) -v "$(abspath $(PROMPTS))":/prompts.txt:ro $(IMAGE) probe /prompts.txt --axis $(AXIS) --ranker $(RANKER) -k $(K) $(PROFILE_OPT) $(ARGS)

serve: image
	$(RUN_NO_KEYS) -p $(PORT):$(PORT) $(IMAGE) serve --host 0.0.0.0 --port $(PORT) $(PROFILE_OPT) $(ARGS)

shell: dev-image
	$(RUN) -it --entrypoint bash $(IMAGE):dev

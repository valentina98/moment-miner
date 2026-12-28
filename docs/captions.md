# Captioning segments

`mm caption FOLDER --model <model>` writes one sentence per indexed segment into the searchable text, without re-embedding. This is what makes a silent clip findable by word. `mm index` never captions; [`mm process`](#everything-in-one-run) does both.

## Why

`search()` fuses two rankings with RRF, as one LanceDB hybrid query: vector similarity over the segment embeddings, and full-text search over the `text` column (`SegmentStore.search`, `moment_miner/store.py`). That column holds the Whisper transcript and, after it, the caption (`moment_miner/indexer.py`), and it carries the FTS index (`SegmentStore.rebuild_fts`).

A caption goes into the row in two places. The parts the default prompt asks are joined into `text`. Each part also gets a column of its own, for the options that keep only [what the caption says](how-it-works.md#only-what-the-caption-says) in that part. The column of a part only a profile's prompt asks (`move` for `parkour`) has its own full-text index, and is matched by the query only when the search names that profile (`--profile parkour`, several separated by commas, or `all`). That keeps a profile's own parts out of a search without `--profile`. Footage captioned with a profile still lacks any default part its prompt does not ask (`things` for `parkour`), so its results can differ in that part.

Footage without speech leaves that column empty, so the text half of the fusion contributes nothing and search is effectively vision-only. Captions populate it — "pull-up" or "foam pit" become findable by word rather than only by pixel similarity. The default parts are appended to the same column, so the fusion is unchanged.

## Where captions live

`<data-dir>/captions.db`, one SQLite table for every video, with one row per part of a caption (its axes, [below](#what-the-label-carries-and-how-to-change-it)). A caption is found by its caption set and segment id. The segment id starts with a fingerprint of the video's content, so a video reached through another mount or after a rename finds its captions. Each caption is committed the moment it is bought, so a pass that stops midway, however it stops, keeps all it paid for. A **caption set** is a name: `mm caption` writes `default` unless `--caption-set NAME` names another, e.g. to try a prompt or [a second model](#captions-of-two-models). Search reads one set, `default` until `mm caption-use` names another; the others stay in the cache and leave the searchable text as it was. `mm caption-compare`, `mm probe --captions` and `mm caption-export` take set names, and `mm status` lists them.

They are separate files on purpose. **Captions are machine-written indexed content; labels are human-checked ground truth.** Scoring captions against labels written by the same model measures agreement, not accuracy, so a caption is never also the label it is scored against.

Columns: `caption_set,id,video_id,t0,t1,axis,item,value,model,written`, every value plain text. A list such as `things` has one row per item, numbered in `item`; an axis the prompt did not ask has no row. An axis no longer in use keeps its rows, because they were paid for: no search reads them, and `mm caption-drop AXIS` deletes them after asking. `mm caption-export SET` writes one set as `SET.csv`, one line per caption with a column per axis, for use outside the tool; nothing in the tool reads CSV captions.

Captions are read back on every pass. `mm caption` buys only segments that don't have one, unless `--force`. `mm index`, `--reindex` included, spends nothing and puts each segment's stored caption into its searchable text, also after a video was renamed or moved. A caption belongs to its time span: with another `--window` the segments start without captions, and `mm caption` stops before it would replace the old ones. `--force` replaces them; `--caption-set NAME` keeps the new ones apart. This is why the cache sits beside the index rather than in it: a caption costs money, so re-indexing, a model change, `mm prune` or a deleted index never touches `captions.db`.

## Everything in one run

`mm process FOLDER` does everything that is set up for a folder and all its subfolders. It does what `mm index` and then `mm caption` do, and reads each video once instead of twice:

```bash
make process ARGS="--no-asr --batch --paid-budget-usd 2"
```

- **Captions need a budget**, `--paid-budget-usd`, in the command or in the `caption:` section of a profile. Without one the run says that the captions are skipped, indexes the videos and spends nothing.
- **One question, at the start**, with the time and the cost of everything there is to do. `--yes` skips it. Videos indexed earlier that lack captions are part of it and get theirs at the end.
- **Captions that fail do not stop the indexing.** Without a key, with the budget spent or without a connection, the videos are indexed all the same, and the run ends with what is missing and exit code 1. A caption that fails is asked for once more at the end. The same command or `mm caption` buys later what is still missing, and nothing twice. Only captions of another `--window`, which the new ones would replace, stop the run before it starts.
- **With `--batch`** the requests are sent during the run and fetched at its end. A run stopped before that leaves them to the next one with `--batch`; one without it indexes the videos and buys no captions.
- **The options are those of the two commands**, and a profile's `index:` and `caption:` sections both count; only a `yes: true` has to stand in a section `process:` of its own. `--max-duration` leaves longer videos out of both steps, also those indexed earlier. What is about segments indexed earlier, such as `--force` and `--only-marked`, stays with `mm caption`.

The vectors are the same to the byte as those of `mm index`, and the stills are the frames `mm caption` would send, or now and then the one beside it. They stay in memory until their caption has been asked for, and none is written to disk.

## The method

**Segment geometry.** 8-second window, 4-second stride (`moment_miner/indexer.py`, overridable with `--window` / `--stride`). Segments start at 0 and step forward a stride at a time; a leftover under half a stride stretches the last segment to the video's end, and a larger one gets its own full-length segment ending there. So every segment is at least a window long, unless the video itself is shorter, and the video's final frame is the final frame of a segment, whose last still falls in that final second.

**Stills.** A segment gets a still a second, at the centre of each equal slice of it: an ordinary 8 s segment gets eight, at 0.5 s, 1.5 s and so on to 7.5 s, and a 4 s clip gets four. The last still falls in the final second because that is where the action resolves: the trick lands and recording stops. `--stills-per-second` sets the rate, at least one still a segment, and a profile can set it under `caption:`; on the 12 eval labels, 2 / 4 / 8 stills per 8 s window scored MRR 0.51 / 0.56 / 0.62 (#64). At 0.25, an 8 s segment gets two stills, at 2 s and 6 s. A picture that stands still, such as a slide, is sent once for all the seconds it is shown.

**Prompt.** The prompt is built from the axis definitions (see below). It asks for a **label, not a description**: one comma-separated line of a few words per part, in the plain words someone would type into a search box — "cutting the cake, two people, church hall with wooden beams, indoors". Sentences, framing ("a video showing"), and commentary on the shot are all banned, and a subject too small to identify must be called unclear rather than guessed. What the label names, and why those things and not others, is the next section.

A longer budget turns the label into a description: *"Graffiti-covered concrete river embankment under a road bridge, people leaning on the railing above, green water and wooded hillside; the static shot barely changes."* Nobody types that, and against a BM25 index the extra words dilute the terms that matter.

## What the label carries, and how to change it

Running your own prompts against a caption set, and comparing rankers: [probe.md](probe.md).

**The label is the retrieval surface: what it names is what can be found.** No ranker recovers an axis the caption never mentions — not BM25, not an embedding, not a reranker. So this list is a choice about which searches are possible, and it is meant to be revisited when the task changes.

| Axis | Why it is in |
| --- | --- |
| Action | The thing searched for, almost always. It leads, so its words carry the most weight. |
| Who is in the shot | Counts discriminate — two people talking is not one person working — and so do woman, man and child, which people type ("woman jumping in water"). A word or two. |
| Surroundings | Named concretely. "Outdoors" alone is what makes many clips from one session read alike. |
| Light | Cheap, visibly varies, not recoverable from metadata. |
| Things in view (`general`) | Landmarks, buildings, vehicles, water, a colour that stands out: "climbing a tower" and "pink lake" are searches for an object, not an action or a place. Up to four, comma-separated as the last field, and always the segment's own, so what passes through a long take can be found. |
| Move (`parkour`) | The move's own name when it is unmistakable ("kong vault"), otherwise "none": parkour searches type move names, and the core `action` line, asked the same way for all footage, names what anyone sees instead. |

Three things are left out on purpose. **Outcome** — clean landing, bail, slip — because a handful of stills cannot show a stumble, so asking for it invites an invented one. **Shot type**, as the least certain thing to read off stills. **Who someone is, by name**: a vision model should not guess identity, so names belong in a file beside the footage, joined into the segment's text the way a transcript is.

**The axes are defined in one file.** `moment_miner/templates/axes.yaml` gives each axis its name, the words the model is asked with, and its kind: a few words (`text`), one of a closed set (`values`, like `light`) or several things (`list`, like `things`). `per-clip: 80%`, as `scene` and `light` have, marks one that rarely changes within a take: when at least 80% of a video's segments with an answer got the same value (`unclear` does not count), search uses it for all of them, and otherwise each segment keeps its own. For another share, from 51% to 100%, copy the whole entry of the axis into the `axes.yaml` of the data folder and change it there; the next `mm index` applies it and buys nothing again. `captions.db` always holds the answers as they came. The same file lists the prompts, each a name and the axes it asks, in order. The prompt sent is `templates/caption.txt` with those lines filled in, and the reply is read by the same definitions.

**Two prompts ship**, chosen with `--caption-prompt`. Both ask `action`, `who`, `scene` and `light` first, so those mean the same on all footage and `mm probe --axis action` compares like with like. `general` adds `things`. `parkour` adds `move`, so the move names a parkour search types have a field of their own: on the 12 parkour eval labels it scores MRR 0.61-0.65 over two runs, level with the earlier parkour prompt that put move names in `action` (0.60-0.61).

**To add an axis for your own footage, write `axes.yaml` in the data folder.** It holds only what is new, or what replaces a shipped entry of the same name. For weddings:

```yaml
axes:
  moment:
    values: [getting ready, vows, first dance, cake cutting, none]
prompts:
  wedding: [action, who, scene, light, moment, things]
```

`mm caption FOLDER --caption-prompt wedding` then asks for the moment as well. The answer `none` is stored and not searched, so offer it where an axis may not apply. Segments captioned before keep their captions; `--force` or another `--caption-set` buys new ones. Make a profile `profiles/wedding.yaml` with `caption-prompt: wedding` under `caption:`, and `mm search "first dance" --profile wedding` searches the moments. An axis that `general` asks is searched without a profile. When your own file replaces `general`, that holds for the axes it asks now: one it no longer asks stays stored, and is found only with a profile whose prompt asks it or with the part's own option, such as `--things bicycle`. A list goes last in a prompt, because it takes the rest of the comma-separated reply. An axis you take out of the file leaves search with the next `mm index` or `mm caption` over the folder, which spends nothing for it.

`--caption-prompt` also takes a path to a prompt of your own wording (through `make`, a file under DATA, VIDEOS or OUT, the folders the container sees). It names the axes it asks in its `- axis:` lines, each one defined in `axes.yaml`. A prompt's name wins over a file of the same name in the working folder, so `./general` names that file.

An axis a prompt does not ask has no value. A reply that misses an asked axis is sent once more, so a pass can make up to two requests for one segment; a second miss is stored with the missing axes `unclear` and counted as `unfilled` in the pass's `done:` line.

**What the index already measures exactly does not belong in a label.** Static-vs-moving, frame rate, duration and date are numbers, held in each segment's `motion` value and the probe metadata; a caption guessing "static shot" duplicates a measurement and spends words doing it. Those are filters — the label is for what only a reader of the frames can say.

**To re-evaluate the axes:** write down the queries the new task actually types, before looking at any caption; name the axis each one searches on, since an axis no caption names is a search that cannot work however good the ranker is; then change the axes and re-caption into a separate `--caption-set`, so search keeps reading `default` while the two are compared; once the new prompt wins, `mm caption-use` makes search read its set. Each axis costs two to four words, and a longer label dilutes every term in it. Caption sets written by different prompts are different instruments — re-run a comparison rather than reading across.

## The API key

`mm caption`, `mm mark` and `mm search --rerank` use `ANTHROPIC_API_KEY`, or `OPENAI_API_KEY` with a [GPT model](#gpt-models), from the environment or, through `make`, from `.env`. A key spends money, so it is used only with a `--paid-budget-usd` above zero: a key alone may be there for another tool and is not consent. Without a key or a budget, the command stops with one error before any frame is sent; a search goes on without the reranking. A key the API refuses stops the run at the first request, and the captions bought so far are kept. So does running out of API credits or reaching a spend limit: the error line gives the API's reason, and the same command run again later buys only what is missing. With `--force` it buys everything again.

**A paid run asks first.** `mm caption`, `mm mark` and `mm probe --ranker jev` say what they are about to buy, about what it costs and how long it takes, and wait for a yes. The estimate comes only from earlier runs with this data folder on this machine and the same model, for captions also where most had as many stills: how many tokens a still and a reply took, at the prices below, and how long a still took. Before the first such run it says that the cost is not known. The totals are in `calibration.json`. A script passes `--yes`; the budget holds either way.

**`--batch` halves the price and takes longer.** `mm caption --batch` sends the captions in Anthropic's [message batches](https://platform.claude.com/docs/en/build-with-claude/batch-processing): half the price for the same model and prompt, mostly done within an hour, after 24 hours at the latest.

- **The command waits** and writes the captions into the index once all have come. `mm index` can run in the meantime; a second `mm caption` or `mm mark` cannot. Stop it whenever you like: the captions on the way are still made and paid for, and `mm caption FOLDER --batch` fetches them; `mm status` lists them until they are fetched. Until then `--force`, or a run without `--batch`, buys nothing.
- **The budget cannot be passed.** No more is sent at a time than the rest of the budget would pay for if every reply were as long as it may be, about $0.0024 for a default caption on Haiku 5.5. It is a tenth of that in practice, so a budget near the real cost means several batches one after the other. Give a large folder ten times its estimate, and one round is enough.
- **A failed caption, or one that misses an axis, is asked for once more**, in a second batch. Until the second answer is here, the first one is stored with "unclear" for what it misses, so nothing is paid for in vain when the budget ends or the run is stopped before it: the next run with the same model and axes says how many such captions there are and asks for just these once more, or leaves them as they are when it cannot pay for them. A second answer never takes away what the first one said, and what both miss stays "unclear" until `--force`. One you canceled in the Console, or a failed one that an earlier run sent, is reported and left to the next run.
- **Anthropic keeps a batch, stills included, for 29 days.** `mm` deletes it once its captions are stored.
- **Fetch with the key that sent it.** Another workspace's key cannot see a batch. When a batch is really gone, `--drop-batch ID` gives it up and buys its captions again. `mm` forgets a caption of it only once Anthropic has accepted that caption in a new batch, so a command that buys nothing, or not all of them, because its budget is too small for example, loses nothing. Captions of segments that the index no longer has are forgotten at once, and `mm` says how many.
- **A run can end while it sends a batch**, for example because its window is closed or the connection drops before the answer. Nobody knows then whether Anthropic got the batch. The next run does not buy its captions again; it says where to look for the batch and gives a name such as `unconfirmed-20261227-011530`. Cancel the batch if it is there, then `mm caption FOLDER --batch --drop-batch unconfirmed-20261227-011530` buys the captions, also where an older one is stored.

**The budget stops the run.** Each reply says how many tokens it used; `mm` prices them and adds them up, a second request for the same segment and a reply it then rejects included. Once the sum reaches `--paid-budget-usd`, no further request is sent: the command ends with one error line that gives the amount spent, and what was bought is kept. The same command run again starts a new budget and buys only what is missing. A segment whose first reply lacked an axis just as the budget ran out, or whose second request failed, is stored with that axis `unclear`, and the next run asks for it once more. A second reply that is refused or cut off is paid for too, so after it nothing more is asked until `--force`. Where an older caption is there, as with `--force`, that one stays instead. With `--force` every run starts again at the first video, so its budget has to cover the whole folder. A run that ends normally prints `spent: $…` as well.

**One failed caption costs only its own segment.** When a request fails, the model refuses, or the stills of a segment cannot be read, the run goes on with the next segment. After three failures in a row it leaves out the rest of the video, and after ten failed requests in a row it ends, because the API is then probably down. A refusal sets both counts back to zero, because the API did answer. `mm` knows a refusal by the API's own mark, or by an English sentence with "I", such as "I can't describe these images"; one worded otherwise can still be stored as a caption. A caption or a mark that cannot be stored, as on a full disk, ends the run at once, so that nothing more is paid for and lost. At the end the run says how many segments got no caption, and its exit code is 1. The same command without `--force` tries only those again. A segment that `--force` was to caption anew and could not keeps its older caption, unless that was one of another `--window`, and only `--force` buys it again, with every other caption of the video or folder you name.

**`mm search --rerank` sends nothing when one full-length answer alone would cost more than `--paid-budget-usd`:** $0.0041 with Haiku 5.5 and `gpt-6-luna`, $0.33 with `gpt-6.3-astra`. The text it sends is billed on top and not part of that check. An ordinary search costs about $0.0005 in all on Haiku 5.5.

**Without `--batch`, a run of `mm caption` or `mm mark` can pass the budget by the cost of one request**, because a request's cost is known only after its reply. For a default caption (an 8 s segment, eight 16:9 stills) that is at most $0.005 on Haiku 5.5 and $0.45 on Fable 5; nearly all of it is the 8,392-token reply limit, which an ordinary caption stays far under. For `mm mark` it grows with the video: the longest one request can hold, 81 minutes, costs at most about $0.21 on Haiku 5.5 and $4.30 on Fable 5. `mm mark` can pass the budget by two requests: a video whose first answer leaves out all of it gets its second question even when the first one spent the budget, because one answer alone is not kept. A request that times out reports no tokens, so each of its three tries is counted as a reply of full length, without its prompt. That covers a caption, whose prompt costs far less than such a reply, but not `mm mark` on a long video, whose prompt is most of the cost. A try that is followed by an answer, and a request whose connection drops, are not counted; the Console shows the exact bill.

**Ctrl-C during `mm mark`, or during `mm caption` without `--batch`, loses the answer that is on its way**, and the next run asks for it again. Each caption and mark finished before is stored. `mm process` waits for the answer while it reads videos.

The prices are a table in `moment_miner/captions.py` (`PRICES`). A model that is not in it is refused before the first request, with an error that names the models that are.

`mm index` needs no key, and never spends.

## GPT models

With an OpenAI key, name a GPT model: `--model gpt-6-luna` for `mm caption` and `mm mark`, `--rerank-model gpt-6-luna` for `mm search --rerank`. For `make`, write the key into `.env` on a line of its own, `OPENAI_API_KEY=sk-...`, and export `VIDEOS` as in the [README](../README.md):

```bash
make caption ARGS="--model gpt-6-luna --paid-budget-usd 1"
make mark ARGS="--model gpt-6-luna --paid-budget-usd 1"
make search Q="kong vault" ARGS="--rerank --rerank-model gpt-6-luna --paid-budget-usd 0.01"
```

- **The key is one for OpenAI's API**, from [platform.openai.com](https://platform.openai.com/api-keys). A ChatGPT or Codex login does not work here.
- **The budget and the question before a run are the same.** `gpt-6-luna` costs per token what Haiku 5.5 does in a request of up to 100,000 tokens, and less in a longer one, as `mm mark` sends for a long video; `gpt-6.1-terra`, `gpt-6.2-sol` and `gpt-6.3-astra` cost more ([prices](https://developers.openai.com/api/docs/pricing), read 2026-12-25).
- **How good the captions and marks are, and how many tokens a picture takes, is not measured.** The prompts were written and tested with Claude. Start with a small budget; a run that ends normally says what it spent.
- **To compare with Claude captions you already have,** keep the new ones apart with `--caption-set gpt`: see [captions of two models](#captions-of-two-models).
- **`--batch` works only with Claude models.**
- OpenAI [keeps what the API is sent for up to 30 days](https://developers.openai.com/api/docs/guides/your-data) to look for abuse, and does not train on it unless you agree. `mm` asks it not to store the pictures and answers beyond that.

## What it costs

Segments per hour of footage is `3600 / stride` — 900 at the default stride 4, and higher on an archive of short clips, whose truncated windows do not overlap (a 50-clip corpus measured 1086). A 16:9 still, 640x360 after shrinking, is ~300 input tokens (a 4:3 one, 640x480, ~410) (299 by counting 28-pixel tiles, 307 by `w x h / 750`; confirm with `count_tokens` before a bulk run), the prompt adds ~400 (measured with the parkour prompt on Haiku 4.5: 1,003 input tokens with two stills, 2,801 with eight, #64), and ~30 output tokens come back. So an ordinary 8 s segment at a still a second is ~2,800 in and ~30 out, and an hour of footage is **2.52 M input, 0.027 M output**.

**The still rate is the main cost lever** — each still adds ~300 tokens, so `--stills-per-second 0.25` (two stills per 8 s segment) costs about 0.36x the default, for MRR 0.51 instead of 0.62 on the eval.

| Model | $/MTok in / out | Per hour of footage | Batch API (-50%) |
| --- | --- | --- | --- |
| Opus 5 | $5 / $25 | $13.28 | $6.64 |
| Sonnet 5 | $2 / $10 | $5.31 | $2.66 |
| Haiku 4.5 | $1 / $5 | $2.66 | $1.33 |
| Haiku 5.5 | $0.10 / $0.50 | $0.45 | $0.22 |

A small corpus makes that concrete: 131 segments is ~367 k input and ~4 k output tokens, about **$0.39** on Haiku 4.5.

**A Claude 5 model thinks before it answers, and thinking is billed as output.** The Haiku 5.5 row counts it: ~430 output tokens a caption, measured. The Opus 5 and Sonnet 5 rows do not, so a pass on either costs more than the table says. The reply limit leaves 8,192 tokens for thinking on top of the 200 for the caption, and a reply cut off at the limit ends that video with an error instead of storing `unclear`.

Thinking stays at the model's default, because less of it loses fields. Haiku 5.5 on 30 four-second segments of one 4K clip, `general` prompt, one run each (2026-12-22):

| Setting | Captions that lost `light` | Output tokens a caption | Seconds a request |
| --- | --- | --- | --- |
| Default effort | 0 of 30 | 432 | 2.8 |
| Effort `low` | 13 of 30 | 112 | 1.4 |
| Thinking off | 6 of 30 | 56 | 1.2 |

Prices read from [Anthropic's pricing page](https://platform.claude.com/docs/en/about-claude/pricing) 2026-12-22; re-check before a bulk run, and correct `PRICES` when one has changed, because the budget is counted with it. Prompt caching does not help — every image is unique. The Batch API's 50% does: `--batch`.

## Running it

```bash
mm caption FOLDER --paid-budget-usd 2
mm caption FOLDER --model claude-opus-5 --stills-per-second 0.5 --paid-budget-usd 20
make caption VIDEOS=footage/src ARGS="--paid-budget-usd 2"
```

**How it runs.** `mm caption` is a separate pass over an index that already exists: it reads each segment's span from the store, seeks to the instants the still rule above picks, decodes only those stills, upright and in the shape of the stored frame, shrunk only when a side is over 640 px (`MAX_STILL_SIDE` in `captions.py`: a 4K frame goes out 640x360, a phone clip 360x640, 4:3 640x480; a smaller video is sent as it is), then, for the `default` set, rewrites the row's `text` as transcript plus caption and rebuilds the FTS index. Vectors, schema and fusion are untouched, and the embedding model is never loaded. Use it when the caption model, prompt or raster changes and the embeddings have not, which costs no re-index. Segments that already have a cached caption are not bought again, whatever still rate or prompt bought it, but the cached caption is still written into the row; `--force` buys a fresh one, so a new rate needs `--force` or a new `--caption-set`. Naming one video in place of FOLDER (`mm caption clips/2M4A8050.MP4 --force`) buys new captions for that video alone.

`make caption` mounts the footage `:ro` like every other target, and can spend, as `make mark` and `make probe RANKER=jev` can. A caption cache that cannot be written fails before the first paid request, rather than after.

## Captioning only the segments worth it

```bash
mm mark FOLDER --paid-budget-usd 1
mm caption FOLDER --only-marked --paid-budget-usd 1
```

`mm mark` asks once per video in which long parts nothing is going on, and which part is the best. The model sees the whole video as numbered grids of one still a second, 81 tiles of 286x160 to an image (still k is the moment k - 0.5 s into the video), and answers with parts such as `cut 12-40`. A part of less than 10 seconds is not used, unless it is the whole video. The answer goes into `captions.db` beside the captions, one row per video (`video_parts`: `dull` holds the parts in seconds, `best` the best part, and `judged` is the length the model saw), so a re-index keeps it. A segment counts as important unless it lies in a part in which nothing is going on, whatever `--window` the video is indexed with. A video marked before is not asked again without `--force`. A video whose request fails gets no mark, and after ten failed requests in a row the run ends, because the API is then probably down. Marks of an older version are not read: the video counts as not marked.

Without a profile the question fits any video: it asks for anything a viewer would want to see. `--footage` says what kind of video it is and `--keep` what to look for, such as `--footage wedding --keep "the couple, speeches, dancing"`; both belong in the `mark` section of a profile. The `parkour` profile sets `parkour` and `moves, tricks`. `make mark VIDEOS=/path ARGS="--paid-budget-usd 1"` (and `SUB=`, `PROFILE=` as for the other targets) runs it in Docker with the same key as `make caption`.

**A video with nothing worth keeping** is asked about twice. When the answer leaves out the whole video, a second question asks whether it can go, judging each still on its own. Only when that answer is "none" is the video stored as holding nothing, and `--only-marked` then captions none of it. In a test with two answers each, the first question left out the whole of four of five clips of nothing and of none of 18 short clips of real footage; the fifth, a pavement, stays. The second request costs as much as the first, and the estimate before the run does not include it.

The reply must be a list of parts with one best part, or, to the second question, a list of still numbers or the one word "none". Anything else ends that video with an error and leaves its mark as it was (none, on a first run): prose, a reply cut off at its token limit, or a line without its first word, as in 2 of 58 test answers. The same command asks about these videos again. A still that does not decode, as where a file is damaged, ends the video too, before the request is paid for, because tiles are numbered in order and a gap would move every later number. One request holds at most 60 grids (4,860 s of video): a grid of real 4K stills is about 1.6 MB in base64 and a request may be 128 MB.

`mm caption --only-marked` then leaves out the segments marked not important, counted as `not_important`; despite the flag's name, a segment without a mark is captioned, because nobody judged it, and the run says how many videos have none. A cached caption is still written into its row. With `--force` as well, only the segments not marked not important are bought again. Both are off by default. `mm shorten` reads the marks too ([shortening](shorten.md)).

**What is measured, and what is not.** The question and the grid were measured with Claude Haiku 5.5 on four parkour videos with 48 cuts made by hand: see [shortening](shorten.md#the-shorter-version). With the `parkour` profile, one answer for each of 17 local videos named parts to leave out in 6 of them, 144 of 1,130 s together, and none of the 12 labelled moments lost anything. That leaves 21 of 267 segments without a caption, and `mm eval` gave the same result with these labels (recall@10 0.92, MRR 0.59); a larger test is missing. `claude-haiku-4-5` is on the API's standard image tier, which shrinks each 2,574x1,440 grid to 1,456x815 before the model sees it; Claude 4.7 and later models see the grid whole. The test on the four videos used the wording without a profile. A full grid is 4,784 image tokens, about 59 a second of video; check 1c estimated the pass at about $3 per 100 h of footage at Haiku 5.5's API prices. Haiku 5.5 bills a prompt over 100,000 tokens, here a video longer than about 27 minutes, at five times that price: $0.14 instead of $0.03 for the 81 minutes one request can hold.

## Captions of two models

```bash
mm caption FOLDER --model claude-sonnet-5-6 --caption-set sonnet --paid-budget-usd 20
mm caption-compare default sonnet
mm caption-use sonnet
mm caption-use default
mm caption-drop --caption-set sonnet
```

The second model's captions stay beside the first ones, in a set of their own. `mm caption-use sonnet` makes search read them, `mm caption-use default` goes back, and neither costs anything. `mm eval` and `mm probe` read what search reads, so the labels can say which model's captions find more.

- **Search reads one set at a time.** A segment without a caption in that set is found by its picture and speech only; `mm caption-use` says how many have one, and how many segments of changed videos keep their old text until `mm index`. When it is stopped before its end, search finds captions of both sets; `mm status` says so, and the same command finishes it.
- **New footage needs the set's name again:** `mm caption` without `--caption-set` writes `default`, also while search reads another set, and says so.
- **Only `--force` replaces captions**, whichever model wrote them. The one exception is the last segment of a video, when another `--stride` gave it another end. Before `mm caption` replaces any, it says how many, and whose.
- **`mm caption-drop --caption-set sonnet` deletes a set** after showing how many captions it holds and which model wrote them. It refuses the set that search reads, and one with captions still [on their way](#the-api-key).

## Comparing caption sets

```bash
mm caption FOLDER --caption-prompt parkour --caption-set parkour --paid-budget-usd 1
mm caption-compare default parkour
```

Renders one HTML page for the segments every set has captioned: each segment's stills, the captions under them, and a mark where the models disagree. It is `caption-comparison.html` in a new folder `cuts/caption-compare_<time>/` of the data folder, or in the folder that `-o` names. A segment's stills are decoded from its video, found through the index, when the file is on disk.

**Blind by default.** Which file wrote which caption is hidden and the column order is shuffled, because you necessarily know which model you launched; the blinding has to happen at judging time. The order is *balanced*, not merely random — every ordering used equally often, so each set sits in each column the same number of times. A free shuffle put one set in the middle column on 10 of 18 segments, which is exactly the position bias the shuffle exists to remove. The decode map is written beside the page as `caption-comparison-key.csv`; leave it shut until every segment is judged. `--no-blind` labels the columns by set name instead.

**Disagreement is marked where the captions share no content word at all.** That is a fact about the text rather than a tuned threshold — and on the first real bake-off it marked 9 of 18 segments, where a graded score marked 17 and so said nothing. Words appearing in only one caption are highlighted inline: that is where one model saw a dam wall and another a bridge.

The test is lexical, so it has two known failure directions: a paraphrase ("bails a trick" / "fails a landing") reads as disagreement, and a confident error all the models share reads as agreement. It is a reading aid for a human judging captions, not a metric — nothing in the index depends on it.

`--frames-dir` uses stills already extracted elsewhere, named `<segment id>_*.jpg`, instead of decoding the videos.

## What captions get wrong

- **Stills lose motion and sound.** A swing versus a hang, a failed landing, someone talking — a still a second is where that error enters.
- **Small subjects.** In wide 4K shots a subject can be 2% of frame height. The prompt tells the model to say so; a caption that confidently names an action at that scale is the failure to look for.
- **Repetition.** Many clips from one session share scenery. A model that writes near-identical captions for different moments is useless for retrieval even when each caption reads well.

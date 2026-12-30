# How it works

`mm index` cuts each video into 8-second segments that overlap by half. For each segment it stores a vector of what the picture shows, the words that were said, and how much moves. `mm caption` adds a few words that describe the segment. `mm process` does both from [one reading of each video](captions.md#everything-in-one-run).

`mm search` ranks the segments twice, by picture and by words, and merges the two rankings. Overlapping segments among the best 50, or among the best fifth in a smaller archive, become one hit. Where two of them grow into each other, the better one gets the seconds they share. `--pad`, one second by default, is then added before and after each (`--before` and `--after` set one side), so what is printed and written to the projects can share that margin.

With `--rerank`, a hosted model, Claude Haiku 5.5 unless `--rerank-model` names another, then reads the speech and captions stored for the first 20 segments and moves up those that fit the search. It helps most where people say what they do; on footage without speech it changed little. With the default model it takes about 3 seconds and $0.0005 a search, and needs a key as `mm caption` does: `make search Q="put flour in a bowl" ARGS="--rerank --paid-budget-usd 0.01"`.

```
folder ─► manifest.db (which videos, which settings, which failed)
       ├─► speech recognition (faster-whisper) ─┐
       ├─► 8 frames a segment (SigLIP2) ────────┼─► LanceDB: vector + text + motion
       └─► captions (optional) ─────────────────┘

query ─► vector ranking + word ranking ─► merged ─► hits ─► one LosslessCut project per video
```

## Indexing

**Only what changed is indexed.** A video is indexed again when its file changes, when it failed the last time, or when this model has not indexed it yet with this segment length and overlap. A file has changed when its size, its first or its last megabyte is another. A new date alone, as after restoring a backup, changes nothing, and a change in the middle that keeps the size is not noticed: `--reindex` on its folder indexes it again. Nor does a title, a date, keywords or a cover that another program writes into an MP4 or a MOV, as long as the video keeps its name until the next `mm index`: `mm` sees that the picture and the sound are the same, and the segments, captions and marks stay. Not so when the sound is not compressed (PCM), as from some cameras: then `mm` cannot tell, and the video is indexed again. A program that writes the whole file anew, as ffmpeg does, can change more than the title, and then it is indexed again too. Each model keeps its own segments, so going back to an earlier one embeds nothing again. Before `mm index` indexes videos again for another model, segment length or overlap, it says how many and about how long, and asks. A no leaves them as they are and indexes only the others; `--yes` skips the question. Another model adds its segments to those of the first; another length or overlap replaces the ones that model had. `--reindex` does it regardless, for example to recognize speech with another `--asr-model`. A run that is stopped goes on where it was. Every 50 videos the small files that each one leaves in the index are merged, so the space it takes grows with the footage. What a merge replaces is kept for at least ten minutes, so a search can run beside it. Identical files in two folders share one set of segments, so a run that would give them another length or overlap asks first, whichever folder it is for.

**One command at a time changes the index.** While `mm index`, `mm caption`, `mm process`, `mm prune`, `mm rotate` or `mm calibrate` works on a data folder, a second one of them ends at once and says so, and so does a second `mm caption`, `mm process` or `mm mark`, and a second `mm shorten`; everything else goes on beside them. A command that is stopped or killed does not block the next one: the empty files `index.lock`, `paid.lock` and `shorten.lock` can stay.

**Speech can come later.** Videos indexed with `--no-asr` can be searched by picture at once. A later `mm index` without that option says how many videos have no speech yet and asks; `--yes` skips the question, and where nobody can answer, as in a scheduled run, it goes on without their speech. After a yes it only transcribes them: their vectors stay, and so do their captions. `mm status` shows how many are still without speech.

**Only the folder you name is touched.** A video of that folder that is gone leaves the index. When every video of it is gone, or every video of a folder directly in it, the index keeps them until one of them is there again, because an unplugged drive looks the same and another drive can be in its place. The run says so, and `mm prune` removes them after asking.

**One index holds as many folders as you like**, also from several drives: index one after the other, with `make` each as `VIDEOS`. A search looks through all of them. `make` lets the container see only the folder in `VIDEOS`, so to cut a moment, name the folder of its video.

**A run says what it left out.** A file or subfolder that cannot be opened is named, the others are indexed, and what the index already holds of it stays. A video whose speech cannot be read is indexed by its picture, and the next run tries its speech again without asking. When the drive disappears during a run, `mm index` stops, and the next run goes on from there. A drive that comes back while the same video is read can leave a gap in it: the line of that video then says how many segments were unreadable, and `--reindex` on its folder reads it again. After any of this, and when a video could not be read, the run ends with an error and exit code 1, so a script does not go on as if all were done.

Hidden files and folders, whose names start with a dot, are left out without a word, and so are deleted videos in the recycle bin of a drive. One that was indexed before leaves the index, and the run names it. Links to folders are not followed.

**A video that you rename or move is not indexed again.** `mm index` on the folder where it is now recognizes it by its content and keeps what every model stored for it, its speech and its marks. Index that folder before you run `mm prune` or index the old one: both drop what is stored of a video that is gone. A copy is indexed like any other video as long as `mm index` can still see the first one. One move is not recognized: when another video now has the old name, as after swapping two names. Of two copies in different folders the index keeps the one that can be reached, for example while a drive is unplugged. When you then delete that one, the other is indexed again.

**Captions are paid for once.** They are stored apart from the index, by the content of the video, so a video that you rename or move keeps them, and so does one that you index again.

**Some videos can wait.** `--max-duration SECONDS` leaves longer videos out of one run, so that a few long takes do not hold up a folder of short clips. A later run without it indexes them. `--skip PATTERN` leaves videos out and removes them from the index if they are in it. It counts for that run only, so give it every time or put it into a profile.

**Recordings joined byte by byte are not indexed.** `cat a.ts b.ts` or `copy /b` makes a `.ts`, `.mts` or `.mpg` file in which the times start again or jump at the second recording, so the same second would mean one moment to the search and another to a clip. `mm status --errors` lists such a file. Index the recordings one by one, or join them with LosslessCut, which corrects the times. If only the joined file is left, this makes a new one with times that go on; it encodes picture and sound again:

```bash
ffmpeg -i joined.ts -vf setpts=N/FR/TB -af asetpts=N/SR/TB repaired.mp4
```

A `.ts` or `.mpg` file is refused as well when one of its times is wrong and it also has no new picture for over 10 seconds, because what follows would be read at the wrong second. Two cases are not noticed: recordings without sound of which the later one starts less than an hour after the first ends, because that looks like one picture held for long, and a later recording in another video format, of which nothing is indexed.

**Of two picture tracks in one file, only the first counts.** The index, the captions, `mm mark` and the clips all take the first track, and no clip holds the other.

**A damaged video is indexed up to the break.** `mm status --errors` lists it with the time from which it cannot be read. This works for MP4, MOV and MKV, which record how long the picture is. A cut-off AVI, FLV, MPG, TS or WMV file is not noticed, nor is a loss of less than a second at the very end.

**A damaged place in the middle of a video is left out.** `mm index` names it ("damaged from 12.0 s to 48.1 s"), and `mm status --errors` lists the video. A segment that lies wholly in such a place is not indexed and gets no caption, because the video only shows the last good picture there. A picture that is held on purpose, such as a slide, is indexed like any other. A place too short to hold a whole segment is not named. This works for MP4, MOV, MKV, TS and MPG; of a TS file, what follows more than 32 MB of damage is not read.

**Name the language that is spoken.** `--speech-language bg` tells Whisper that people speak Bulgarian; `en` is English. Without it, Whisper guesses one language for each video, and with short or noisy sound it often guesses wrong and writes nonsense. Put it into a [profile](../README.md#profiles) to have it on every run. Videos that already have speech keep it until they are indexed again, with `mm index --reindex` or another `--window`. Give the language then too.

**Speech is filtered.** Whisper invents words over music and can write one word over and over, so uncertain passages and such lines are dropped (`moment_miner/asr.py`). Change those limits only with an `mm eval` run before and after, and `mm index --reindex` between the two.

## Footage nobody has watched

To search, you have to know what to look for. `mm overview FOLDER` (`make overview`) shows it: one page, `overview.html`, with a few pictures for each day, each with its caption, the name of its video and the second. A picture without a caption shows what is said, in quotation marks.

- **A day has up to eight pictures,** fewer when there is little footage. With up to eight videos in a day, each of them has at least one, and the longest have more, of parts that look different. With more videos, the segments of the day that look alike form a group, and each group shows its most typical picture and says how many videos it stands for. In a video from one camera position the pictures look nearly the same.
- **The days are those of the camera's clock**, which can be wrong, and those of the file when the camera wrote no time. Phones usually write it in UTC, so a video from around midnight can be under the day before or after.
- **The pictures and the days are read from the videos,** so their drive has to be connected. Everything else comes from the index: no model runs, and nothing is sent or paid for.

## More like these

Some moments are easier to show than to describe. `mm search --example PROJECT.llc` takes the segments of a LosslessCut project and looks for moments like them in your other videos:

1. Search with words, and open a project that the search wrote in LosslessCut.
2. Delete the wrong segments, trim the right ones to the move itself, and export the project over the same file: *File > Export project (LLC)*.
3. `make search ARGS="--example <full path of the project>"`, with the same `OUT` when the first search had one. Repeat `--example` for more projects.

Nothing is read again, so the answer comes within seconds: an example shorter than a segment stands for the indexed segments that hold its middle, a longer one for those inside it. What a video looks like throughout is taken off first, so that the action counts and not the wall behind it. In a test on 17 videos, two of them of the same training, vaults of one of the two were the examples. With five of them, 6 to 7 of the first 10 segments held a vault, and with 15 or more 8 to 10; the words "parkour vault" found none of these vaults there, because most of their captions call them something else, and chance would give 2.

- **Give many examples, five or more.** A single one is a matter of luck.
- **It finds the kind of action, not the exact move:** vaults, but not only the kong vaults among them.
- **It works best on footage of the same day and place.** In other places it finds the same things, such as a bar or a ramp, more often than the same move. In a video of a few segments the place counts too, because there is little to tell it from the action.
- **The video of an example has to be indexed, and its file has to be there,** because it is recognized by its content.
- **The videos of the examples are not searched.** You went through them when you corrected the project, and their segments would take nearly all the first places, right or wrong. Clips that another program cut from them count as other videos: leave those out with `mm index --skip`.

Nothing is sent or paid for. The filters below work with examples too; words and `--rerank` do not.

## Still or moving shots

`mm search "…" --static` keeps only shots from a still camera, `--moving` only the others. Each segment stores the share of pixels that change between its frames, and below 0.35 it counts as still. `--static-max` moves that limit without a new index. The limit was set on the footage of one camera operator. A close-up that fills the picture reads like a moving camera.

## Only what the caption says

`mm search "…" --light sunny` keeps only the segments whose caption says so. Each part of a caption has such an option: `--who`, `--scene`, `--light` and the others that `mm search --help` lists, with the parts of your own [`axes.yaml`](captions.md#what-the-label-carries-and-how-to-change-it). Whole words are compared, so `--who man` does not find "a woman", but `--who woman` finds "a man and a woman". Several options have to fit together. A segment without a caption, or without that part, is left out.

## What it may write

Every file the tool writes passes one check, `moment_miner/guard.py`. It refuses to replace a video, and it refuses any path outside the data folder and the output folders you named. A clip, a project, a CSV file or a page is written under a name that starts with `.partial-` and renamed when it is complete. A `.partial-` file left by a crash is never indexed and can be deleted.

## What it sends

Indexing and search work on your machine. Only the paid commands send anything about your videos: `mm caption`, `mm process` with a budget, and `mm mark` send stills to Anthropic, or to OpenAI with a GPT model, `mm search --rerank` sends your search and the stored speech and captions of 20 segments to the company whose model it uses, `mm probe --ranker jev` sends your prompts and the captions to TypeSafe. `mm serve` and `make serve` answer only your own computer, unless you open them with `--host` or `LISTEN=`. The models are downloaded from Hugging Face, which later runs ask whether they have changed; each request names the versions of the libraries in use. The usage reports that the speech library, onnxruntime, sends to Microsoft by default are switched off.

## Models

The embedding model is behind one interface, `moment_miner/embeddings/base.py`. A new one must return vectors of length 1, because search relies on it.

| `--backend` | Model | |
|---|---|---|
| `siglip` | SigLIP2 base | the default. Looks at the 8 frames of a segment one by one and stores their average |
| `gemma` | EmbeddingGemma 2 | reads the 8 frames together, as a video. Finds more, but needs a graphics card |
| `mock` | none | for the tests |

Measured on 620 segments of public home videos (DiDeMo) with 281 search texts: with `gemma` the right moment was among the first ten for 77% of the texts, with `siglip` for 72%, and its rank was better (MRR 0.55 against 0.49). On a rented RTX 3090 `gemma` took 0.23 s a segment and `siglip` 0.03 s; on a laptop without a graphics card `gemma` took 200 s and `siglip` 14 to 18 s.

Each model has an index of its own in the data folder, so `mm index FOLDER --backend gemma` (`make index GPUS=--gpus=all ARGS="--backend gemma"`) leaves the one of `siglip` as it is. Captions and speech are stored once, for all models: what was added since a model's last run is found with it after its next `mm index`. Give the same `--backend` to every command that reads the index: `mm search`, `mm eval`, `mm serve`, `mm caption`, `mm mark`, `mm probe`. `mm locate` and `mm rotate-suggest` judge single frames, and that has only been tested with `siglip`.

Similar projects: [SentrySearch](https://github.com/ssrajadh/sentrysearch), [video-search-engine](https://github.com/AkashKumar7902/video-seach-engine), [VideoRAG](https://arxiv.org/abs/2502.01549).

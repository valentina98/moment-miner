# Shortening videos and freeing space

`mm shorten` turns hours of raw footage into what is worth keeping: a shorter version of each video that has good parts, and a list of the videos that could go. It deletes, moves and changes nothing.

```bash
mm index FOLDER
mm mark FOLDER --allow-paid --paid-budget-usd 1  # the only step that costs money
mm shorten FOLDER -o short  # one project per video, and the list
mm cut --join short/*-short*.llc -o short  # one shorter video per project
mm shorten FOLDER -o short  # lists the originals that now have a shorter version
```

`mm mark` asks a model once per video how good each part is, from 0 to 9 ([captions](captions.md#captioning-only-the-segments-worth-it)). `--footage` and `--keep`, or a profile, tell it what to look for in your footage. `mm shorten` only reads the stored scores, so you can run it as often as you like, also for another length.

With `make`, use the same `VIDEOS` and `OUT` each time, and cut one project after the other:

```bash
make mark VIDEOS=~/Videos ARGS="--allow-paid --paid-budget-usd 1"
make shorten VIDEOS=~/Videos OUT=short
for p in short/*-short*.llc; do make cut VIDEOS=~/Videos OUT=short PROJECT=$p ARGS=--join; done
make shorten VIDEOS=~/Videos OUT=short
```

## The shorter version

For `MVI_8460.MP4` it writes `MVI_8460-short.llc`, a LosslessCut project with only the best parts, at most half of the video together. `--percent 30` keeps less, `--percent 80` more; no video gets shorter than 10 seconds, and seconds in which nothing happens are left out even when the rest is shorter than you asked for. Each part gets one second of room before and after it, and parts at most two seconds apart become one. Two videos of the same name get `-short.llc` and `-short_2.llc`, and a space in a name becomes `_`, because `make` takes no path that holds one. `mm cut --join` then writes `MVI_8460-short.MP4` ([cutting](cutting.md#one-video-instead-of-clips---join)).

**Check the project in LosslessCut before you cut.** When you change the parts, [export the project over the same file](cutting.md).

How much the best parts hold was tested on four parkour videos with 48 cuts made by hand, with four to six answers of the model for each video:

| video | best 50% touches | worst answer | best 30% touches | worst answer |
| --- | --- | --- | --- | --- |
| 5 min, 9 cuts | 100% of the cuts | 100% | 100% | 100% |
| 16 min, 10 cuts | 100% | 100% | 98% | 90% |
| 30 min, 21 cuts | 90% | 86% | 80% | 76% |
| 5 min, 8 cuts | 90% | 88% | 62% | 38% |

So half is a good start, and at 30% a good moment can be missing. The model's answers vary, and `mm mark --force` asks again.

A project that is there is not written again, because it may hold your corrections. For another length or after `mm mark --force`, move it and its shorter version away first.

A video of which more than 90% would be kept stays as it is.

## The list

`free-space_<time>.txt` is written when at least one video could go. It holds, largest first:

1. **Nothing worth keeping found.** No part got a high score, and to a second question the model answered that the whole video can go. Three stills of each are in the folder of the same name.
2. **Originals with a shorter version.** Only when the file is byte for byte the one that `mm cut --join` made from the project of `mm shorten`, it is as long as its parts and plays to its end without errors, and it holds all that is worth keeping: every part of its project as it is now, the best parts for the `--percent` of this run, the moments of your labels, and the parts of a LosslessCut project of the video that lies beside it. A project that LosslessCut saved in its working directory is seen only when that is the folder of `-o`. The first run after a join plays each new file once, which takes a while.

The list only says what could go. Look at each video before you delete it, by hand.

These are never listed:

- a video with nothing worth keeping that you labelled (`<data>/labels.csv`, or `--labels FILE`), cut, or have a LosslessCut project of, beside it or in the folder of `-o`: you had a reason to work on it
- a shorter version itself, also after you moved it into the footage
- a video you protect with `--protect`, repeatable, in `.gitignore` syntax: a folder name (`family/`), a path in FOLDER (`trips/family/`) or a whole path, without `~`. A profile can hold patterns, and those on the command line add to them. The run says how many videos each pattern met, so that a misspelt one shows as 0:

```yaml
shorten:
  protect: [family/, wedding/]
```

- a video that was not judged whole: not marked yet, changed since it was indexed, or not readable to its end. The run names each with its reason.

A shorter version keeps the picture, the sound, the rotation and the recording date, but not a phone's location or the camera's timecode.

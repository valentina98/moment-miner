# Shortening videos and freeing space

`mm shorten` turns hours of raw footage into what is worth keeping: a shorter version of each video that has good parts, and a list of the videos that could go. It deletes, moves and changes nothing.

```bash
mm index FOLDER
mm mark FOLDER --allow-paid --paid-budget-usd 1  # the only step that costs money
mm shorten FOLDER -o short  # one project per video, and the list
mm cut --join short/*-short.llc -o short  # one shorter video per project
mm shorten FOLDER -o short  # lists the originals that now have a shorter version
```

`mm mark` asks a model once per video which seconds are worth keeping ([captions](captions.md#captioning-only-the-segments-worth-it)). `--footage` and `--keep`, or a profile, tell it what that means for your footage. `mm shorten` only reads the stored answer, so you can run it as often as you like.

With `make`, use the same `VIDEOS` and `OUT` each time, and cut one project after the other:

```bash
make mark VIDEOS=~/Videos ARGS="--allow-paid --paid-budget-usd 1"
make shorten VIDEOS=~/Videos OUT=short
for p in short/*-short.llc; do make cut VIDEOS=~/Videos OUT=short PROJECT=$p ARGS=--join; done
make shorten VIDEOS=~/Videos OUT=short
```

## The shorter version

For `MVI_8460.MP4` it writes `MVI_8460-short.llc`, a LosslessCut project with only the parts worth keeping. Each part gets one second of room before and after it, and parts less than two seconds apart become one. Open the project in LosslessCut to check it and to change the parts; then `mm cut --join` writes `MVI_8460-short.MP4` ([cutting](cutting.md#one-video-instead-of-clips---join)).

**Check the project before you cut.** The model's answers vary: for the same 16-minute video, identical requests kept between 40% and 93% of it. They rarely miss a good moment (242 of 246 cuts made by hand were touched, over 22 requests on 4 videos), so there is usually too much in a project, not too little. `mm mark --force` asks again; delete the project first, because one that is there is not written again.

A video of which more than 90% is worth keeping stays as it is.

## The list

`free-space_<time>.txt` is written when at least one video could go. It holds, largest first:

1. **Nothing worth keeping found.** Two separate questions to the model found nothing in the video. Three stills of each are in the folder of the same name.
2. **Originals with a shorter version.** Only when `mm cut --join` made it from the project of `mm shorten`, and the file is as long as its parts and plays from start to end. The first run after a join plays each new file once, which takes a while.

The list only says what could go. Look at each video before you delete it, by hand.

These are never listed:

- a video with nothing worth keeping that you labelled, or that has a LosslessCut project or a cut beside it: you had a reason to work on it
- a video in a folder you protect: `--protect family/`, a path or a pattern in `.gitignore` syntax, repeatable, or in a profile:

```yaml
shorten:
  protect: [family/, wedding/]
```

- a video that was not judged whole: not marked yet, changed since it was indexed, or not readable to its end. The run names each with its reason.

A shorter version keeps the picture, the sound, the rotation and the recording date, but not a phone's location or the camera's timecode.

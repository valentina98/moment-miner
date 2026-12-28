# Shortening videos and freeing space

`mm shorten` finds videos with a long part in which nothing is going on, and suggests a shorter version of each: the parts that are left. It also lists the videos that could go. `mm best` keeps only the best part of one video that you name. Neither deletes, moves or changes a video.

```bash
mm index FOLDER
mm mark FOLDER --paid-budget-usd 1
mm shorten FOLDER -o short
mm cut short/*-short*.llc -o short
mm shorten FOLDER -o short
```

Only `mm mark` costs money. `mm shorten` writes one project per video that can be shorter, and `mm cut` a clip of each part that is left. Both runs of `mm shorten` write [the list](#the-list) of videos that could go. The second run is only for freeing space: it checks the new clips, and the list then also names their originals.

With an OpenAI key, add `--model gpt-6-luna` to `mm mark`.

`mm mark` asks a model once per video in which parts nothing is going on ([captions](captions.md#captioning-only-the-segments-worth-it)). `--footage` and `--keep`, or a profile, tell it what to look for in your footage. `mm shorten` only reads the stored answers, so you can run it as often as you like.

With `make`, use the same `VIDEOS` and `OUT` each time, and cut one project after the other:

```bash
export VIDEOS=~/Videos
make mark ARGS="--paid-budget-usd 1"
make shorten OUT=short
for p in short/*-short*.llc; do make cut OUT=short PROJECT=$p; done
make shorten OUT=short
```

## The shorter version

Only a video with a part of 10 seconds or more in which nothing is going on gets one: the camera runs while people wait or walk to a place, or it films the ground. All other videos stay as they are.

For `MVI_8460.MP4` it writes `MVI_8460-short.llc`, a LosslessCut project with the parts that are left, each with one second of room at the cut. From it you get:

- **a clip of each part:** `mm cut`, as above
- **one video of all parts:** `mm cut --join`, which writes `MVI_8460-short.MP4` ([cutting](cutting.md#one-video-instead-of-clips---join)); with `make`, add `ARGS=--join`

Two videos of the same name get `-short.llc` and `-short_2.llc`, and a space in a name becomes `_`, because `make` takes no path that holds one.

**Check the project in LosslessCut before you cut.** When you change the parts, [export the project over the same file](cutting.md). The answers were tested on four parkour videos with 48 cuts made by hand, three answers for each video:

| video | left out | of the cuts made by hand |
| --- | --- | --- |
| 5 min, 9 cuts | 10 to 22 s | nothing is lost |
| 5 min, 8 cuts | 29 to 57 s | one loses 2 to 3 of its 21 s |
| 16 min, 10 cuts | 22 and 40 s, one answer refused | nothing is lost |
| 30 min, 21 cuts | 24 s | one loses 15 of its 35 s |

The answers vary a little, and `mm mark --force` asks again.

A project that is there is not written again, because it may hold your corrections. After `mm mark --force`, move it and its shorter version away first. The new project then gets the next number, `MVI_8460-short_2.llc`, so that what you cut from the first one stays known.

## Only the best part of one video

For a video that you know has a single good part, name that video:

```bash
mm best ~/Videos/MVI_8460.MP4 -o best
mm cut best/MVI_8460-best.llc -o best
```

With `make`, `SUB` is the video under `VIDEOS`: `make best SUB=MVI_8460.MP4 OUT=short`.

`mm best` takes one video, never a folder, and uses the best part that `mm mark` named, with one second of room at each end. In the test above it met one of the cuts made by hand in 7 of 11 answers, so check it in LosslessCut first. The clip never puts its original on the list below, because the rest of the video is not in it.

## The list

Every run of `mm shorten` writes `free-space_<time>.txt` beside the projects when at least one video could go. It holds, largest first:

1. **Nothing worth keeping found.** The model would leave out the whole video, and to a second question it answered again that the whole video can go. Three stills of each are in the folder of the same name; taking them costs every run a few seconds a video.
2. **Originals with a shorter version,** either one joined video or a clip of every part. Each file must be byte for byte the one that `mm cut` made from the project of `mm shorten`, be as long as its parts and play to its end without errors. Together they must hold every part of the project as it is now, the moments of your labels, the part in a project that `mm best` wrote for the video, and the parts of any LosslessCut project of the video that lies beside it or in the folder of `-o`. A project that you keep anywhere else is not seen. After `mm mark --force`, a shorter version whose project left out something that would be kept now does not count. Clips cut with `--no-smart` or `--re-encode` do not count, and neither does a project of which a part could not be cut: cut it again into another folder. When a shorter version holds less than `mm mark` would keep, because you made a part shorter in LosslessCut, the list says so behind the original. The first run after a cut plays each new file once, which takes a while; one with a fault is played in every run.

The list is for the owner of the videos, and it is no permission to delete anything. A model picked them and can be wrong, and it saw only pictures: nobody listened to what is said. So watch a video to its end, with its sound, before you delete it, by hand. Never let a script or an AI assistant delete what is on the list; its first lines say so too.

These are never listed:

- a video with two picture tracks: only the first is looked at and cut
- an original whose clips have no sound although it has some, or were cut before `mm rotate` turned it, or whose project by `mm best` or `mm shorten` lies in a folder that is not found, because you may have changed that project. If you deleted the folder yourself, make an empty one of that name. With `make`, use one `OUT` for `make best`, `make shorten` and `make cut`
- a video with nothing worth keeping that you labelled (`<data>/labels.csv`, or `--labels FILE`), cut, named to `mm best`, or have a LosslessCut project of, beside it or in the folder of `-o`: you had a reason to work on it. This also counts under the name and in the folder that the video had when `mm index` last saw it there, and after another program changed the file, for example its title. A video that got a new name and a change inside between two runs of `mm index` is a new one for `mm`, so index after a rename. When that folder is not found, because it was renamed or its drive is away, the video can be listed, and the list says so beside it
- a clip or a joined video that `mm cut` wrote, also after you moved it into the footage
- a video you protect with `--protect`, repeatable, in `.gitignore` syntax: a folder name (`family/`), a path in FOLDER (`trips/family/`) or a whole path, without `~`. A profile can hold patterns, and those on the command line add to them. The run says how many videos each pattern met, so that a misspelt one shows as 0:

```yaml
shorten:
  protect: [family/, wedding/]
```

- a video that was not judged whole: not marked yet, changed since it was indexed, or not readable to its end. The run names each with its reason.

A shorter version keeps the picture, the sound, the rotation and the recording date, but not a phone's location, the camera's timecode or an iPhone's spatial sound, which is a second track beside the stereo one.

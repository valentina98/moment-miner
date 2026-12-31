# Cutting clips

`mm search` writes a LosslessCut project per video, with each hit widened by one second on both sides (`--pad`). `--before` and `--after` set one side only: `mm search "backflip" --after 4` keeps what comes after the flip. `mm cut` cuts exactly what the project says and adds nothing. It takes projects saved in LosslessCut too, and leaves out what LosslessCut would not export: segments you switched off, and markers.

**To look through the hits without opening each project, add `--clips`:** `mm search "waterfall" --clips` also writes a small clip of each hit beside the projects, best hit first, named like the clips of `mm cut` with `-preview` at the end. The first one can be watched while the others are made; from 4K footage that takes two to three times as long as the clips play. They are 640 pixels on the longer side and not for editing: a clip can begin or end a frame off, and unlike `mm cut` nothing is checked for damage. After Ctrl+C, the same command with the same `-o` folder makes only the clips that are missing and names those that were there already. With `make`, name the footage folder too: `make search Q="waterfall" VIDEOS=~/Videos ARGS=--clips`.

**After changing a project in LosslessCut, export it over the same file:** *File > Export project (LLC)*. LosslessCut also saves by itself, but as `<video>-proj.llc` beside the video or in its working directory, and `mm cut` cuts the file you name. An exported project holds only the video's name, not its folder. A project that `mm` wrote is still cut from its own video, which the index knows by its content, as long as the project lies where it was written. For one that you started in LosslessCut, `mm cut` takes the indexed video of that name, when the index holds just one.

A clip is named `<video>-<from>-<to>`, as LosslessCut names it, with the rank of the hit in front: `02_2M4A8050-00.01.12.345-00.01.20.678.MP4`. So a folder sorts best match first. A clip that fails, a clip whose name is taken or a project that cannot be read does not stop the rest.

**A part in the missing end of a half-copied video is refused:** copy the video again.

## Which cut to use

| | Start and end | What is encoded again |
|---|---|---|
| default | on the exact frame | only the frames around the two cuts |
| `--no-smart` | up to one keyframe distance early, a few frames late | nothing |
| `--re-encode` | on the exact frame | the whole clip |

A copied stream can only begin on a keyframe, which can be a second before the cut you asked for. It also cannot stop on an exact frame, because a video stores some frames after later ones that they depend on. The default cut therefore encodes the frames next to the two cuts again, at near-lossless quality, and copies everything between them unchanged. The code for this comes from [smartcut](https://github.com/skeskinen/smartcut) 1.7 (MIT licence) and lies in `moment_miner/smartcut/`.

Some cameras write H.264 with keyframes that depend on the frames before them (open GOP). The default cut then encodes everything up to the next full keyframe again, which can be the whole clip.

An AVI file does not store when its H.264 frames are shown, so the default cut refuses it. Use `--re-encode` there.

The default cut also refuses H.264 video with RGB color, which some screen recorders can write. `--no-smart` keeps the RGB; `--re-encode` changes it to YUV 4:4:4. Many players cannot show either of them.

The default cut and `--join` also refuse most videos from DVDs and TV (MPEG-2), DivX and Xvid videos (MPEG-4 Part 2 with B-frames), WebM videos in VP8, and some H.265 videos with an open GOP. Use `--re-encode`, for the first three with `--codec h264`.

The size of the picture can change in the middle of a video, as in a TV recording. `--re-encode` gives each clip the size of its own part. The default cut refuses a part that has another size than the video's start. Both refuse a part in which the size changes, and the error says when, so that you can cut the parts before and after that on their own. `--no-smart` copies the picture as it is.

A screen recording can show one frame for minutes, until something changes. A clip that starts or ends in that time shows the frame there too.

After every default or `--re-encode` cut, `mm cut` checks that the picture begins and ends when it should. A clip that fails is not kept, and an error is shown. A clip across a damaged place is refused with every way of cutting when more than about a tenth of a second of the picture is lost there; only for the first and the last pictures of a file it is half a second. A clip that begins behind such a place and before the next keyframe is refused too, because its first pictures would be smeared. The error names the place, up to where the picture is whole again, so that you can cut the parts before and after it; some default cuts only say to use `--re-encode`, which then names it. What is noticed is a picture that is missing, not one that is there but smeared, so look at the clips of a damaged video. To check a cut, compare its frames with the source. A clip can be several frames out and still have the right length.

**A smeared picture:** when a damaged picture is still there, the clip is written, and `mm cut` says at which times of the video that is. The picture can be smeared from a few pictures before each of them up to the next keyframe. It looks for that when the parts of a clip are 30 seconds long or less together, with `--re-encode` also in a longer one if ffmpeg complained while it encoded, and with `--no-smart` never. ffmpeg does not notice every damaged picture, so a clip without this message can still be smeared. Nothing is said when only a single picture is smeared that no other is made from, nor of a video in another format than H.264, MPEG-2 or MPEG-4, such as H.265 or AV1, because ffmpeg does not report it there.

**Clips of H.265 videos for an iPhone or a Mac:** cut them with `--re-encode`, or with `--no-smart` when the video itself plays there. In a default clip and with `--join`, the frames at the two cuts have other decoder settings than the copied ones, so the clip carries the tag `hev1`, and Apple's players ask for `hvc1`.

An iPhone can store spatial sound as a second track beside the stereo one, in a format that ffmpeg cannot read. Every cut leaves that track out, and `mm cut` says so.

`--no-smart` is the fastest and changes no byte of the picture. Use it when an extra second at the start does not matter.

## One video instead of clips: `--join`

`mm cut PROJECT.llc --join` writes all the parts of a project one after the other into one video, named after the project: `2M4A8050-kong-vault.llc` becomes `2M4A8050-kong-vault.MP4`. A project with the name of its video, `2M4A8050.llc`, becomes `2M4A8050-joined.MP4`. With `make`: `make cut PROJECT=… ARGS=--join`.

The parts follow each other as in the source, whatever their order in the project, and where two overlap the moment is in the video once. Every part is cut like the default clip, on the exact frame, so `--join` goes with neither `--no-smart` nor `--re-encode`. When one part cannot be cut, nothing is written.

A part that starts or ends between two frames does so at the next one, picture and sound together, so that the video keeps the frame rate of its source. Beside a frame that is shown for clearly longer than the others, as in a screen recording or where a phone's frame rate drops in the dark, the times stay as asked.

Picture, sound, rotation, also one [set with `mm rotate`](rotating.md), and recording date are kept. The rest of what a camera stores beside them, such as the timecode or a phone's location, is not, also in the default clips.

## Changing the clip: `--re-encode`

Use it for a clip that has to be smaller or in another format. Every setting you leave out stays as in the source. Sound that the clip's file cannot hold is converted, and a clip in another codec becomes an `.mp4` where the source's kind of file cannot hold it. Subtitles are left out, and `mm cut` says so.

| Option | What it sets |
|---|---|
| `--size 1920x1080` | the frame size |
| `--codec h264`, `h265` or `prores` | `h264` for phones and the web: an `.mp4` with 8 bits a color, an even width and height, and AAC, MP3 or Opus sound; `h265` for smaller files; `prores` for editing, a `.mov`. A clip from a WebM file needs one of them |
| `--crf 18` | constant quality in place of the source's bitrate; lower is better and bigger, 18 looks lossless |
| `--fps 25` | the frame rate |
| `--no-audio` | no sound |

A clip from an interlaced video, as older camcorders and TV record, stays interlaced. With `--codec h265`, `--size` or `--fps` it is deinterlaced, because the two halves of a frame would be mixed or shown in the wrong order. An interlaced H.265 video, as some TV channels send, can only be cut with `--no-smart`, so its parts cannot be joined.

A smaller frame alone does not make a smaller file, because the bitrate stays: add `--crf`. Timecode and creation time are kept. It is slow: 1.8 seconds of 4K took 40 seconds on a laptop CPU.

## Finding the cut: `mm locate`

Search says which 8 seconds are worth a look. `mm locate` says where inside a video the action starts and ends. It scores the video frame by frame against the query and needs no new index.

```bash
mm locate -q "kong vault over an obstacle" -v footage/src/2M4A2407.MP4 --fps 5
mm locate --labels footage/labels.csv --videos footage/src -o curves
```

The second form runs every row of a labels file. `-o` writes `locate.html`, a page with the score curves, into that folder. `--fps` sets how many frames a second are scored.

| `--locator` | What it picks |
|---|---|
| `maxsub` (default) | the stretch of frames that together score highest above the video's average; the length follows from the action |
| `window` | the best stretch of exactly `--duration` seconds |

`maxsub` compares with the average of the video, so it works best when the action is a small part of it. The scores themselves say little; only their shape over time counts.

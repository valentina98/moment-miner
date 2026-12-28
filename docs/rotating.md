# Videos that lie on their side

A camera held upright can store a video that does not say so. Every player then shows it lying on its side, and so do the clips cut from it. Such a video is also harder to find by its picture: in a test with 99 clips, a search for what a clip shows had it among the first ten hits in 97% of the cases, and in about 79% after the clips were laid on their side.

`mm` can use such a video upright without changing its file. How far to turn it is kept in the data folder.

```bash
mm rotate-suggest ~/Videos -o turn
mm rotate turn/rotate.csv
mm index ~/Videos
```

1. `mm rotate-suggest` looks at three stills of each indexed video. It writes `rotate.csv`, and a picture for each video in it: above as the file shows it, below as it would be turned. It costs no money and changes nothing.
2. Look at the pictures and delete the lines of `rotate.csv` that are wrong. Then `mm rotate` sets what is left.
3. The next `mm index` reads these videos again, because search compares pictures. Captions are kept, and nothing is bought.

With `make`, `SUB` is the folder or video under `VIDEOS`: `make rotate-suggest OUT=turn`, `make rotate LIST=turn/rotate.csv`, or for one video `make rotate SUB=2M4A8248.MP4 ARGS="--by 90"`.

From then on search, new captions, pictures and `mm locate` use the videos upright, and so do the clips of `mm cut`.

**Check every line.** On 106 clips of one camera, the model named 6 of the 7 that lay on their side, all with the right turn, and also 3 that were upright: a boat and two pairs of hands, filmed from above. It does not look for videos that stand on their head.

**One video by hand,** for one that was not suggested, or to correct one:

```bash
mm rotate ~/Videos/2M4A8248.MP4 --by 90
mm rotate ~/Videos/2M4A8248.MP4 --by 0
```

`--by` counts clockwise from how other players show the video. `0` takes back what was set. In the list, the column `rotate` means the same.

You can give a list again, for example after the data folder was lost. The column `file_says` holds what the file itself said when the list was made. When that has changed since, `mm rotate` leaves the video as it is and says so.

## When the file is corrected later

Another program can write the right rotation into the file itself. The file can keep its size then, and even its date. So `mm` does not go by these: each time it uses a turned video, it reads what the file itself says. If that is no longer what it was when you ran `mm rotate`, the file counts, and the video is not turned twice.

The next `mm index` says so and forgets what was set. When the video looks the same as before, nothing is indexed again. But when the file has a new date and its first or last megabyte was changed, it counts as [changed](how-it-works.md#indexing): it is indexed as a new one, and its captions and what `mm mark` said have to be bought again.

What was set is also forgotten, with the same message, when such a changed file was not corrected, for example when a program trimmed it. A title or a date that a program wrote into an MP4 or a MOV [does not count as such a change](how-it-works.md#indexing). Another video can have taken the name, so `mm` does not turn it unasked: run `mm rotate` for it again.

## In the clips

- The default cut, `--no-smart` and `--join` write the rotation into the clip and encode nothing for it.
- `--re-encode` turns the picture itself, and `--size` is the size after turning.
- AVI, FLV, MPEG, MPEG-TS and WMV files cannot say how they are turned. `mm cut` then writes no clip and says so; use `--re-encode --codec h264`.
- A file that says that its picture is mirrored, as some phones write for the front camera, cannot be turned; `mm rotate` says so.
- LosslessCut shows the original as its file says, so lying on its side. The cuts you make there are right all the same.

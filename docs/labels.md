# Labelling moments for `mm eval`

`mm eval` searches for each labelled moment and counts it as found when a hit overlaps it. The labels are yours, written by hand: a file made by a model would measure whether two models agree.

## Adding labels

`mm annotate` asks for them one by one, while you watch the video in any player. `--template` starts a new file with a list of queries for one kind of footage: `parkour`, `wedding`, `concert`, `conference` or `travel`.

```text
$ mm annotate footage --template parkour
created /home/me/.mm_data/labels.csv from template 'parkour'
videos:
  [1] 2M4A2341.MP4
  [2] 2M4A2377.MP4
query (empty to finish): kong vault over an obstacle
video [1-2]: 2
start (M:SS or seconds): 0:04
end   (M:SS or seconds): 0:09
added (1 this session)
```

In Docker: `make annotate VIDEOS=footage TEMPLATE=parkour`, then `make eval`.

The file is a CSV that any editor opens:

```csv
query,category,video,start,end
backflip,flips,2M4A2341.MP4,0:04,0:09
kong vault over an obstacle,PK,2M4A2407.MP4,0:02,0:06
kong vault over an obstacle,PK,2M4A2407.MP4,0:12,0:16
```

- `query`, `video`, `start` and `end` are needed. Other columns, such as `category`, are kept and ignored.
- Every occurrence of a query gets its own row.
- Rows without a video or a time are skipped, so the unused queries of a template can stay.
- A CSV has no comments: a line that begins with `#` is read as a row.
- A video goes by its file name. When two have the same, name the folder too, such as `2026/C0001.MP4`: `mm annotate` writes it so by itself, and `mm eval` stops at a name that fits two indexed videos.

`mm eval --labels other.csv` scores another file. The output names the file it scored.

## Labels that give an honest score

- **Label every moment that matches a query.** A hit on a moment you left out counts as wrong and pushes the labelled ones down. Drop a query whose moments you cannot list completely.
- **Start just before the action and end just after.** A second or two does not matter, because an overlap counts as found.
- **Mix the kinds of moments:** single actions, falls and failures, people talking to the camera, and the same thing asked in two or three ways.
- **Prefer queries with one or two true moments.** They show best whether search tells moments apart. 15 to 20 queries over 30 minutes or more give stable numbers.

These labels say whether search found the moment. They cannot say whether a cut is tight: for `mm locate`, draw a separate file with the borders of the action itself.

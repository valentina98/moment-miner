# Probing a caption set with your own prompts

`mm eval` scores the label set: twelve rows with ground truth, recall@10 and MRR. It answers whether search finds the moments someone already marked.

`mm probe` answers the other question — whether the words you would actually type find the moment. There is no ground truth for that, so it prints hits to read rather than a number to quote.

```bash
make probe VIDEOS=footage/src PROMPTS=prompts.txt RANKER=laya K=3
```

`make probe` always passes `AXIS`, `RANKER` and `K`, so a `config.yaml` in the data folder does not change these three. `PROMPTS` is one prompt per line, relative to the repo rather than to `VIDEOS`, which often points at an external drive. It reads the captions that search reads, for the segments in the index. `ARGS="--captions NAME"` reads a whole caption set instead, one written with `mm caption --caption-set NAME` (`mm status` lists them).

```
Pull-ups
  0.850  MVI_0412.MP4 00:01:36 - 00:01:44  pull-up on bar
  0.840  MVI_0398.MP4 00:00:04 - 00:00:12  pull-ups on horizontal bar
```

## Why it scores one axis

A caption carries the axes its prompt asks, five in each shipped prompt, and a query constrains only the ones it names. Two of them — `scene` and `light` — rarely change within a clip, so most windows of one repeat them; scoring the joined caption drowns the one part that varies. `--axis action` compares like with like. Measured on a 131-segment corpus: mean word overlap between windows of the same clip is 0.44 for the whole caption and 0.24 for the action alone.

## The rankers

| ranker | what it is | cost |
| --- | --- | --- |
| `mock` | word overlap | none; a baseline that must be beaten |
| `laya` | a 421M decision model, Apache-2.0, run locally on CPU | CPU time, about a second per segment |
| `jev` | a hosted decision model, same typed questions | metered, one request per prompt and segment; needs `TYPESAFE_API_KEY` in `.env` (see `.env.example`) and `ARGS="--paid-budget-usd 1"`, and stops at that budget |

Both classifiers answer a typed yes/no question per segment and return a calibrated probability, which is why a query can match a caption that shares none of its words. Word overlap cannot: on this corpus `Descent` scores 0.000 against every segment because no caption uses the word, and `Pull-ups` scores 0.500 against the caption `pull-up on bar`, its `pull` matching and its `ups` not. A query that happens to share its words does fine without a classifier -- `Pull-ups` scores 1.000 against `pull-ups on bar` -- which is why the baseline has to be run, not assumed.

**Neither classifier is wired into `search`.** They are instruments here. Offering one in the product is a separate decision, and for the hosted one it is also a decision about a paid dependency.

## Writing prompts worth probing

Write what you would type, before looking at any caption. A prompt fitted to the captions measures agreement rather than retrieval. Keep some that name only an action, some that name a place, and some about absence — "an empty shot with no people in it" is a `who` query, and it fails against text search, which ranks captions containing *people* at the top.

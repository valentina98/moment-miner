import os
import time
from collections import defaultdict
from pathlib import Path

from .batches import Batches
from .captions import (
    CaptionBackend,
    search_fields,
    DEFAULT_SET,
    CaptionCache,
    DEFAULT_STILLS_PER_SECOND,
    MAX_STILL_SIDE,
    MissingCaptionCredentials,
    SAME_END_S,
    still_times,
)
from .embeddings.base import EmbeddingBackend
from .ffbin import FFmpegTimeout
from .frames import FRAME_H, FRAME_W, extract_stills, extract_windows
from .guard import WriteRefused
from .hostpaths import on_host
from .manifest import Manifest
from .marks import (COLS, MAX_GRIDS, NOTHING_PROMPT, PROMPT, TILE_W, MarkStore, ask,
                    kept_numbers, sections)
from .marks import still_times as mark_times
from .motion import moving_fraction
from .probe import last_frame_end, probe
from .store import AxisStore, SegmentStore

DEFAULT_WIN = 8.0
DEFAULT_STRIDE = 4.0
DEFAULT_FRAMES_PER_WINDOW = 8
# The last frame of a whole file can end a little before the length its
# container gives; a gap longer than this is a break.
BREAK_S = 0.5


def index_settings(
    backend_name: str,
    win: float = DEFAULT_WIN,
    stride: float = DEFAULT_STRIDE,
    frames_per_window: int = DEFAULT_FRAMES_PER_WINDOW,
) -> dict:
    """Everything an index depends on, as `Manifest` records it per video.

    The raster is read from `frames` rather than taken as an argument because
    nothing passes one: it is a constant of the embedding processor's input
    size, and recording it is how a change to that constant reaches an index
    already on disk.
    """
    return {
        "win": win,
        "stride": stride,
        "frames_per_window": frames_per_window,
        "frame_w": FRAME_W,
        "frame_h": FRAME_H,
        "backend": backend_name,
    }


def windows(duration: float, win: float = 8.0, stride: float = 4.0):
    """Cut a video into overlapping segments, stepping forward from 0.

    Windows start at 0 and step forward one stride at a time for as long as a
    whole window fits. Segment starts are therefore multiples of the stride,
    and which segment holds a timestamp can be read off without knowing the
    clip's duration.

    The tail needs its own case, the way the caption sampler needs one for
    spans under a stride. An unguarded forward walk emitted a segment wherever
    any video remained, so a 4.04 s clip produced a second segment covering
    4.00-4.04: forty milliseconds, indexed and searchable as a full row, and
    captioned at full price by a caption pass. Measured 2026-09-06, a third of the local index
    and 40% of footage/cuts/ were such fragments, each a duplicate of the tail
    before it.

    So a leftover under half a stride stretches the last segment forward to the
    video's end, and a larger leftover gets its own full-length segment ending
    there. Either way every segment is full length and the video's final frame
    is inside one.

    Rewritten 2026-09-08 from an end-anchored backward walk, which produced the
    same spans for every duration the tests pin but read backwards and put the
    special case at the head. Valya's call: the forward walk is what a reader
    expects.
    """
    if duration <= win:
        yield 0.0, duration
        return
    spans, t = [], 0.0
    while t + win <= duration:
        spans.append((round(t, 6), round(t + win, 6)))
        t += stride
    tail = duration - spans[-1][1]
    if tail > 0:
        if tail < stride / 2:
            # Stretching costs a longer segment; adding one costs a near
            # duplicate -- that made 4.9% of all segments redundant.
            spans[-1] = (spans[-1][0], duration)
        else:
            spans.append((round(duration - win, 6), duration))
    yield from sorted(set(spans))


def _unreadable_from(path: str, info: dict, full: list[tuple[float, float]],
                     short: list[tuple[float, float]]) -> float | None:
    """The second from which the picture cannot be read, or None when it can be
    to its end, or when the file does not say how long the picture is. `full` are the spans that gave all their frames, `short` those
    that gave fewer or none.

    A short span alone is no break: sound that outlasts the picture leaves
    spans without frames, and a seek can lose a few. So the file is decoded
    around each one, up to the first where the frames stop.
    """
    for t0, t1 in sorted(short):
        if t0 >= info["video_duration"]:
            break
        before = max((span for span in full if span[0] < t0), default=(0.0, 0.0))
        # A second past the span, so that a break at its very end shows too.
        end = min(info["video_duration"], t1 + 1)
        try:
            stop = last_frame_end(path, before[0], end, info["start_time"])
        except (FFmpegTimeout, ValueError):
            stop = None
        if stop is None:  # not even ffprobe can read on from there
            stop = before[1]
        if stop < end - BREAK_S:
            return stop
    return None


def index_pending(
    manifest: Manifest,
    store: SegmentStore,
    backend: EmbeddingBackend,
    use_asr: bool = True,
    asr_model: str = "small",
    win: float = DEFAULT_WIN,
    stride: float = DEFAULT_STRIDE,
    frames_per_window: int = DEFAULT_FRAMES_PER_WINDOW,
    captions: CaptionCache | None = None,
    axis_store: AxisStore | None = None,
    folder=None,
    failed: dict[str, str] | None = None,
    max_duration: float | None = None,
    kept: set[str] = frozenset(),
    gone: set[str] = frozenset(),
    log=print,
    progress=None,
) -> dict:
    """Embed the pending videos. Buys no caption: a segment whose caption is
    in `captions` takes it from there. `progress(1)` is called once per window
    read, readable or not.

    `failed` maps the paths whose probe already failed in this run (the
    ETA estimate's) to the error; they are marked failed without a second
    wait on the same hung probe, and the next run retries them.

    When a video fails and no known video under `folder` can be found any more,
    the drive is gone: the run stops there, and `not_found` counts the videos
    left, which stay pending.

    A video longer than `max_duration` seconds is left pending, so a run
    without the limit indexes it, and so is one whose id is in `kept`: by id,
    because identical files share their segments. `gone` holds the paths that
    were not found before this run began; they are left as they are."""
    counts = {"indexed": 0, "errors": 0, "segments": 0, "too_long": 0,
              "partly_unreadable": 0, "not_found": 0, "speech_failed": 0}
    settings = index_settings(backend.name, win, stride, frames_per_window)
    failed = failed or {}
    videos = []
    for row in manifest.pending(settings, folder):
        if row["id"] not in kept and row["path"] not in gone:
            videos.append(row)
    for i, row in enumerate(videos, 1):
        vid, path = row["id"], row["path"]
        t_start = time.time()
        try:
            try:
                if path in failed:
                    raise RuntimeError(failed[path])
                info = probe(path)
            except Exception:
                log(f"[{i}/{len(videos)}] {on_host(path)}")
                raise
            duration = info["duration"]
            if max_duration is not None and duration > max_duration:
                log(f"[{i}/{len(videos)}] {on_host(path)} ({duration:.1f}s): "
                    f"longer than --max-duration {max_duration:g}s, left out")
                counts["too_long"] += 1
                continue
            log(f"[{i}/{len(videos)}] {on_host(path)} ({duration:.0f}s): "
                f"{manifest.why_pending(row, settings)}")
            if duration <= 0:
                raise RuntimeError("the file does not say how long it is, as after a recording "
                                   "that broke off; a copy made with ffmpeg does")
            # Without a sound track there is nothing to add later either.
            unheard = None
            if use_asr or not info["has_audio"]:
                try:
                    _add_transcript(manifest, row, info, asr_model)
                except Exception as e:
                    unheard = f"{type(e).__name__}: {e}"
                    log(f"    speech left out: {e}")
            rows, full, short = [], [], []
            unreadable = 0
            spans = windows(duration, win, stride)
            for t0, t1, frames in extract_windows(
                path, spans, n=frames_per_window, win=win
            ):
                if progress:
                    progress(1)
                got = 0 if frames is None else len(frames)
                (short if got < frames_per_window else full).append((t0, t1))
                if not got:
                    # A truncated file stops yielding from its last good packet
                    # on; everything before it is still worth indexing.
                    unreadable += 1
                    continue
                seg_id = f"{vid}:{t0:.1f}"
                text = manifest.transcript_between(vid, t0, t1)
                rows.append({
                    "id": seg_id,
                    "video_id": vid,
                    "path": path,
                    "t0": t0,
                    "t1": t1,
                    "text": text,
                    "vector": backend.embed_segment(frames),
                    # Measured here because the frames are already decoded;
                    # extraction is ~20% of index time and a second pass
                    # would pay it again. Only the raw value is kept.
                    "motion": moving_fraction(frames),
                })
            if not rows:
                raise RuntimeError(f"no readable windows ({unreadable} failed)")
            broken_at = _unreadable_from(path, info, full, short)
            # A drive that drops out looks like a file that breaks off, and a
            # video marked done is not read again.
            now = os.stat(path)
            if (now.st_size, now.st_mtime) != (row["size"], row["mtime"]):
                raise RuntimeError("the file changed while it was read")
            if captions is not None:
                _fill_captions(manifest, captions, axis_store, path, rows)
            manifest.forget_settings(path, backend.name)
            store.delete_path(path)
            store.add(rows)
            store.delete_copies(vid, path)
            manifest.mark_done(path, duration, settings, broken_at)
            if unheard:
                manifest.speech_failed(vid, unheard)
                counts["speech_failed"] += 1
            counts["indexed"] += 1
            counts["segments"] += len(rows)
            note = f" ({unreadable} unreadable skipped)" if unreadable else ""
            if broken_at is not None:
                counts["partly_unreadable"] += 1
                note += f"; cannot be read from {broken_at:.1f} s on"
            log(f"    {len(rows)} segments in {time.time() - t_start:.1f}s{note}")
        except WriteRefused:
            raise
        except Exception as e:
            log(f"    ERROR: {e}")
            if _drive_gone(manifest, folder):
                counts["not_found"] = len(videos) - i + 1
                break
            manifest.mark_error(path, failed.get(path) or f"{type(e).__name__}: {e}")
            counts["errors"] += 1
    if counts["segments"]:
        store.rebuild_fts()
        if axis_store is not None:
            axis_store.compact()
    return counts


def _drive_gone(manifest: Manifest, folder) -> bool:
    return not any(os.path.exists(p) for p in manifest.paths(folder))


def _add_transcript(manifest: Manifest, row, info: dict, asr_model: str) -> int:
    """Store what is said in a video; returns the number of lines."""
    lines = []
    if info["has_audio"]:
        from .asr import transcribe

        lines = transcribe(row["path"], model_size=asr_model)
    manifest.add_transcript(row["id"], lines)
    return len(lines)


def add_speech(manifest: Manifest, videos: list, folder=None, asr_model: str = "small",
               log=print) -> dict:
    """Transcribe `videos` of `folder`, all indexed without speech.
    `refresh_segments` then puts the words into their segments, whose vectors
    stay as they are. A drive that is gone ends it, see `index_pending`.

    One that fails stays marked as indexed, because a failed video is embedded
    again; without a transcript it comes back in the next run."""
    counts = {"spoken": 0, "wordless": 0, "errors": 0, "not_found": 0}
    for i, row in enumerate(videos, 1):
        t_start = time.time()
        log(f"[{i}/{len(videos)}] {on_host(row['path'])} ({row['duration']:.0f}s): adding speech")
        try:
            lines = _add_transcript(manifest, row, probe(row["path"]), asr_model)
        except Exception as e:
            log(f"    ERROR: {e}")
            if _drive_gone(manifest, folder):
                counts["not_found"] = len(videos) - i + 1
                break
            manifest.speech_failed(row["id"], f"{type(e).__name__}: {e}")
            counts["errors"] += 1
            continue
        counts["spoken" if lines else "wordless"] += 1
        log(f"    {lines} lines of speech in {time.time() - t_start:.1f}s")
    return counts


def _take_caption(manifest: Manifest, row: dict, axes: dict) -> bool:
    """Put a caption into its segment's row; False if the row holds it already."""
    caption, own = search_fields(axes)
    text = f"{manifest.transcript_between(row['video_id'], row['t0'], row['t1'])} {caption}".strip()
    if text == row["text"] and all(row.get(a) == v for a, v in own.items()):
        return False
    row.update(own, text=text)
    return True


def _fill_captions(manifest: Manifest, cache: CaptionCache, axis_store: AxisStore | None,
                   path: str, rows: list[dict]) -> list[dict]:
    """Put the stored captions of one video into its segments' rows and into
    `axis_store`; returns the rows this changed, which are not written here."""
    axis_rows, changed = [], []
    for r in rows:
        axes = cache.get(r)
        if axes is None:
            continue
        if _take_caption(manifest, r, axes):
            changed.append(r)
        axis_rows.append({"id": r["id"], "path": path, "t0": r["t0"], "t1": r["t1"], **axes})
    if axis_store is not None:
        # Without a caption for these spans, the video's axes belong to the
        # segments another model shows and stay.
        axis_store.delete_path(path, keep_video=None if axis_rows else rows[0]["video_id"])
        axis_store.add(axis_rows)
    return changed


def refresh_segments(manifest: Manifest, store: SegmentStore, cache: CaptionCache | None,
                     axis_store: AxisStore, folder) -> int:
    """Put the captions and the speech stored since into the segments of the
    videos under `folder` that lack them, and their axes back into `axis_store`:
    every embedding model shares the three, so a run with another one changes
    them. Returns how many segments changed."""
    if not store.count():
        return 0
    held = defaultdict(dict)
    for a in axis_store.all():
        held[a["path"]][a["id"], a["t1"]] = a
    n, axes_changed = 0, False
    for path, rows in _indexed_videos(manifest, store, folder, lambda *_: None,
                                      copies=True).items():
        changed = []
        if cache is not None:
            captioned = {(r["id"], r["t1"]) for r in rows if cache.get(r) is not None}
            stale = bool(captioned) and captioned != set(held[path])
            axes_changed |= stale
            changed = _fill_captions(manifest, cache, axis_store if stale else None, path, rows)
        for r in rows:
            # A text stays when what follows the speech, or all of it when no
            # speech is stored, may be a caption whose captions.db is gone.
            speech = manifest.transcript_between(r["video_id"], r["t0"], r["t1"])
            if not r["text"].startswith(speech):
                caption, _ = search_fields(held[path].get((r["id"], r["t1"]), {}))
                r["text"] = f"{speech} {caption}".strip()
                changed.append(r)
        store.set_texts(changed)
        n += len(changed)
    if n:
        store.rebuild_fts()
    if axes_changed:
        axis_store.compact()
    return n


def _indexed_videos(manifest: Manifest, store: SegmentStore, folder, log, copies=False) -> dict:
    """{path: its segment rows} for the indexed videos under `folder`, or for
    the one video it names; a video waiting for `mm index` is left out. With
    `copies`, also for the identical files elsewhere that hold the segments of
    a video under `folder`."""
    # The index holds a video under its folder's real path and its own name,
    # link or not, so only a folder is resolved whole.
    named = Path(folder)
    one_video = not named.is_dir()
    target = str(named.parent.resolve() / named.name if one_video else named.resolve()).rstrip(os.sep)
    ids = {manifest.video(p)["id"] for p in manifest.paths(folder)} if copies else ()
    by_path = defaultdict(list)
    for r in store.segments():
        if (r["path"] == target or r["path"].startswith(target + os.sep)
                or r["video_id"] in ids):
            by_path[r["path"]].append(r)
    if one_video and not by_path:
        # The store keeps one copy of a file's content, under the path it was
        # indexed at last, so the same video at a second path is not held there.
        raise RuntimeError(f"{on_host(target)} is not in the index under this path; "
                           "`mm index` its folder first, or name the path its "
                           "content was last indexed under")
    # A video waiting for `mm index` still has the rows of its last indexing,
    # which a changed file no longer matches: captioning them from the file
    # would pay for captions of the wrong frames. It can wait for this model
    # alone, when another one has indexed the changed file.
    for path, rows in list(by_path.items()):
        video = manifest.video(path)
        if video and (video["status"] != "done" or video["id"] != rows[0]["video_id"]):
            del by_path[path]
            log(f"{on_host(path)}: waits for `mm index`, left out")
    return by_path


def _spent(backend: CaptionBackend) -> str:
    return f", ${backend.spent_usd:.4f} spent so far" if backend.spent_usd else ""


def caption_indexed(
    manifest: Manifest,
    store: SegmentStore,
    caption_backend: CaptionBackend,
    folder,
    data_dir=None,
    caption_set: str = DEFAULT_SET,
    axis_store: AxisStore | None = None,
    stills_per_second: float = DEFAULT_STILLS_PER_SECOND,
    force: bool = False,
    only_marked: bool = False,
    batch: bool = False,
    drop_batch: tuple[str, ...] = (),
    log=print,
    confirm=None,
    answered=None,
) -> dict:
    """Caption segments already in the store, without touching their vectors:
    those of the videos under `folder`, or of the one video it names.

    Captioning and embedding change on different cadences -- a new caption
    model, prompt or raster should not cost a re-index -- so this reads the
    spans indexing recorded and decodes only the stills it sends, each in the
    video's own shape rather than the 456x256 frames decoded for the embedding.

    A segment with a cached caption is not bought again unless `force`; its
    cached caption is still written into the row, so a fresh index picks up
    captions bought earlier.

    Search reads one set, the default one: any other `caption_set` goes to
    the cache alone, for `caption-compare`, `probe` and `caption-export`, so
    trying a prompt never changes what a search returns.

    With `only_marked`, a segment `mm mark` marked not important is not
    bought; one without a mark is, so a video never marked loses nothing.

    With `batch` the captions are bought in message batches (batches.py), which
    needs a Claude backend, and are written into the index once all have come.
    `drop_batch` holds the ids of those to give up first.

    `confirm(stills)` is called once, before the first request, with the number
    of stills of each caption to be bought, and raises to buy nothing.
    `answered(n)` is called after each request, with its number of stills.
    """
    by_path = _indexed_videos(manifest, store, folder, log)
    cache = CaptionCache(data_dir, caption_set)
    # Only a pass that will buy needs credentials and a cache it can write: one
    # that finds every caption in the cache fills the index from it.
    marks = MarkStore(data_dir) if only_marked else None
    wanted = [r for rows in by_path.values() for r in rows
              if not (marks is not None and marks.get(r) is False)]
    ends = {path: max(r["t1"] for r in rows) for path, rows in by_path.items()}
    batches = Batches(cache)
    for b in drop_batch:
        if not batches.rows(b):
            raise RuntimeError(f"no batch {b} is on the way for set {caption_set!r}")
    sent = batches.on_the_way(without=drop_batch)
    if any(abs(sent.get(r["id"], r["t1"]) - r["t1"]) >= SAME_END_S for r in wanted):
        raise RuntimeError(
            f"captions of set {caption_set!r} for segments of another length are on the way "
            "and would replace the new ones. Index the folder with that --window and --stride "
            "again and fetch them with --batch first.")
    replaced = [r for r in wanted if cache.holds_other_window(r, ends[r["path"]])]
    if replaced and not force:
        raise RuntimeError(
            f"set {caption_set!r} holds captions of another --window for {len(replaced)} of these "
            "segments, and the new ones would replace them. --force replaces them; "
            "--caption-set NAME keeps the new ones apart, in a set that search does not read.")
    to_buy = [r for r in wanted if force or cache.get(r) is None]
    if sent:
        on_the_way = (f"{len(sent)} captions of set {caption_set!r} are on the way and will be "
                      "paid for: --batch without --force fetches them.")
        if to_buy and (force or not batch):
            raise RuntimeError(on_the_way)
        if not batch:
            log(on_the_way)
        to_buy = [r for r in to_buy if r["id"] not in sent]
    refused = None
    if to_buy or (batch and sent):
        caption_backend.preflight()
        cache.check_writable()
        if confirm and to_buy:
            confirm([len(still_times(r["t0"], r["t1"], stills_per_second)) for r in to_buy])
    for b in drop_batch:
        batches.forget(b)
    if batch and (to_buy or sent):
        try:
            batches.buy(caption_backend, to_buy, stills_per_second, replaced=replaced,
                        log=log, answered=answered)
        except RuntimeError as e:
            # Raised at the end: what has been fetched goes into the index first.
            refused = e
        elsewhere = len(batches.bought - {r["id"] for rows in by_path.values() for r in rows})
        if elsewhere:
            log(f"{elsewhere} of the captions belong to videos outside {on_host(folder)}: "
                "`mm caption` over their folder puts them into search")
        force = False
    feeds_search = caption_set == DEFAULT_SET
    counts = {"videos": 0, "captioned": 0, "reused": 0, "errors": batches.errors}
    if only_marked:
        counts["not_important"] = 0
    for i, (path, rows) in enumerate(sorted(by_path.items()), 1):
        cached = {} if force else {r["id"]: cache.get(r) for r in rows}
        skip = {r["id"] for r in rows
                if marks is not None and cached.get(r["id"]) is None and marks.get(r) is False}
        if only_marked:
            counts["not_important"] += len(skip)
        to_send = 0 if batch else sum(
            len(still_times(r["t0"], r["t1"], stills_per_second))
            for r in rows if cached.get(r["id"]) is None and r["id"] not in skip)
        log(f"[{i}/{len(by_path)}] {on_host(path)} ({len(rows)} segments, "
            f"{to_send} stills to send{_spent(caption_backend)})")
        cut_short = True
        missing = False
        try:
            for r in sorted(rows, key=lambda r: r["t0"]):
                if r["id"] in skip:
                    continue
                t0, t1 = r["t0"], r["t1"]
                axes = cached.get(r["id"])
                if r["id"] in batches.bought:
                    counts["captioned"] += 1
                elif axes is None and batch:
                    missing |= r["id"] not in batches.no_frames
                elif axes is None:
                    stills = extract_stills(
                        path, still_times(t0, t1, stills_per_second), MAX_STILL_SIDE)
                    if len(stills) == 0:
                        log(f"    {r['id']}: no frames decoded, skipped")
                        continue
                    caption_backend.preflight()
                    try:
                        axes = caption_backend.caption(stills, t1 - t0)
                    finally:
                        if answered:
                            answered(len(stills))
                    # All at once, so that a run which stops goes on without
                    # --force, and only now, when a request has been answered.
                    cache.forget(replaced)
                    replaced = []
                    cache.put(r["id"], t0, t1, axes, caption_backend.name)
                    counts["captioned"] += 1
                else:
                    counts["reused"] += 1
            cut_short = missing
            counts["videos"] += not missing
        except MissingCaptionCredentials as e:
            # Every later request would be refused too, so the run stops here,
            # once the index has taken in the captions already bought.
            refused = e
            break
        except Exception as e:
            counts["errors"] += 1
            log(f"    ERROR: {e}")
        finally:
            # The vote replaces each segment's own value, so a vote over half a
            # video would weigh as that many equal votes in the run that buys
            # the rest. That run votes over all of it.
            if not cut_short:
                cache.vote(rows[0]["video_id"])
            # From the cache, because the vote changes what was bought.
            if feeds_search:
                store.set_texts(_fill_captions(manifest, cache, axis_store, path, rows))
    counts["unfilled"] = caption_backend.unfilled
    if feeds_search and (counts["captioned"] or counts["reused"]):
        store.rebuild_fts()
        if axis_store is not None:
            axis_store.compact()
    if refused:
        raise refused
    return counts


def mark_indexed(
    manifest: Manifest,
    store: SegmentStore,
    backend: CaptionBackend,
    folder,
    data_dir=None,
    force: bool = False,
    footage: str = "",
    keep: str = "",
    log=print,
    confirm=None,
    answered=None,
) -> dict:
    """Mark which segments are worth captioning, one request per video: the
    model sees the whole video as numbered grids of one still a second and
    names the stills worth keeping; a segment is important when one of them
    falls in it. When it finds none, a second question asks whether the whole
    video can go, and only two answers of "none" mark it as holding nothing.
    A video marked before is not asked again unless `force`, whatever window it
    is indexed with.

    `confirm(stills)` is called once, before the first request, with the number
    of stills of each video to be asked about, and raises to ask nothing.
    The second question to a video is not in it, because nobody knows yet which
    videos get one. `answered(n)` is called after each request, with its number
    of stills.
    """
    by_path = _indexed_videos(manifest, store, folder, log)
    backend.preflight()
    marks = MarkStore(data_dir)
    marks.check_writable()

    def marked(rows):
        return not force and all(marks.get(r) is not None for r in rows)

    to_ask = [n for rows in by_path.values() if not marked(rows)
              and (n := len(mark_times(max(r["t1"] for r in rows)))) <= MAX_GRIDS * COLS * COLS]
    if confirm and to_ask:
        confirm(to_ask)
    counts = {"videos": 0, "reused": 0, "segments": 0, "important": 0, "nothing": 0, "errors": 0}
    for i, (path, rows) in enumerate(sorted(by_path.items()), 1):
        if marked(rows):
            log(f"[{i}/{len(by_path)}] {on_host(path)}: already marked, --force asks again")
            counts["reused"] += 1
            continue
        dur = max(r["t1"] for r in rows)
        times = mark_times(dur)
        n = len(times)
        log(f"[{i}/{len(by_path)}] {on_host(path)} ({len(rows)} segments, {n} stills to send"
            f"{_spent(backend)})")
        try:
            if n > MAX_GRIDS * COLS * COLS:
                raise RuntimeError(f"{n} stills do not fit one request "
                                   f"({MAX_GRIDS} grids of {COLS * COLS})")
            # Asked per video too, so that a spent budget ends the run before a
            # whole video is decoded for a request that will not be sent.
            backend.preflight()
            stills = extract_stills(path, times, TILE_W)
            # Tiles are numbered in order, so a missing still would move every
            # later number onto the wrong second.
            if len(stills) != n:
                raise RuntimeError(f"{len(stills)} of {n} stills decoded")
            # A refusal or a cut-off reply is no judgment that nothing is worth
            # keeping, so it raises and the video keeps the marks it had.
            # The second question is asked even when the first spent the budget:
            # its answer is not stored, so another run would buy it again.
            for prompt in (PROMPT, NOTHING_PROMPT):
                try:
                    reply = ask(backend, stills, dur, footage, keep, prompt)
                finally:
                    if answered:
                        answered(n)
                kept = sections(kept_numbers(reply, n))
                if kept:
                    break
            marks.put(rows[0]["video_id"], dur, kept, backend.name)
            important = sum(marks.get(r) for r in rows)
            log(f"    {important} of {len(rows)} segments important" if kept else
                "    nothing worth keeping, asked twice")
            counts["videos"] += 1
            counts["nothing"] += not kept
            counts["segments"] += len(rows)
            counts["important"] += important
        except MissingCaptionCredentials:
            raise
        except Exception as e:
            counts["errors"] += 1
            log(f"    ERROR: {e}")
    return counts

import functools
import math
import os
import sqlite3
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

from .batches import Batches
from .captions import (
    CaptionBackend,
    DEFAULT_SET,
    CaptionCache,
    CutOff,
    DEFAULT_STILLS_PER_SECOND,
    GIVE_UP_AFTER,
    STOP_AFTER,
    ModelRefused,
    SecondRequestFailed,
    MAX_STILL_SIDE,
    MissingCaptionCredentials,
    SAME_END_S,
    still_times,
)
from .embeddings.base import EmbeddingBackend
from .ffbin import FFmpegTimeout
from .frames import FRAME_H, FRAME_W, damage_under, extract_stills, extract_windows, stands
from .guard import WriteRefused
from .hostpaths import on_host
from .manifest import Manifest
from .marks import (COLS, DULL_S, MAX_GRIDS, NOTHING_PROMPT, PROMPT, TILE_W, Mark, MarkStore,
                    ask, kept_numbers, read_parts, spans_of)
from .marks import still_times as mark_times
from .motion import moving_fraction
from .probe import BREAK_S, last_frame_end, picture_end, probe, time_jumps, unreadable_sound
from .store import SegmentStore
from .timefmt import fmt_ts

DEFAULT_WIN = 8.0
DEFAULT_STRIDE = 4.0
DEFAULT_FRAMES_PER_WINDOW = 8
INDEX_POLL_S = 5.0


def index_settings(
    backend_name: str,
    win: float = DEFAULT_WIN,
    stride: float = DEFAULT_STRIDE,
    frames_per_window: int = DEFAULT_FRAMES_PER_WINDOW,
    frame_size: tuple[int, int] = (FRAME_W, FRAME_H),
) -> dict:
    """Everything an index depends on, as `Manifest` records it per video.

    `frame_size` is the backend's: recording it is how a change to it reaches
    an index already on disk.
    """
    return {
        "win": win,
        "stride": stride,
        "frames_per_window": frames_per_window,
        "frame_w": frame_size[0],
        "frame_h": frame_size[1],
        "backend": backend_name,
    }


def windows(duration: float, win: float = 8.0, stride: float = 4.0):
    """Cut a video into overlapping segments, stepping forward from 0.

    Windows start at 0 and step forward one stride at a time for as long as a
    whole window fits. Segment starts are therefore multiples of the stride,
    and which segment holds a timestamp can be read off without knowing the
    clip's duration.

    The tail is a case of its own, because a segment of the fraction of a second
    that can be left over is a row of its own in search and costs as much to
    caption as any other, and shows what the one before it shows. So a leftover
    under half a stride stretches the last segment forward to the video's end,
    and a larger leftover gets its own full-length segment ending there. Either
    way every segment is full length and the video's final frame is inside one.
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


def segment_id(video_id: str, t0: float) -> str:
    return f"{video_id}:{t0:.1f}"


def _unreadable_from(path: str, info: dict, full: list[tuple[float, float]],
                     short: list[tuple[float, float]]) -> float | None:
    """The second from which the picture cannot be read, or None when it can be
    to its end, or when the file does not say how long the picture is. `full`
    are the spans that gave all their frames, `short` those that gave fewer or
    none.

    A short span alone is no break: sound that outlasts the picture leaves
    spans without frames, and a seek can lose a few. So the file is decoded
    around each one, up to the first where the frames stop.
    """
    over = picture_end(info)
    for t0, t1 in sorted(short):
        if t0 >= over or not info["video_duration"]:
            break
        before = max((span for span in full if span[0] < t0), default=(0.0, 0.0))
        # A second past the span, so that a break at its very end shows too.
        end = min(over, t1 + 1)
        try:
            stop = last_frame_end(path, before[0], end, info["start_time"])
        except (FFmpegTimeout, ValueError):
            stop = None
        if stop is None:  # not even ffprobe can read on from there
            stop = before[1]
        if stop < end - BREAK_S:
            return stop
    return None


def _in_damage(path: str, standing: list[tuple[float, float]], frames_per_window: int,
               duration: float) -> dict[float, tuple[float, float]]:
    """The spans of `standing`, by their start, that lie in a damaged place, with that
    place. In each of `standing` one picture stands, so that nothing of a span is lost
    when a place reaches from its first frame to its last."""
    rows: list[list[tuple[float, float]]] = []
    for t0, t1 in sorted(standing):
        if rows and t0 <= rows[-1][-1][1]:
            rows[-1].append((t0, t1))
        else:
            rows.append([(t0, t1)])
    found = {}
    for row in rows:
        first, (t0, last) = row[0][0], row[-1]
        # A span further, because the place ends in the one after the last.
        for place in damage_under(path, first, last, min(last - t0, duration - last)):
            found |= {t0: place for t0, t1 in row if place[0] <= t0 + (t1 - t0) / frames_per_window
                      and t1 - (t1 - t0) / frames_per_window <= place[1]}
    return found


def index_pending(
    manifest: Manifest,
    store: SegmentStore,
    backend: EmbeddingBackend,
    use_asr: bool = True,
    asr_model: str = "small",
    speech_language: str | None = None,
    win: float = DEFAULT_WIN,
    stride: float = DEFAULT_STRIDE,
    frames_per_window: int = DEFAULT_FRAMES_PER_WINDOW,
    captions: CaptionCache | None = None,
    folder=None,
    failed: dict[str, str] | None = None,
    max_duration: float | None = None,
    kept: set[str] = frozenset(),
    gone: set[str] = frozenset(),
    log=print,
    progress=None,
    timed=None,
    read=None,
) -> dict:
    """Embed the pending videos. Buys no caption: a segment whose caption is
    in `captions` takes it from there. `progress(1)` is called once per window
    read, readable or not, and `timed(segments, seconds)` once per video read
    to its end, with the time it took without its speech.

    `read` takes the place of `extract_windows` for a caller that wants more
    from the same decoding. What it has put into `captions` by the end of a
    video goes into the segments of that video.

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
    settings = index_settings(backend.name, win, stride, frames_per_window, backend.frame_size)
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
                manifest.note_length(path, duration)
                counts["too_long"] += 1
                continue
            log(f"[{i}/{len(videos)}] {on_host(path)} ({duration:.0f}s): "
                f"{manifest.why_pending(row, settings)}")
            if duration <= 0:
                raise RuntimeError("the file does not say how long it is, as after a recording "
                                   "that broke off; a copy made with ffmpeg does")
            if info["container"] in ("mpegts", "mpeg") and (
                    second := time_jumps(path, info)[0]) is not None:
                raise RuntimeError(
                    f"another recording begins at {second:.1f} s, and its times do not go on from "
                    "there; index the recordings one by one, or join them with LosslessCut, which "
                    "corrects the times")
            # Without a sound track there is nothing to add later either.
            unheard = None
            if use_asr or not info["has_audio"]:
                try:
                    _add_transcript(manifest, row, info, asr_model, speech_language)
                except Exception as e:
                    unheard = f"{type(e).__name__}: {e}"
                    log(f"    speech left out: {e}")
            t_picture = time.monotonic()
            rows, full, short, standing = [], [], [], []
            unreadable = 0
            spans = windows(duration, win, stride)
            for t0, t1, frames in (read or extract_windows)(
                path, spans, n=frames_per_window, win=win, rotation=manifest.rotation(path),
                w=backend.frame_size[0], h=backend.frame_size[1],
            ):
                if progress:
                    progress(1)
                got = 0 if frames is None else len(frames)
                (short if got < frames_per_window else full).append((t0, t1))
                if not got:
                    # A truncated file stops yielding from its last good packet
                    # on; everything before it is still worth indexing. Where the
                    # picture has ended, there is nothing to read.
                    unreadable += t0 + win / frames_per_window < picture_end(info)
                    continue
                if stands(frames):
                    standing.append((t0, t1))
                text = manifest.transcript_between(vid, t0, t1)
                rows.append({
                    "id": segment_id(vid, t0),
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
            in_damage = _in_damage(path, standing, frames_per_window, duration)
            unreadable += len(in_damage)
            rows = [r for r in rows if r["t0"] not in in_damage]
            if not rows:
                raise RuntimeError(f"no readable windows ({unreadable} failed)")
            broken_at = _unreadable_from(path, info, full, short)
            # A drive that drops out looks like a file that breaks off, and a
            # video marked done is not read again.
            now = os.stat(path)
            if (now.st_size, now.st_mtime) != (row["size"], row["mtime"]):
                raise RuntimeError("the file changed while it was read")
            if captions is not None:
                _fill_captions(manifest, captions, rows)
            manifest.forget_settings(path, backend.name)
            store.delete_path(path)
            store.add(rows)
            if not in_damage:  # what a whole copy shows there stays
                store.delete_copies(vid, path)
            damage = sorted(set(in_damage.values()))
            manifest.mark_done(path, duration, settings, broken_at, whole=not unreadable, damage=damage)
            if broken_at is None and not unreadable:
                manifest.add_picture(path, vid, duration)
            if unheard:
                manifest.speech_failed(vid, unheard)
                counts["speech_failed"] += 1
            counts["indexed"] += 1
            counts["segments"] += len(rows)
            if timed and broken_at is None and not damage:
                timed(len(rows), time.monotonic() - t_picture)
            note = f" ({unreadable} unreadable skipped)" if unreadable else ""
            for start, end in damage:
                note += f"; damaged from {start:.1f} s to {end:.1f} s"
            if broken_at is not None:
                note += f"; cannot be read from {broken_at:.1f} s on"
            counts["partly_unreadable"] += broken_at is not None or bool(damage)
            log(f"    {len(rows)} segments in {time.time() - t_start:.1f}s{note}")
            store.merge_small_files()
        except WriteRefused:
            raise
        except Exception as e:
            log(f"    ERROR: {e}")
            if _drive_gone(manifest, folder):
                counts["not_found"] = len(videos) - i + 1
                break
            manifest.mark_error(path, failed.get(path) or f"{type(e).__name__}: {e}",
                                backend.name)
            counts["errors"] += 1
    # Missing when a run stopped after the last video.
    if counts["segments"] or store.count() and not store.table.list_indices():
        store.rebuild_fts()
    return counts


def _drive_gone(manifest: Manifest, folder) -> bool:
    return not any(os.path.exists(p) for p in manifest.paths(folder))


def _add_transcript(manifest: Manifest, row, info: dict, asr_model: str,
                    language: str | None) -> int:
    """Store what is said in a video; returns the number of lines."""
    lines = []
    if info["has_audio"]:
        from .asr import transcribe

        # faster-whisper reads the first track, and one without a decoder ends
        # the whole process.
        if 0 in unreadable_sound(row["path"]):
            raise RuntimeError("its first sound track is in a format ffmpeg cannot read")
        lines = transcribe(row["path"], model_size=asr_model, language=language)
    manifest.check_still(row["path"], row["id"])
    manifest.add_transcript(row["id"], lines)
    return len(lines)


def add_speech(manifest: Manifest, videos: list, folder=None, asr_model: str = "small",
               language: str | None = None, log=print) -> dict:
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
            lines = _add_transcript(manifest, row, probe(row["path"]), asr_model, language)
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


def _take_caption(manifest: Manifest, row: dict, caption: str, own: dict) -> bool:
    """Put a caption into its segment's row; False if the row holds it already."""
    text = f"{manifest.transcript_between(row['video_id'], row['t0'], row['t1'])} {caption}".strip()
    if text == row["text"] and all((row.get(a) or "") == v for a, v in own.items()):
        return False
    row.update(own, text=text)
    return True


def _fill_captions(manifest: Manifest, cache: CaptionCache, rows: list[dict]) -> list[dict]:
    """Put the stored captions into the rows of all segments of a video; returns
    the rows this changed, which are not written here."""
    return [r for r, axes in cache.searched(rows)
            if _take_caption(manifest, r, *cache.axes.search_fields(axes))]


def use_captions(manifest: Manifest, store: SegmentStore,
                 cache: CaptionCache) -> tuple[int, int, int]:
    """Put the captions of the cache's set into the index and take those of other
    sets out of it. A caption that is in no set stays, because its captions.db
    may be lost, and so does all text of a changed video until `mm index`,
    because its old speech is stored nowhere else. Returns how many segments have
    a caption of the set, how many there are, and how many more keep their text."""
    video = functools.lru_cache(None)(manifest.video)
    segments = store.segments()
    rows = [r for r in segments if (v := video(r["path"])) and v["id"] == r["video_id"]]
    found = {r["id"]: axes for r, axes in cache.searched(rows)}
    replaced = cache.in_other_sets() | set(found)
    changed = [r for r in rows if r["id"] in replaced and _take_caption(
        manifest, r, *cache.axes.search_fields(found.get(r["id"], {})))]
    store.set_texts(changed)
    # Without a change too: a run that was stopped may have written the texts only.
    if segments:
        store.rebuild_fts()
    return len(found), len(rows), len(segments) - len(rows)


def refresh_segments(manifest: Manifest, store: SegmentStore, cache: CaptionCache | None,
                     folder, first_speech=frozenset()) -> int:
    """Put the captions and the speech stored since into the segments of the
    videos under `folder` that lack them: every embedding model shares the two,
    so a run with another one changes them. The videos in `first_speech` had no
    speech before. Returns how many segments changed."""
    if not store.count():
        return 0
    n = 0
    for rows in _indexed_videos(manifest, store, folder, lambda *_: None,
                                may_be_empty=True).values():
        changed = [] if cache is None else _fill_captions(manifest, cache, rows)
        for r in rows:
            # What follows the speech, or all of the text of a video without
            # speech, may be a caption whose captions.db is gone: it stays.
            speech = manifest.transcript_between(r["video_id"], r["t0"], r["t1"])
            if not r["text"].startswith(speech):
                caption = r["text"] if r["video_id"] in first_speech else ""
                r["text"] = f"{speech} {caption}".strip()
                changed.append(r)
        # Written before an axis was defined. An empty value says that nothing
        # is known, and a search counts only the segments that lack one.
        seen = {r["id"] for r in changed}
        changed += [r for r in rows if r["id"] not in seen
                    and any(r.get(a) is None for a in store.axes.defined)]
        store.set_texts(changed)
        n += len(changed)
    if n:
        store.rebuild_fts()
    return n


def _indexed_videos(manifest: Manifest, store: SegmentStore, folder, log,
                    may_be_empty=False) -> dict:
    """{path: its segment rows} for the indexed videos under `folder`, or for
    the one video it names; a video waiting for `mm index` is left out."""
    # The index holds a video under its folder's real path and its own name,
    # link or not, so only a folder is resolved whole.
    named = Path(folder)
    one_video = not named.is_dir()
    target = str(named.parent.resolve() / named.name if one_video else named.resolve()).rstrip(os.sep)
    # The files are compared too: no `mm index` may have run since one changed, and
    # cameras repeat names.
    fits, changed = {}, set()
    for path in manifest.paths(folder):
        video = manifest.video(path)
        if manifest.is_another_file(video):
            changed.add(path)
        elif video["status"] == "done" and os.path.exists(path):
            fits[path] = video["id"]
    # Identical files share the segments, held under the path indexed last. The
    # stills come from the file here, because the other folder may not be mounted.
    copies = {video_id: path for path, video_id in fits.items()}
    holder = functools.lru_cache(None)(manifest.video)
    by_path, waiting = defaultdict(list), set(changed)
    model = store.table_name.removeprefix("segments_")
    for r in store.segments():
        path = r["path"]
        if path not in fits:
            here = path == target or path.startswith(target + os.sep)
            path = copies.get(r["video_id"], path if here else None)
            if path is None:
                continue
        # A video waiting for `mm index` still has the rows of its last indexing,
        # which a changed file no longer matches: captioning them from the file
        # would pay for captions of the wrong frames. It can wait for this model
        # alone, when another one has indexed the changed file.
        video = holder(r["path"])
        if video and (video["status"] != "done" or video["id"] != r["video_id"]
                      or path in changed or manifest.unfinished(r["path"], model)):
            waiting.add(r["path"])
        else:
            r["path"] = path
            by_path[path].append(r)
    if not by_path and not waiting and not may_be_empty:
        raise RuntimeError(f"no indexed video at {on_host(target)}: `mm index` its folder first")
    for path in sorted(waiting):
        log(f"{on_host(path)}: waits for `mm index`, left out")
    return by_path


def _too_long(manifest: Manifest, paths, max_duration: float | None) -> set[str]:
    return set() if max_duration is None else {
        p for p in paths if (row := manifest.video(p)) and (row["duration"] or 0) > max_duration}


def segments_to_come(manifest: Manifest, store: SegmentStore, folder, pending=(),
                     win: float = DEFAULT_WIN, stride: float = DEFAULT_STRIDE,
                     max_duration: float | None = None) -> list[dict]:
    """The segments that the videos under `folder` will have once the `pending`
    ones, (video id, path, seconds), are indexed. Identical files share theirs.
    Those indexed earlier that are longer than `max_duration` are left out."""
    again = {vid for vid, *_ in pending}
    there = (_indexed_videos(manifest, store, folder, lambda *_: None, may_be_empty=True)
             if store.count() else {})
    long = _too_long(manifest, there, max_duration)
    segments = {r["id"]: r for path, rows in there.items() if path not in long
                for r in rows if r["video_id"] not in again}
    for vid, path, duration in pending:
        for t0, t1 in windows(duration, win, stride):
            segments[segment_id(vid, t0)] = {"id": segment_id(vid, t0), "video_id": vid,
                                             "path": path, "t0": t0, "t1": t1}
    return list(segments.values())


def _spent(backend: CaptionBackend) -> str:
    return f", ${backend.spent_usd:.4f} spent so far" if backend.spent_usd else ""


LEFT_LACKING = "captions that lack a part are left as they are"


class CaptionsOnTheWay(RuntimeError):
    """Batches have to be fetched before more captions can be bought."""


def captions_to_buy(cache: CaptionCache, batches: Batches, backend: CaptionBackend,
                    wanted: list[dict], ends: dict[str, float], batch: bool = False,
                    force: bool = False, drop_batch: tuple[str, ...] = (), log=lambda *_: None,
                    ) -> tuple[list[dict], set[str], dict, list[dict]]:
    """Those of the segments `wanted` whose caption is to be bought; the ids of
    those among them that have one with a part missing, asked for a second time;
    {id: end} of the segments whose caption is on its way; and those of `wanted`
    whose place in the set holds the caption of another --window. `ends` holds
    the end of each path's last segment. Raises RuntimeError where buying would
    replace captions unasked, or pay for one twice; the latter as
    CaptionsOnTheWay. A second request alone is no reason to fail: when it
    cannot be sent, it is left to a later run."""
    sent = batches.on_the_way(without=drop_batch)
    end = {r["id"]: r["t1"] for r in wanted}
    other = {r["batch"] for r in batches.rows() if r["batch"] not in drop_batch
             and abs(end.get(r["id"], r["t1"]) - r["t1"]) >= SAME_END_S}
    if other:
        # Not to be fetched, whatever the --window.
        if unsure := [why for b, why in batches.what_to_do().items() if b in other]:
            raise RuntimeError(". ".join(unsure) + ".")
        raise RuntimeError(
            f"captions of set {cache.caption_set!r} for segments of another length are on the way "
            "and would replace the new ones. Index the folder with that --window and --stride "
            "again and fetch them with --batch first.")
    replaced = [r for r in wanted if cache.holds_other_window(r, ends[r["path"]])]
    # Those of a batch that --force sent can have an older caption.
    given_up = {r["id"] for b in drop_batch for r in batches.rows(b)}
    if not force and (held := {r["id"] for r in replaced} - given_up):
        if unsure := batches.what_to_do(held):
            raise RuntimeError(". ".join(unsure.values()) + ".")
        raise RuntimeError(
            f"set {cache.caption_set!r} holds captions of another --window for {len(replaced)} of "
            "these segments, and the new ones would replace them. Once `mm index` has indexed "
            "the videos with this --window, `mm caption --force` replaces them; --caption-set NAME "
            "keeps the new ones apart, in a set that search does not read.")
    lacking = {r["id"] for r in wanted if force or r["id"] in given_up or cache.get(r) is None}
    if sent and lacking and (force or not batch):
        raise CaptionsOnTheWay(_on_the_way(cache, batches, sent))
    again = set()
    if not force and (batch or not sent) and (asked_once := cache.to_ask_again(backend.name)):
        # Not with a prompt for other axes, whose answer would take the place of
        # what the first one filled.
        again = {r["id"] for r in wanted if r["id"] in asked_once
                 and set(cache.get(r) or ()) == set(backend.axes)} - set(sent)
        lacking -= again
    if again and not lacking:
        try:
            backend.preflight()
            cache.check_writable()
        except RuntimeError as e:
            log(f"{LEFT_LACKING}: {e}")
            again = set()
    return ([r for r in wanted if r["id"] in lacking | again and r["id"] not in sent],
            again, sent, replaced)


def _on_the_way(cache: CaptionCache, batches: Batches, sent: dict) -> str:
    unsure = len(batches.unconfirmed() & set(sent))
    return (f"{len(sent)} captions of set {cache.caption_set!r} are on the way and will be "
            "paid for: --batch without --force fetches them"
            + (f", and says what to do about {unsure} that may not have been sent" if unsure else "")
            + ".")


def caption_indexed(
    manifest: Manifest,
    store: SegmentStore,
    caption_backend: CaptionBackend,
    folder,
    data_dir=None,
    caption_set: str = DEFAULT_SET,
    stills_per_second: float = DEFAULT_STILLS_PER_SECOND,
    force: bool = False,
    only_marked: bool = False,
    batch: bool = False,
    drop_batch: tuple[str, ...] = (),
    batches: Batches | None = None,
    index_lock=None,
    log=print,
    confirm=None,
    answered=None,
    max_duration: float | None = None,
    away: set[str] | None = None,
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

    Search reads one set, `CaptionCache.search_set`: any other `caption_set`
    goes to the cache alone, for `caption-compare`, `probe` and
    `caption-export`, so trying a prompt never changes what a search returns.

    With `only_marked`, a segment `mm mark` marked not important is not
    bought; one without a mark is, so a video never marked loses nothing.
    Nor is one of a video longer than `max_duration`, or of one in `away`: the paths
    that were not there when the run began, by default those not there now. A video
    that goes away later has its captions counted as missing.

    With `batch` the captions are bought in message batches (batches.py), which
    needs a Claude backend, and are written into the index once all have come.
    `drop_batch` holds the ids of those to give up; what such a batch holds is
    forgotten as new batches with the same segments are accepted, when another batch
    holds the segment too, or when the index has it no more. `batches` are those this
    run has already sent some with. `index_lock`, the caller's `guard.Lock` on the index, is free while the
    batches are on the way, which can take a day.

    `confirm(stills)` is called once, before the first request, with the number
    of stills of each caption to be bought, and raises to buy nothing.
    `answered(n)` is called after each request, with its number of stills.
    """
    by_path = _indexed_videos(manifest, store, folder, log)
    cache = batches.cache if batches else CaptionCache(data_dir, caption_set)
    # Only a pass that will buy needs credentials and a cache it can write: one
    # that finds every caption in the cache fills the index from it.
    marks = MarkStore(data_dir) if only_marked else None
    if away is None:
        away = {path for path in by_path if not os.path.exists(path)}
    if n := sum(path in away and (force or any(cache.get(r) is None for r in rows))
                for path, rows in by_path.items()):
        log(f"{n} video(s) are not there, so no captions are bought for them -- is their drive "
            "away?")
    left_out = away | _too_long(manifest, by_path, max_duration)
    wanted = [r for path, rows in by_path.items() for r in rows
              if path not in left_out and not (marks is not None and marks.get(r) is False)]
    if marks is not None and (unmarked := sum(
            all(marks.get(r) is None for r in rows) for rows in by_path.values())):
        log(f"{unmarked} video(s) have no mark, so all of their segments are captioned: "
            "`mm mark` looks at them first")
    ends = {path: max(r["t1"] for r in rows) for path, rows in by_path.items()}
    batches = batches or Batches(cache)
    rotation = functools.cache(manifest.rotation)
    drop_batch = tuple(dict.fromkeys(drop_batch))
    for b in drop_batch:
        if not batches.rows(b):
            raise RuntimeError(f"no batch {b} is on the way for set {caption_set!r}. If an earlier "
                               "run has dropped it, leave --drop-batch out")
    to_buy, again, sent, replaced = captions_to_buy(
        cache, batches, caption_backend, wanted, ends, batch, force, drop_batch, log)
    if sent and not batch:
        log(_on_the_way(cache, batches, sent))
    gone = set()
    if drop_batch:
        given_up = {r["id"] for b in drop_batch for r in batches.rows(b)}
        # Those in another batch too go with that one, or each would wait for the other.
        # Every embedding model has its own segments, and they share the captions.
        unknown = given_up - {r["id"] for b in SegmentStore.backends(cache.path.parent)
                              for r in SegmentStore(cache.path.parent, b).segments()}
        gone = given_up & set(sent) | unknown
        if left := len(given_up - gone - {r["id"] for r in wanted}):
            log(f"{left} captions of what is dropped are not bought by this run and "
                f"stay noted: their videos are not in {on_host(folder)}, are not there now, or "
                "are indexed with another --backend")
    # The captions this run is to make, whether each has an older one, and which
    # are done: made, or without a frame to show. Not those that have a first
    # answer, which stays when the second one fails.
    ids = ({r["id"] for r in to_buy} | (set(sent) if batch else set())) - again
    due = {r["id"]: cache.get(r) is not None for r in wanted if r["id"] in ids}
    done, outdated = set(), set()
    refused = None
    if to_buy or (batch and sent):
        caption_backend.preflight()
        cache.check_writable()
        # Without --force too: a video's last segment can have another end now.
        bought = {r["id"] for r in to_buy} - again
        old = Counter(r["model"] for r in cache.rows() if r["id"] in bought)
        if old:
            log(f"this replaces captions in set {caption_set!r}: "
                + ", ".join(f"{n} by {model}" for model, n in old.items())
                + "; --caption-set NAME keeps both")
        if again:
            log(f"{len(again)} captions lack a part and are asked for once more")
        if confirm and to_buy and not confirm(
                [len(still_times(r["t0"], r["t1"], stills_per_second)) for r in to_buy], bool(due)):
            log(LEFT_LACKING)
            to_buy, again, drop_batch = [], set(), ()
    batches.dropped = set(drop_batch)
    if drop_batch:
        batches.give_up(gone)
        if unknown:
            log(f"{len(unknown)} captions of what is dropped are forgotten and not bought: their "
                "segments are not in this index")
    feeds_search = caption_set == cache.search_set
    if batch and (to_buy or sent):
        if index_lock:
            index_lock.release()
        try:
            batches.buy(caption_backend, to_buy, stills_per_second, again, replaced=replaced,
                        log=log, answered=answered, rotation=rotation,
                        check_still=manifest.check_still)
        except RuntimeError as e:
            if due or isinstance(e.__cause__, sqlite3.Error):
                # Raised at the end: what has been fetched goes into the index first.
                refused = e
            else:
                log(f"{LEFT_LACKING}: {e}")
        # On a full disk the index cannot be written either, and its error would
        # hide the one that says what to do about the captions.
        unwritable = refused is not None and isinstance(refused.__cause__, sqlite3.Error)
        # `mm caption-use` can have run meanwhile, or be at it.
        feeds_search = not unwritable and caption_set in cache.search_sets
        if index_lock:
            if feeds_search and not index_lock.take():
                # Without a new caption there is nothing to wait for.
                feeds_search = bool(batches.bought)
                if feeds_search:
                    if refused:
                        log(f"ERROR: {refused}")
                    log("the captions are stored; they go into search once the other mm command "
                        "that works on this data folder has ended")
                    while not index_lock.take():
                        time.sleep(INDEX_POLL_S)
            # Another command may have changed the index in the meantime.
            try:
                by_path = _indexed_videos(manifest, store, folder, log, may_be_empty=True)
            except Exception:
                # The drive with the index is away: what is paid for matters more.
                if refused:
                    raise refused
                raise
        feeds_search = feeds_search and caption_set == cache.search_set
        # A segment that `mm index --window` gave another end meanwhile has no caption.
        # Of those with a part missing, an earlier run can have stored the caption.
        stored = batches.bought | batches.incomplete
        if not unwritable:
            outdated = {r["id"] for rows in by_path.values() for r in rows
                        if r["id"] in stored and cache.get(r) is None}
        done |= (stored | batches.no_frames) - outdated
        here = {r["id"] for rows in by_path.values() for r in rows}
        if feeds_search and (elsewhere := len(batches.bought - here)):
            log(f"{elsewhere} of the captions belong to videos outside {on_host(folder)}, which "
                f"`mm caption{cache.option}` over their folder puts into search, or to segments that "
                "have changed since they were sent: another file, `mm rotate` or `mm index --window`")
        if elsewhere := len(batches.failed - here):
            log(f"{elsewhere} of the failed captions belong to videos outside {on_host(folder)}, for "
                f"which `mm caption{cache.option}` over their folder buys those that have none, or to "
                "segments that have changed since they were sent")
        force = False
    counts = {"videos": 0, "captioned": 0, "reused": 0, "errors": len(batches.failed)}
    failed_requests = 0  # In a row, over all videos.
    if only_marked:
        counts["not_important"] = 0
    fills_index = bool(again)
    if batch:
        again = set()
    for i, (path, rows) in enumerate(sorted(by_path.items()), 1):
        cached = {} if force else {r["id"]: cache.get(r) for r in rows if r["id"] not in again}
        skip = {r["id"] for r in rows if cached.get(r["id"]) is None
                and (path in left_out or marks is not None and marks.get(r) is False)}
        if only_marked:
            counts["not_important"] += len(skip)
        to_send = 0 if batch else sum(
            len(still_times(r["t0"], r["t1"], stills_per_second))
            for r in rows if cached.get(r["id"]) is None and r["id"] not in skip)
        log(f"[{i}/{len(by_path)}] {on_host(path)} ({len(rows)} segments, "
            f"{to_send} stills to send{_spent(caption_backend)})")
        failed = 0  # In a row, in this video.
        try:
            for r in sorted(rows, key=lambda r: r["t0"]):
                if r["id"] in skip:
                    continue
                t0, t1 = r["t0"], r["t1"]
                if r["id"] in batches.bought and r["id"] not in outdated:
                    counts["captioned"] += 1
                    continue
                if cached.get(r["id"]) is not None:
                    counts["reused"] += 1
                    failed = 0
                    continue
                if batch:
                    continue
                try:
                    stills = extract_stills(
                        path, still_times(t0, t1, stills_per_second), MAX_STILL_SIDE,
                        rotation(path))
                    manifest.check_still(path, r["video_id"])
                    if len(stills) == 0:
                        log(f"    {r['id']}: no frames decoded, skipped")
                        done.add(r["id"])
                        continue
                    caption_backend.preflight()
                    failed_requests += 1
                    unfilled, lost = caption_backend.unfilled, None
                    try:
                        ask = caption_backend.caption_once if r["id"] in again else caption_backend.caption
                        axes = ask(stills, t1 - t0)
                    except SecondRequestFailed as e:
                        if cache.get(r) is not None:  # An older caption, which may lack nothing.
                            raise e.cause
                        axes, lost = e.axes, e
                        caption_backend.unfilled += 1
                    finally:
                        if answered:
                            answered(len(stills))
                    failed = failed_requests = 0
                except MissingCaptionCredentials:
                    raise
                except Exception as e:
                    # The first answer of one in `again` stays.
                    counts["reused" if r["id"] in again else "errors"] += 1
                    log(f"    {fmt_ts(t0)}: ERROR: {_why(e, path)}")
                    if r["id"] in again and isinstance(e, (ModelRefused, CutOff)):  # paid for
                        cache.asked_again(r["id"])
                    if isinstance(e, ModelRefused):
                        failed = failed_requests = 0
                        continue
                    if failed_requests >= STOP_AFTER:
                        raise RuntimeError(
                            f"{failed_requests} requests failed in a row, the last with: {e}. The "
                            "run stopped there; what was bought before is kept") from e
                    failed += 1
                    if failed >= GIVE_UP_AFTER:
                        log(f"    {failed} failed in a row: the rest of this video is left out")
                        break
                    continue
                # All at once, so that a run which stops goes on without
                # --force, and only now, when a request has been answered.
                cache.forget(replaced)
                replaced = []
                if cache.put(r["id"], t0, t1, axes, caption_backend.name, ask_again=bool(lost and lost.again),
                             second=r["id"] in again,
                             lacks=caption_backend.unfilled > unfilled) and r["id"] in again:
                    caption_backend.unfilled = unfilled
                done.add(r["id"])
                counts["captioned"] += 1
                if lost:
                    log(f"    {fmt_ts(t0)}: {lost}")
                    if isinstance(lost.cause, MissingCaptionCredentials):
                        raise lost.cause
            counts["videos"] += not any(r["id"] in due and r["id"] not in done for r in rows)
        except RuntimeError as e:
            # Every later request would fail too, so the run stops here,
            # once the index has taken in the captions already bought.
            if due:
                refused = e
                break
            log(f"{LEFT_LACKING}: {e}")
            again = set()
        except sqlite3.Error as e:
            # Every later caption would be paid for and lost too. The index is
            # on the same disk, and the next run fills it from the cache.
            refused = RuntimeError(f"cannot write captions to {cache.path}: {e}. The run stopped "
                                   "there; what was bought before is kept")
            feeds_search = False
            break
        finally:
            if feeds_search:
                store.set_texts(_fill_captions(manifest, cache, rows))
    # Asked of the cache, because another run can have bought one meanwhile.
    try:
        not_made = [r["id"] for r in wanted if r["id"] in due and r["id"] not in done | outdated
                    and (due[r["id"]] or cache.get(r) is None)]
        to_come = batches.on_the_way() if refused else {}
    except sqlite3.Error as e:
        # What ended the run can keep the cache from being read as well.
        raise refused or RuntimeError(f"cannot read {cache.path}: {e}") from e
    counts.update(unfilled=caption_backend.unfilled,
                  without_caption=sum(not due[i] for i in not_made) + len(outdated),
                  older_kept=sum(due[i] for i in not_made))
    if feeds_search and (counts["captioned"] or counts["reused"] or fills_index):
        store.rebuild_fts()
    if refused:
        if n := len(outdated) + sum(not due[i] and i not in to_come for i in not_made):
            log(f"{n} segment(s) have no caption yet: the same command without --force buys them")
        raise refused
    return counts


def _why(error: Exception, path: str) -> str:
    # From ffmpeg, which reads each still, it is a CalledProcessError.
    if isinstance(error, (OSError, subprocess.CalledProcessError)) and not os.path.exists(path):
        return "its file is gone; if it was renamed or moved, `mm index` its folder and run this again"
    return str(error)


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
    """Find the parts of each video in which nothing is going on, and its best
    part, one request per video: the model sees the whole video as numbered
    grids of one still a second. When it would cut the whole video, a second
    question asks whether the video can go, and only when that names no still
    is it marked as holding nothing. A video marked before is not asked again
    unless `force`, whatever window it is indexed with. A segment is `important`
    unless it lies in a part in which nothing is going on.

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
    failed_requests = 0  # In a row, over all videos.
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
            stills = extract_stills(path, times, TILE_W, manifest.rotation(path), for_each=True)
            manifest.check_still(path, rows[0]["video_id"])
            # Tiles are numbered in order, so a missing still would move every
            # later number onto the wrong second.
            if len(stills) != n:
                raise RuntimeError(f"{len(stills)} of {n} stills decoded")

            def reply_to(prompt):
                nonlocal failed_requests
                failed_requests += 1
                try:
                    reply = ask(backend, stills, dur, footage, keep, prompt)
                finally:
                    if answered:
                        answered(n)
                failed_requests = 0
                return reply

            # A refusal or a cut-off reply is no judgment that nothing is worth
            # keeping, so it raises and the video keeps the mark it had.
            dull, best = read_parts(reply_to(PROMPT), n)
            # Asked even when the first question spent the budget: its answer is
            # not stored, so another run would buy it again.
            if len(dull) == n and (named := kept_numbers(reply_to(NOTHING_PROMPT), n)):
                dull, best = dull - named, named
            nothing = len(dull) == n
            mark = Mark(dur, [(a, b) for a, b in spans_of(dull, n, dur)
                              if nothing or min(math.ceil(b), n) - a >= DULL_S],
                        max(spans_of(best, n, dur), key=lambda p: p[1] - p[0]))
            marks.put(rows[0]["video_id"], mark, backend.name)
            important = sum(marks.get(r) for r in rows)
            log("    nothing worth keeping, asked twice" if nothing else
                f"    nothing going on in {fmt_ts(sum(b - a for a, b in mark.dull))} of {fmt_ts(dur)}, "
                f"{important} of {len(rows)} segments important")
            counts["videos"] += 1
            counts["nothing"] += nothing
            counts["segments"] += len(rows)
            counts["important"] += important
        except MissingCaptionCredentials:
            raise
        except sqlite3.Error as e:
            # Every later answer would be paid for and lost too.
            raise RuntimeError(f"cannot write marks to {marks.path}: {e}. The run stopped there; "
                               "what was marked before is kept") from e
        except Exception as e:
            counts["errors"] += 1
            log(f"    ERROR: {_why(e, path)}")
            if isinstance(e, ModelRefused):
                failed_requests = 0
            if failed_requests >= STOP_AFTER:
                raise RuntimeError(
                    f"{failed_requests} requests failed in a row, the last with: {e}. The run "
                    "stopped there; what was marked before is kept, and the same command "
                    + ("starts again at the first video, because of --force" if force else
                       "goes on from there")) from e
    return counts

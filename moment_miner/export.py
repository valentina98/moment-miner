import functools
import json
import math
import ntpath
import os
import re
import secrets
import sqlite3
import subprocess
import sys
import threading
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import click
import json5
import numpy as np

from . import ffbin
from .ffbin import ffmpeg_exe
from .frames import fitted, last_keyframe
from .guard import WriteRefused, name_new, output_folder, writable, write_text
from .hostpaths import in_container, on_host
from .manifest import PARTIAL
from .probe import (BREAK_S, H265_FIELDS, HELD_S, ROUNDED_S, damaged, frames_around, has_picture,
                    interlaced, keyframe_before, last_frame_end, last_packet, longest_gap,
                    gap_since_keyframe, lost_after, lost_silently, malformed, may_lack_its_end, packet_times,
                    past_damage, picture_end, picture_sizes, picture_span, probe, seek_delay, smeared_at,
                    unreadable_sound, whole_from)
from .smartcut import PYAV


class NameTaken(click.ClickException):
    def __init__(self, path: str):
        super().__init__(f"not written: {on_host(path)} already exists")
        self.path = path


def slug(text: str) -> str:
    """`kong vault?` -> `kong-vault`, safe in a file name on every system."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "query"


def _lc_time(seconds: float) -> str:
    ms = round(seconds * 1000)
    s, ms = divmod(ms, 1000)
    return f"{s // 3600:02d}.{s % 3600 // 60:02d}.{s % 60:02d}.{ms:03d}"


def clip_name(path: str | Path, start: float, end: float, prefix: str = "") -> str:
    """LosslessCut's default export name, `<video>-<from>-<to><ext>`, with the
    exact cut times, so a clip names the span it holds."""
    video = Path(path)
    return f"{prefix}{video.stem}-{_lc_time(start)}-{_lc_time(end)}{video.suffix}"


# What --codec takes, and the encoder each one uses.
ENCODERS = {"h264": "libx264", "h265": "libx265", "prores": "prores_ks"}
_SOURCE_CODEC = {"h264": "h264", "hevc": "h265", "prores": "prores"}
# How far one cut may move a joined video's length: one frame, taken as 0.05 s
# at least, because the frames of a phone video are not evenly spaced.
FRAME_S = 0.05
# How long the parts of a clip can be for it to be looked through for smeared pictures. The
# look runs beside the cut and grows with the part, while the cut hardly does: to 30 s of 4K
# at 50 frames a second, cut in 37 to 49 s, it adds 4 to 9 s.
LOOK_S = 30.0
# prores_ks profile numbers by the name ffprobe gives a ProRes source's profile.
_PRORES_PROFILES = {"Proxy": 0, "LT": 1, "Standard": 2, "HQ": 3, "4444": 4, "4444 XQ": 5}
# Sound that a clip in another kind of file keeps: ffmpeg 6.1 wrote each to one
# and read it back. It writes others too, such as WMA to a MOV, which nothing can
# read there.
_PCM = ("pcm_s16le", "pcm_s16be", "pcm_s24le", "pcm_s24be", "pcm_s32le", "pcm_s32be", "pcm_f32le",
        "pcm_f32be", "pcm_f64le", "pcm_f64be")
_SOUND_IN = {".mov": (*_PCM, "aac", "alac", "mp3", "mp2", "ac3", "eac3", "dts", "pcm_u8", "pcm_s8",
                      "pcm_mulaw", "pcm_alaw", "adpcm_ima_qt"),
             ".mp4": (*_PCM, "aac", "alac", "mp3", "mp2", "ac3", "eac3", "dts", "opus", "vorbis",
                      "flac")}
_SOUND_FOR_PHONES = ("aac", "mp3", "opus")
# Files that ffmpeg writes H.265 to, so that it can be read there.
_HOLDS_H265 = (".mp4", ".mov", ".m4v", ".mkv", ".ts", ".mts", ".m2ts")
PREVIEW_SIDE = 640  # the longer side of a preview, in pixels
NOTHING_LEFT = "nothing to cut from {:.3f} s on: the part, or the video, ends at {:.3f} s"

@dataclass(frozen=True)
class Encode:
    """A full re-encode. A field left at None keeps the source's own value."""
    size: tuple[int, int] | None = None
    codec: str | None = None
    crf: int | None = None
    fps: float | None = None
    audio: bool = True


def export_clip(
    path: str,
    start: float,
    end: float,
    out: str,
    smart: bool = True,
    prefix: str = "",
    encode: Encode | None = None,
    note: Callable | None = None,
    rotation: int | None = None,
    smeared: Callable[[str, list[float]], None] | None = None,
) -> tuple[str, float, float]:
    """Cut [start, end] of `path` into a clip, exactly; no margin is added.
    Returns (out, actual_start, actual_end).

    `out` is the file to create, or a folder to create it in under
    `prefix` + `clip_name`. An existing file is never replaced: NameTaken.

    Default (smart=True) is smart_cut: frame-accurate at both ends, with
    only the boundary GOPs recoded and the interior passed through
    bit-identically.

    smart=False falls back to a pure stream copy, which cannot start
    anywhere but a keyframe: the start moves back to the previous keyframe,
    so the file is byte-identical to the source but may begin up to one GOP
    early. Use it when the extra footage does not matter and speed does, or
    where the smartcut extra is unavailable.

    `encode` re-encodes the whole clip instead, exactly at both ends. A ProRes
    clip is a `.mov`, since MP4 cannot hold ProRes, one that is asked for in H.264
    an `.mp4`, and so is one in H.265 from a file that cannot hold that.

    `note` is entered for the clip, see `_new_clip`, and `rotation` is as in
    `Manifest.rotation`: a re-encoded clip is turned, any other says it in the file.
    `smeared` is called as in `_looked_through`.
    """
    source, codec = None, None
    _check_there(path, end)
    if encode:
        source = probe(path)
        codec = encode.codec or _SOURCE_CODEC.get(source["codec"])
        if codec is None:
            raise RuntimeError(f"cannot re-encode to the source's codec {source['codec']!r}; "
                               f"name one: --codec {' / '.join(ENCODERS)}")
    elif not smart:
        source = probe(path)
        # An AVI says when a frame is decoded. With B-frames it is shown up to three
        # frames later, and so is a keyframe that then lacks the start.
        late = 4 / (source["fps"] or 25) if source["b_frames"] and source["container"] == "avi" else 0
        start = max(0.0, keyframe_before(path, start - late, source["start_time"]))
    if Path(out).is_dir():
        out = str(Path(out) / clip_name(path, start, end, prefix))
        ext = Path(out).suffix.lower()
        if codec == "prores":
            out = str(Path(out).with_suffix(".mov"))
        elif encode and (encode.codec == "h264" and ext != ".mp4"
                         or codec == "h265" and ext not in _HOLDS_H265):
            out = str(Path(out).with_suffix(".mp4"))
    with _new_clip(out, note) as part:
        said, spans = "", [(start, end)]
        if encode:
            with _looked_through(path, spans, out, smeared, LOOK_S):
                said = _reencode(path, start, end, part, encode, source, codec, rotation)
            if said.strip() and end - start > LOOK_S:  # then the long look is not for nothing
                with _looked_through(path, spans, out, smeared, math.inf):
                    pass
        elif smart:
            _check_size(path, spans)
            with _looked_through(path, spans, out, smeared, LOOK_S):
                smart_cut(path, spans, part, rotation)
        else:
            _stream_copy(path, start, end, part, rotation)
        _check_undamaged(path, spans, part, said)
    return out, start, end


@contextmanager
def _looked_through(path: str, spans: list[tuple[float, float]], out: str,
                    smeared: Callable[[str, list[float]], None] | None, limit: float):
    """Decode `spans` of the source while the clip `out` is cut from them, and call
    `smeared` with `out` and the times from which its picture can be smeared. A cut copies
    most pictures unseen, and at its two ends it encodes a smeared one like any other."""
    if smeared is None or sum(end - start for start, end in spans) > limit:
        yield
        return
    source, times = probe(path), set()  # two parts can lie behind the same place
    beside, stopped = ThreadPoolExecutor(1), threading.Event()
    try:
        looks = [beside.submit(smeared_at, path, _first(start, source), end, stopped) for start, end in spans]
        yield
        for look in looks:
            # The clip is as good without this look, which only has something to add.
            with suppress(RuntimeError, OSError, subprocess.SubprocessError):
                times.update(look.result())
        if times:
            smeared(out, sorted(times))
    finally:  # nothing waits for the looks of a cut that failed, or that Ctrl+C ended
        beside.shutdown(wait=False, cancel_futures=True)
        stopped.set()


def preview_clip(path: str, start: float, end: float, out: str, rotation: int | None = None,
                 note: Callable | None = None) -> None:
    """[start, end] of `path` as a small H.264 file, to look at and not to edit.

    `export_clip` is exact and checks what it wrote, which takes most of its time for a
    clip from 4K. Here an end can be a frame off, and a damaged place shows as ffmpeg
    guesses it. `rotation` and `note` are as there."""
    source = probe(path)
    fps = min(max(source["fps"] or 25, 10), 60)  # a slide show says less than one
    # From the keyframe ahead, because a picture that is held at `start` began before it,
    # and `fps` then shows it from there on. A second of room and -copyts as in `_reencode`.
    seek, at = max(0.0, last_keyframe(path, start) - 1), start + source["start_time"]
    with _new_clip(out, note) as part:
        # The deblocking that is left out is not seen at this size.
        done = ffbin.run_while_growing(
            [ffmpeg_exe(), "-y", "-v", "error", *past_damage(path),
             "-skip_loop_filter", "all", "-flags2", "fast", *ffbin.turn(rotation),
             "-copyts", "-noaccurate_seek", *(["-ss", f"{seek:.6f}"] if seek else []),
             "-i", path, "-t", f"{end - start:.3f}",
             "-map", "0:V:0", "-map", "0:a?", *_without(unreadable_sound(path)),
             "-vf", f"fps={fps:g}:start_time={at:.6f},setpts=PTS-{at:.6f}/TB,"
                    f"{fitted(PREVIEW_SIDE)}:force_divisible_by=2",
             "-af", f"asetpts=PTS-{at:.6f}/TB,aresample=async=1:first_pts=0",
             "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28", "-pix_fmt", "yuv420p",
             "-c:a", "aac", "-ac", "2", "-b:a", "96k",
             # The timecode of the source is that of its own start.
             "-map_metadata", "-1", "-write_tmcd", "0", part], part, encoding=ffbin.ENCODING)
        if done.returncode or not has_picture(part):
            raise RuntimeError(done.stderr.strip() or f"no picture between {start:.3f} and {end:.3f} s")


def _check_there(path: str, end: float) -> None:
    """Refuse a part up to `end` that an interrupted copy lacks. Canon files list
    all their frames in front, so the copy opens as if it was whole, and the clip
    would show the last picture there is until its end."""
    if not may_lack_its_end(path):
        return
    source = probe(path)
    length = source["video_duration"] or source["duration"]
    if not length:  # as in a browser's recording, which can be whole and end in silence, so in zeros
        return
    # A file breaks off at one place, so a picture past the end of the part shows
    # that all before it is there. Not one right behind it, because with B-frames
    # a frame can be stored ahead of some that are shown before it.
    end = min(end + BREAK_S, length - BREAK_S)
    # The next one can be far off, where a picture is held; an MKV does not say for how long.
    for ahead in (1, 600 if "matroska" in source["container"] else 30):
        there = last_frame_end(path, max(0.0, end - 1), end + ahead, source["start_time"])
        if there is not None and there >= end - ROUNDED_S:
            return
    raise RuntimeError("the end of the video's file is missing, and this part with it; "
                       "copy the video again")


def _indexed(source: dict) -> bool:
    """Whether a seek finds the keyframe before a time, as in every file but an
    MPEG-TS or MPEG-PS."""
    return not source["container"].startswith("mpeg")


def _size(path: str, start: float, end: float, source: dict) -> tuple[int, int]:
    """The size of the picture in this part, which a TV recording or a shared
    screen can change on the way. Refuses a part in which it does: a clip has one."""
    sizes = picture_sizes(path, start, end, source["start_time"], _indexed(source))
    if len(sizes) > 1:
        (_, *before), (t, *after) = sizes[:2]
        raise RuntimeError("the picture changes its size from {}x{} to {}x{} at {:.3f} s; cut the "
                           "parts before and after that on their own".format(*before, *after, t))
    return sizes[0][1:] if sizes else (source["width"], source["height"])


def _check_size(path: str, spans: list[tuple[float, float]]) -> None:
    """Refuse a cut that would come out in another size: smart_cut encodes in
    that of the video's start."""
    source = probe(path)
    for start, end in spans:
        size = _size(path, start, end, source)
        if size != (source["width"], source["height"]):
            raise RuntimeError("the picture is {}x{} here and {}x{} at the video's start, which the "
                               "default cut cannot do; cut single clips with --re-encode, or with "
                               "--no-smart".format(*size, source["width"], source["height"]))


def _check_undamaged(path: str, spans: list[tuple[float, float]], out: str,
                     complaints: str = "") -> None:
    """Refuse the clip `out` when a place in the middle of its `spans` is damaged:
    it lacks the picture there, and looks like any other until it is played.
    `complaints` are those of the encoding. The spans are decoded only when
    something about the clip is suspicious."""
    length = sum(end - start for start, end in spans)
    times = packet_times(out, length)
    before, after = longest_gap([*times, min(times, default=0.0) + length])
    source = probe(path)
    lost, offset = lost_after(source), source["start_time"]
    # Also in the file itself: the picture at `start` is made from all since its keyframe, and a
    # clip with another frame rate shows copies over a gap. An MP4 lists what it lost, and ffmpeg
    # complains of it.
    gap = lost_silently(source) or "mp4" not in source["container"] and any(
        gap_since_keyframe(path, _first(start, source), end, offset, lost) is not None for start, end in spans)
    if not (complaints.strip() or after - before > lost or gap or malformed(out, length, len(times))):
        return
    for start, end in spans:
        _refuse_damage(path, start, end)


def _first(start: float, source: dict) -> float:
    """The latest time that the first picture from `start` on can have."""
    return start + max(0.0, 1 / (source["fps"] or 25) - 0.002)


def _refuse_damage(path: str, start: float, end: float) -> None:
    source = probe(path)
    keyframe = keyframe_before(path, _first(start, source), source["start_time"], missing=start)
    if place := damaged(path, min(keyframe, start), end, lost_after(source)):
        for ahead in (2, 30, 300):  # a part that ends in the place does not show where that ends
            if place[1] < end:
                break
            end += ahead
            place = damaged(path, place[0], end, lost_after(source)) or place
        whole = whole_from(path, place[1])
        if whole is None:
            raise RuntimeError(f"the video is damaged from {place[0]:.3f} s on, and no picture after "
                               "that is whole; cut the part before it")
        raise RuntimeError(f"the video is damaged between {place[0]:.3f} and {whole:.3f} s, and the "
                           "clip would lack that; cut the parts before and after it")


@contextmanager
def _new_clip(out: str, note: Callable | None = None):
    """The hidden name to write the clip `out` under, renamed once complete, so
    a crash, a kill or Ctrl+C never leaves a truncated clip that looks like a
    result. An existing file is never replaced: NameTaken.

    `note(part, out)` is a context the clip gets its name in, so none is ever
    there that was not noted, and `note` can take back what it noted when the
    clip does not appear."""
    if Path(out).exists():
        raise NameTaken(out)
    writable(out)
    # ffmpeg takes the format from the ending, and for .m4v one that holds less than
    # an MP4, such as no H.265.
    ending = ".mp4" if Path(out).suffix.lower() == ".m4v" else Path(out).suffix
    # A name of its own: cameras repeat names, so another `mm cut` may be writing a
    # clip of this name just now, from another recording.
    part = str(Path(out).with_name(PARTIAL + secrets.token_hex(4) + ending))
    try:
        yield part
        with note(part, out) if note else nullcontext():
            try:
                name_new(part, out)
            except FileExistsError:
                raise NameTaken(out) from None
    finally:
        if os.path.exists(part):
            os.remove(part)


def _without(unreadable: list[int]) -> list[str]:
    """ffmpeg's options to leave out the sound tracks that it cannot read. It cannot
    write one to MP4 or MKV, and a copy in a MOV lacks the settings of its format."""
    return [arg for i in unreadable for arg in ("-map", f"-0:a:{i}")]


def _say_rotation(clip: str, rotation: int) -> None:
    """Write into a finished clip how far players turn it; its packets stay as
    they are. smart_cut only copies what the source says."""
    said = str(Path(clip).with_name(f"{PARTIAL}turned-{Path(clip).name.removeprefix(PARTIAL)}"))
    try:
        result = ffbin.run_while_growing(
            [ffmpeg_exe(), "-y", "-v", "error", *ffbin.turn(rotation), "-i", clip,
             "-map", "0", "-map_metadata", "0", "-c", "copy", said], said, encoding=ffbin.ENCODING)
        if result.returncode != 0 or not os.path.isfile(said):
            raise RuntimeError(f"ffmpeg could not turn the clip: {result.stderr.strip()}")
        _check_rotation(said, rotation)
        os.replace(said, clip)
    finally:
        if os.path.exists(said):
            os.remove(said)


def _check_rotation(clip: str, rotation: int) -> None:
    if probe(clip)["rotation"] != rotation:
        raise RuntimeError(f"a {Path(clip).suffix} file cannot say that it is to be turned, as "
                           "`mm rotate` set it; cut single clips with --re-encode --codec h264")


def _stream_copy(path: str, start: float, end: float, out: str,
                 rotation: int | None = None) -> None:
    """Copy [start, end] of `path`, where `start` is a keyframe's time."""
    # A seek to just before the keyframe goes to the one before it, and ffmpeg
    # seeks 3/23 s early in a file with B-frames. MP4 and MOV are excepted from
    # that, and MPEG-TS, which has no index, needs it to land ahead of the keyframe.
    source, left_out = probe(path), _without(unreadable_sound(path))
    early = 0.0
    if source["b_frames"] and source["container"] in ("matroska,webm", "flv", "avi"):
        early = 3 / 23
    elif source["b_frames"] and ("mp4" in source["container"] or source["container"] == "mpegts"):
        early = seek_delay(path, start + source["start_time"])
    seek = max(0.0, start + early + ROUNDED_S)
    # shortcut: a clip shorter than `early` ends a few frames late;
    # end it another way once so short a copy matters.
    length = max(ROUNDED_S, end - ROUNDED_S - seek)
    before, after = ["-ss", f"{seek:.6f}"], ["-t", f"{length:.6f}"]
    if source["container"] == "asf":
        # The index of a WMV leads to a keyframe further back, so what comes before
        # `start` is left out by its time. The first one can have a time below 0.
        before, after = ["-copyts"], ["-to", f"{end + source['start_time'] - ROUNDED_S:.6f}"]
        if start > ROUNDED_S:
            before += ["-ss", f"{max(0.0, start - 1):.6f}"]
            after += ["-ss", f"{start + source['start_time'] - ROUNDED_S:.6f}"]
    # Named, or ffmpeg leaves out the recording date.
    after += ["-map_metadata", "0"]
    # The track that holds the timecode has one packet, at the video's start, from
    # which a MOV would count the clip's times. ffmpeg writes a new one.
    after += _timecode(source, start)
    left_out += [arg for i in source["timecode_tracks"] for arg in ("-map", f"-0:{i}")]
    # Camera files may carry data streams (e.g. Canon timed metadata,
    # codec "none") that cannot be muxed back into MP4; fall back to
    # video+audio only if copying everything fails. `-y` only lets the
    # second try replace the first one's failed file.
    errors = []
    for mapping in (["-map", "0", "-ignore_unknown"], ["-map", "0:v", "-map", "0:a?"]):
        result = ffbin.run_while_growing(
            [ffmpeg_exe(), "-y", "-v", "error", *past_damage(path), *before, *ffbin.turn(rotation),
             "-i", path, *after, *mapping, *left_out, "-c", "copy", "-avoid_negative_ts", "make_zero", out],
            out, encoding=ffbin.ENCODING,
        )
        if result.returncode == 0 and os.path.isfile(out) and os.path.getsize(out) > 1024:
            if not has_picture(out):
                raise RuntimeError(f"no picture between {start:.3f} and {end:.3f} s")
            if rotation is not None:
                _check_rotation(out, rotation)
            return
        errors.append(result.stderr.strip())
    raise RuntimeError("ffmpeg export failed: " + " | ".join(errors))


def _unseen(path: str, container) -> int:
    """How many pictures at the start of the file are never shown: those before the
    first keyframe, and those behind it that are shown earlier and need one that a
    trim without encoding has cut away. Not every file marks the latter."""
    import av

    before = container.video_keyframe_indices[0]
    if before or container.video_frame_times[0] == container.first_keyframe_time:
        return before
    first = None
    # A damaged start is no reason to refuse a clip behind it.
    with suppress(av.error.FFmpegError), av.open(path, metadata_errors="ignore") as video:
        first = next(video.decode(video.streams[container.video_stream.index]), None)
    if first is None or first.pts is None:
        return before
    return int(np.searchsorted(container.video_frame_times,
                               min(first.pts * first.time_base, container.first_keyframe_time)))


def _frames(path: str) -> int:
    import av

    with av.open(path) as video:
        video.streams.video[0].thread_type = "AUTO"
        return sum(1 for _ in video.decode(video=0))


def _check_picture(out: str, begins: float, ends: float, fps: float, sound: bool) -> None:
    """Refuse a clip whose picture does not begin and end when it should: the
    ways to store a frame that is held for long are many, and a clip that
    lacks seconds of picture looks like any other until it is played."""
    span = picture_span(out, float(ends))
    if span is None:
        raise RuntimeError("the clip has no picture")
    first, last, end = span
    off = HELD_S + 1 / float(fps or 25)
    # Without sound the clip's times count from its first frame.
    if (first > begins + off or end < ends - (0 if sound else begins) - off
            or last > ends + off):
        raise RuntimeError(f"the picture of the clip goes from {max(0.0, first):.2f} to {end:.2f} s "
                           f"instead of from {float(begins):.2f} to {float(ends):.2f} s")


# With the import path of `mm`, so that it runs the same copy of the package.
_CUT = """
import json, sys
sys.path, *cut = json.load(sys.stdin)
try:
    from moment_miner.export import cut_here
    cut_here(*cut)
except Exception as e:
    sys.exit(str(e) or repr(e))
"""


def smart_cut(path: str, spans: list[tuple[float, float]], out: str,
              rotation: int | None = None) -> None:
    """`cut_here` in a process of its own. The ends of a 4K clip take more than
    1 GB to encode, and when memory runs out the system ends the largest process:
    this one, so that `mm` can say so, clean up and go on with the next clip."""
    # -P: the folder `mm` is run in may hold a file named like a Python module.
    done = subprocess.run([sys.executable, "-P", "-c", _CUT], stderr=subprocess.PIPE,
                          input=json.dumps([sys.path, path, spans, out]), text=True, errors="replace")
    ffbin.check_not_killed("the cut", done.returncode)
    if done.returncode:
        raise RuntimeError(done.stderr.strip()
                           or f"smart cut failed: it ended with exit code {done.returncode}")
    if rotation is not None:
        _say_rotation(out, rotation)


def cut_here(path: str, spans: list[tuple[float, float]], out: str) -> None:
    """Frame-accurate export with the code in `smartcut/`: the `spans` of `path`,
    in time order and apart from each other, as one video.

    Stream copy can only begin on a keyframe, so a plain copy snaps
    backwards and hands back up to one GOP of footage nobody asked for
    (0.48 s on the Canon sources here). This encodes only the GOPs it has to
    at both ends and passes the rest through untouched: the copied interior
    decodes bit-identically to the source.

    Do not replace it with ffmpeg calls: those cut four frames early on real
    50 fps footage while passing their own tests.
    """
    try:
        import av
    except ImportError:  # pragma: no cover - depends on install extras
        av = None
    if av is None or av.__version__ != PYAV:
        raise RuntimeError(f"smart cut needs PyAV {PYAV}, "
                           + (f"and {av.__version__} is installed" if av else "which is not installed")
                           + ": pip install -e '.[smartcut]'")
    from .smartcut.cut_video import smart_cut as cut_spans
    from .smartcut.media_container import MediaContainer
    from .smartcut.nal_tools import CLEAN

    try:
        container = MediaContainer(path)
    except BlockingIOError as e:  # what ffmpeg says when it finds no packet for long
        raise RuntimeError(f"smart cut failed: it cannot read this file to its end ({e.strerror}), "
                           "as when a place in it is damaged; try single clips with --no-smart "
                           "or --re-encode, and check them") from e

    def exact(t: float) -> Fraction:
        """The time of the frame that `t` means, or `t` between two frames.
        The cut compares exactly, and a rounded time is off its frame."""
        t, times = Fraction(t), container.video_frame_times
        i = np.searchsorted(times, t + container.start_time)
        near = min((f - container.start_time for f in times[max(0, i - 1):i + 1]),
                   key=lambda f: abs(f - t), default=t)
        # The file's start is itself rounded to a microsecond.
        if abs(near - t) <= ROUNDED_S + 1e-6:
            return near
        # With only keyframes, as in ProRes, the next frame's time gives the
        # same picture and leaves nothing to encode, which PyAV cannot do
        # in most such codecs. Behind a frame that is held for longer, it would
        # give the clip another length, so there H.264 and HEVC are encoded, and
        # the others fail.
        if only_keyframes:
            following = times[i] - container.start_time if i < len(times) else container.duration
            held = Fraction(3, 2) / container.video_stream.guessed_rate
            if following - t < (held if source_codec in CLEAN else max(held, HELD_S)):
                return following
        # A joined part that is no whole number of pictures long puts the next one
        # between two pictures, and the file then gives another frame rate. The next
        # picture's time gives the same pictures, and the sound moves with them. Not
        # when that is further than FRAME_S allows, nor beside a held picture, which
        # is shown again at the time asked for.
        frame = max(FRAME_S, 1 / (container.video_stream.guessed_rate or 25)) + ROUNDED_S
        if (len(spans) > 1 and 0 < i < len(times)
                and times[i] - times[i - 1] <= min(HELD_S, frame)):
            return times[i] - container.start_time
        return t

    try:
        source_codec = container.video_stream.codec_context.name
        if source_codec == "h264" and container.av_container.format.name == "avi":
            raise RuntimeError("smart cut failed: an AVI does not say when its H.264 frames "
                               "are shown; try single clips with --re-encode")
        # The cut can put their pictures out of order, and counting them does not show it.
        if source_codec == "mpeg4" and container.video_stream.codec_context.has_b_frames:
            raise RuntimeError("smart cut failed: it cannot cut MPEG-4 Part 2 video with B-frames, "
                               "as DivX and Xvid write it; try single clips with --re-encode "
                               "--codec h264, or prores for editing")
        color = container.video_stream.codec_context.pix_fmt or ""
        if source_codec == "h264" and color.startswith("gbrp"):
            raise RuntimeError("smart cut failed: it cannot encode RGB color; try single clips "
                               "with --no-smart, which keeps it, or with --re-encode")
        container.start_where_the_file_does()
        only_keyframes = len(container.video_keyframe_indices) == len(container.video_frame_times)
        times = [t - container.start_time for t in container.video_frame_times]
        unseen = _unseen(path, container)
        frames, begins, ends = 0, None, 0
        asked, spans = spans, [(exact(start), exact(end)) for start, end in spans]
        for (start, end), (a, b) in zip(spans, asked):
            first, last = np.searchsorted(container.video_frame_times, [
                start + container.start_time, end + container.start_time])
            stop, copied = end + container.start_time, False
            # The cut then takes all that is left, and rounds to a microsecond.
            if end >= container.duration - Fraction(1, 10**6):
                last, end = len(times), container.duration
                stop = end + container.start_time + Fraction(1, 10000)  # its own end of the last GOP
                copied = start + container.start_time <= container.gop_start_times_pts_s[-1]
            following = times[first] if first < len(times) else container.duration
            held = first > 0 and following - start > HELD_S
            if held:
                container.held_starts.add(start + container.start_time)
                first -= 1
            if first < last and not copied and end - max(start, times[last - 1]) > HELD_S:
                container.held_ends.add(stop)
            first = max(first, unseen)
            if first >= last:
                raise RuntimeError(f"no picture between {a:.3f} and {b:.3f} s")
            frames += int(last - first)
            # Sound before the first GOP is left out.
            start = max(start, container.gop_start_times_pts_s[0] - container.start_time)
            if begins is None:
                begins = 0 if held else times[first] - start
            # What is copied to its end stops where the source's own picture does.
            ends += (times[-1] if copied else end) - start
        whole = [float(t + container.start_time) for t in (spans[0][0], spans[-1][1])]
        container.mark_open_gops(*whole)
        try:
            cut_spans(container, spans, out)
            # It loses frames of some rare kinds, such as MPEG-2 with open GOPs,
            # and reports nothing. Counting decodes the whole clip.
            if not only_keyframes and not container.starts_clean(*whole):
                if (got := _frames(out) - container.repeated) != frames:
                    raise RuntimeError(f"{got} of {frames} frames came out")
            _check_picture(out, begins, ends, container.video_stream.guessed_rate,
                           bool(container.audio_tracks))
        except Exception as e:
            no_help = isinstance(e, (OSError, ffbin.FFmpegKilled)) or H265_FIELDS in str(e)
            way_out = "" if no_help else (
                "; try single clips with --re-encode"
                + ("" if source_codec in _SOURCE_CODEC else " --codec h264, or prores for editing"))
            raise RuntimeError(f"smart cut failed: {e}{way_out}") from e
    finally:
        container.close()


def _reencode(path: str, start: float, end: float, out: str, encode: Encode,
              source: dict, codec: str, rotation: int | None = None) -> str:
    """The clip encoded again with ffmpeg, from the exact start frame. Returns
    what ffmpeg complained of on the way.

    Both ends are exact because ffmpeg starts to decode ahead of the keyframe
    before `start` and drops what precedes `start`, apart from a frame that is
    still held there, see HELD_S. Without --crf the clip targets the source's
    bitrate, the one setting a constant-quality scale cannot copy. Audio is
    copied, not re-encoded, unless the clip's file cannot hold it.
    """
    # MPEG-TS has no index, so a seek can land on the keyframe after the time it
    # is given; a second of room makes that the one before `start` at the latest.
    # -copyts keeps the file's own times, which ffmpeg otherwise shifts in a TS
    # whose sound is left out. They count from `offset`, but the seek from 0.
    offset = source["start_time"]
    length = source["duration"] or last_packet(path) - offset
    if start >= length:
        raise RuntimeError(f"no picture between {start:.3f} and {end:.3f} s")
    # An AVI with B-frames shows its last frame exactly at the end of its picture, and
    # ffmpeg rounds the times of an AVI to frames. With another frame rate, a frame more
    # would be one after the end.
    late = source["container"] == "avi" and source["b_frames"] and not encode.fps
    last, beyond = min(length, picture_end(source)), 0
    if late and end >= last - ROUNDED_S:
        end, beyond = max(end, last), 1 / (source["fps"] or 25)
    end = min(end, length)
    keyframe = keyframe_before(path, start, offset, missing=None)
    seek = max(0.0, (keyframe or 0.0) - 1)
    cmd = [ffmpeg_exe(), "-y", "-v", "error", "-copyts", *past_damage(path)]
    # Without a seek to 0, after which an FLV gives no picture.
    cmd += ["-ss", f"{seek:.6f}"] if seek else []
    # Turned below and not here, because ffmpeg would do it before the two half
    # pictures of an interlaced frame are merged.
    cmd += [*ffbin.turn(None if rotation is None else 0),
            "-i", path, "-ss", f"{max(0.0, start + offset - ROUNDED_S):.6f}",
            "-t", f"{end - start + beyond:.6f}", "-map", "0:V:0"]
    ext, for_phones = Path(out).suffix.lower(), encode.codec == "h264"
    if encode.audio:
        unreadable = unreadable_sound(path)
        cmd += ["-map", "0:a?", *_without(unreadable), "-c:a", "copy"]
        same_kind = ext == Path(path).suffix.lower()
        keeps = _SOUND_FOR_PHONES if for_phones else None if same_kind else _SOUND_IN.get(ext)
        readable = (s for i, s in enumerate(source["audio_codecs"]) if i not in unreadable)
        for i, sound in enumerate(readable):
            if keeps and sound not in keeps:
                cmd += [f"-c:a:{i}", "pcm_s24le" if codec == "prores" else "aac"]
    else:
        cmd += ["-an"]
    cmd += ["-c:v", ENCODERS[codec]]
    if codec == "h265" and ext in (".mp4", ".mov"):
        cmd += ["-tag:v", "hvc1"]  # Apple's players do not open ffmpeg's own, hev1
    if for_phones:  # they play no other color depth and sampling in H.264
        cmd += ["-pix_fmt", "yuv420p"]
    if codec == "prores":
        cmd += ["-profile:v", str(_PRORES_PROFILES.get(source.get("profile"), 3))]
    elif encode.crf is not None:
        cmd += ["-crf", str(encode.crf)]
    elif source.get("bit_rate"):
        cmd += ["-b:v", str(max(source["bit_rate"], 1000))]  # x264 takes no less
    # -t counts from the first frame kept, which can be later than `start`.
    stop = end + offset + (beyond or -ROUNDED_S)
    filters, shown = [f"trim=end={stop:.6f}"], "PTS"
    # Of H.265, only frames that are halves are marked. A file can say that it is
    # interlaced and hold whole ones.
    hevc = source["codec"] == "hevc"
    fields = interlaced(path, seek + offset, end + offset, frames_only=hevc)
    if fields and hevc:
        raise RuntimeError(H265_FIELDS)
    # x265 cannot store two fields as one frame, scaling and turning mix them, and a
    # frame shown twice plays its first field again after the second.
    deinterlace = fields and bool(codec == "h265" or encode.size or encode.fps or rotation)

    def tick(t):  # less a little, because a frame's own time can come out just above its tick
        return f"ceil({t + offset:.6f}/TB-0.01)"

    held, following = frames_around(path, start, seek, offset)
    held_start = held is not None and (length if following is None else following) - start > HELD_S
    if past_damage(path):
        later = length if following is None else following
        gap = gap_since_keyframe(path, held if held_start else later, later, offset, lost_after(source))
        if gap is not None:  # a picture that is held, or a damaged place
            _refuse_damage(path, gap, max(end, later))
    if held_start:
        filters = [f"trim=start={held + offset - ROUNDED_S:.6f}:end={stop:.6f}"]
        shown = f"max(PTS\\,{tick(start)})"
    held, _ = frames_around(path, end, max(0.0, keyframe_before(path, end, offset) - 1), offset)
    held_end = held is not None and end - max(start, held) > HELD_S
    if held_end:
        # Once more just before the end, because not every file can say how long
        # its last frame lasts.
        filters.append("tpad=stop=1:stop_mode=clone")
        shown = f"if(gt(PTS\\,{tick(held)})\\,{end + offset - 0.04:.6f}/TB\\,{shown})"
    if held_end or Path(out).suffix.lower() == ".avi":
        # The last frame has to be decoded last, as in VideoCutter, and an AVI
        # does not say when a frame is shown.
        cmd += ["-bf", "0"]
    if shown != "PTS":
        filters.append(f"setpts={shown}")
        if encode.fps:
            # A moved frame keeps its old length, for which -r would show it.
            filters.append(f"fps={encode.fps:g}")
    if (source["rotation"] if rotation is None else rotation) % 180:
        # ffmpeg turns a 4:2:2 picture as 4:4:4, which most players cannot show.
        filters.insert(0, f"format={source['pix_fmt']}")
    if rotation:
        filters.insert(0, {90: "transpose=clock", 180: "hflip,vflip",
                           270: "transpose=cclock"}[rotation])
    if deinterlace:  # first, because it looks at the frames beside each one
        filters.insert(0, "bwdif=mode=send_frame:deint=interlaced")
    if encode.size:
        filters.append("scale={}:{}".format(*encode.size))
    halves = fields and not deinterlace
    if for_phones:  # which needs an even size, and so does each half of an interlaced frame
        rows = 4 if halves else 2
        filters.append(f"crop=trunc(iw/2)*2:trunc(ih/{rows})*{rows}:0:0")
    if halves:
        cmd += ["-flags", "+ildct+ilme"]
        # The encoder can need another pixel format, and ffmpeg's own conversion
        # mixes the colours of the two fields.
        filters.append("scale=interl=1")
    size = _size(path, start, end, source)
    # A second more, because in an MKV with B-frames ffmpeg seeks a little further back.
    ahead = picture_sizes(path, max(0.0, seek - 1), start, offset, _indexed(source))
    if {size} != {(source["width"], source["height"]), *(s[1:] for s in ahead)}:
        # ffmpeg gives the clip the size of the first frame it decodes, which can
        # be one from before `start`. Where nobody turned the video, it has turned
        # the picture by now as the file says.
        turned = rotation is None and source["rotation"] % 180
        filters.insert(0, "scale={}:{}".format(*(size[::-1] if turned else size)))
    cmd += ["-vf", ",".join(filters)]
    if encode.fps:
        cmd += ["-r", f"{encode.fps:g}"]
    else:
        # Every frame at its own time. ffmpeg otherwise moves them to a constant
        # rate, which repeats or drops one when `start` is between two frames.
        cmd += ["-fps_mode", "vfr", "-enc_time_base", "1:90000"]
    # The last frame keeps the time it has in the source, which can go on for
    # seconds where a frame is held. Without `pts` and `dts`, setts makes them equal.
    cmd += ["-bsf:v", "setts=pts=PTS:dts=DTS:"
            f"duration=min(DURATION\\,{end - start + beyond + ROUNDED_S:.6f}/TB-PTS)"]
    first = start if held_start or following is None else following
    cmd += ["-map_metadata", "0", *_timecode(source, first)]
    result = ffbin.run_while_growing(cmd + [out], out, encoding=ffbin.ENCODING)
    if result.returncode != 0 or not os.path.isfile(out):
        raise RuntimeError(f"ffmpeg re-encode failed: {result.stderr.strip()}")
    if not has_picture(out):
        raise RuntimeError(f"no picture between {start:.3f} and {end:.3f} s")
    if held is None:  # the source does not say when its frames are shown, so none was held
        end = min(end, source["video_duration"] or end)
    if held_start or following is None:
        begins = 0
    else:  # a recording can start between two keyframes, and shows nothing before its first
        begins = math.inf if keyframe is None else following - start
    try:
        _check_picture(out, begins, end - start, encode.fps or source["fps"],
                       encode.audio and source["has_audio"])
    except RuntimeError:
        with suppress(subprocess.CalledProcessError):
            _refuse_damage(path, start, end)  # which says why, and what to do
        raise
    return result.stderr


def _timecode(source: dict, first: float) -> list[str]:
    """ffmpeg's options for the timecode of a clip that begins with the picture at
    `first`: none where the source has none, or one that is no timecode."""
    said, fps = source.get("timecode") or "", source.get("fps") or 0
    if not re.fullmatch(r"\d+:\d+:\d+[:;.]\d+", said) or not round(fps):
        return []
    # It belongs to the video's first picture, which can come after the first sound.
    since = max(0.0, first + source["start_time"] - source["video_start"])
    # An MKV can name one for each track too, which would be copied as it is.
    return ["-metadata:s", "timecode=", "-timecode", shift_timecode(said, fps, since)]


def shift_timecode(timecode: str, fps: float, seconds: float) -> str:
    """`timecode` moved on by `seconds`, so a clip starts at the timecode its
    first frame had in the source. A `;` marks drop-frame (29.97 / 59.94),
    which skips frame numbers 0 and 1 (0-3 at 59.94) every minute except
    every tenth; the result keeps the source's form."""
    rate = round(fps)
    drop = ";" in timecode
    h, m, s, f = (int(x) for x in re.split(r"[:;.]", timecode))
    skip = round(rate / 15) if drop else 0
    minutes = 60 * h + m
    frames = (3600 * h + 60 * m + s) * rate + f - skip * (minutes - minutes // 10)
    frames += round(seconds * fps)
    if drop:
        per_10 = rate * 600 - skip * 9
        tens, rest = divmod(frames, per_10)
        frames += skip * 9 * tens + (skip * ((rest - skip) // (rate * 60 - skip)) if rest > skip else 0)
    f = frames % rate
    s = frames // rate % 60
    m = frames // (rate * 60) % 60
    h = frames // (rate * 3600) % 24
    return f"{h:02d}:{m:02d}:{s:02d}{';' if drop else ':'}{f:02d}"


def write_llc_projects(hits: list[dict], out_dir: str | Path, query: str,
                       manifest=None) -> tuple[list[str], list[str]]:
    """One LosslessCut project per video, `<video>-<query>.llc`, its hits as
    cut segments, in rank order of the list given. The spans are written as
    given, so what LosslessCut shows is what `mm cut` cuts. Returns
    (written, taken): a project whose file already exists is skipped.
    `manifest` notes which video each one is for, and a name that stands for
    another video gets a number.

    LosslessCut resolves media as path.join(dirname(project), mediaFileName)
    with no sanitization, so mediaFileName is the relative path from out_dir
    to the video — open the files in place, do not move them. Inside a
    container it is computed between the host paths, see `on_host`.
    """
    # A hit is the search's guess, so its name says so: "kong vault? #2".
    by_video: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for rank, h in enumerate(hits, 1):
        by_video[h["path"]].append((rank, h))
    written: list[str] = []
    taken: list[str] = []
    for path, video_hits in by_video.items():
        video_id = video_hits[0][1].get("video_id")
        out = project_file(out_dir, f"{Path(path).stem}-{slug(query)}",
                           lambda p: str(p) in written or manifest is not None and p.exists()
                           and manifest.written_for(p) not in (None, video_id))
        segments = [{"start": h["t0"], "end": h["t1"], "name": f"{query}? #{rank}"}
                    for rank, h in sorted(video_hits, key=lambda rh: rh[1]["t0"])]

        def note():
            try:
                manifest.add_project(out, video_id, path)
            except sqlite3.Error as e:
                click.echo(f"{on_host(out)} cannot be noted in the data folder ({e}): after an export from "
                           "LosslessCut, `mm cut` finds its video only by the name", err=True)

        try:
            if manifest is None:
                write_project(out, path, segments)
            else:
                note_project(manifest, note, out, path, segments)
        except NameTaken:
            taken.append(str(out))
        else:
            written.append(str(out))
    return written, taken


def project_file(out_dir: str | Path, name: str, taken: Callable[[Path], bool]) -> Path:
    """`<name>.llc` in `out_dir`, numbered past the names that are `taken`."""
    name = name.replace(" ", "_")  # `make` takes no path that holds a space
    target_dir = output_folder(out_dir)
    out = target_dir / f"{name}.llc"
    n = 1
    while taken(out):
        n += 1
        out = target_dir / f"{name}_{n}.llc"
    return out


def note_project(manifest, note: Callable[[], None], out: Path, path: str, segments: list[dict]) -> None:
    """`write_project`, after `note` has noted in the data folder what the project is.

    In this order, because the run can be stopped in between: a note without its project
    does no harm, but of a project without a note `mm shorten` does not know that it holds
    parts of its video, and could list that. One run at a time, so that one whose name is
    taken has noted nothing."""
    if not manifest.projects_lock.take(wait=60):
        raise click.ClickException(
            f"not written: {on_host(out)}: another mm command has been writing a project for a "
            "minute; run this one again when it has ended, the projects written so far are kept")
    try:
        if out.exists():
            raise NameTaken(str(out))
        before = manifest.project_notes(out)
        note()
        try:
            write_project(out, path, segments)
        except NameTaken:  # by a run with another data folder, or another program
            with suppress(sqlite3.Error):  # as in a read-only folder, where `note` changed nothing
                manifest.put_back(out, before)
            raise
    finally:
        manifest.projects_lock.release()


@functools.cache  # once, not for each project
def _say_other_drive(here: str, there: str) -> None:
    click.echo(f"LosslessCut cannot open the projects on {here} whose videos are on {there}: it finds a video "
               "only on the project's own drive. Search again with the results on that drive", err=True)


def write_project(out: Path, path: str, segments: list[dict]) -> None:
    """Every segment needs a `name`, or LosslessCut does not open the project.
    NameTaken when there is one already, also one that another run wrote just now."""
    video, folder = on_host(path), on_host(out.parent)
    drives = [ntpath.splitdrive(p)[0].upper() for p in (folder, video)]
    if drives[0] != drives[1]:
        _say_other_drive(*drives)
    try:
        video = os.path.relpath(video, folder)
    except ValueError:  # Windows has no relative path from one drive to another.
        pass
    text = json.dumps({"version": 2, "mediaFileName": video, "cutSegments": segments}, indent=2)
    try:
        write_text(out, text, new=True)
    except WriteRefused as e:
        if isinstance(e.__cause__, FileExistsError):
            raise NameTaken(str(out)) from e
        raise


def merge_spans(spans) -> list[tuple[float, float]]:
    """Spans in time order, those that overlap or touch made one."""
    out: list[tuple[float, float]] = []
    for start, end in sorted(spans):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


RANK = re.compile(r"#(\d+)\s*$")


def read_project(project: str | Path) -> tuple[str, list[tuple[float, float, str]]]:
    """A LosslessCut project's video and its segments as (start, end, name).

    LosslessCut saves JSON5; segments it would not export (`selected: false`)
    are left out here too. One without an end is a marker, a point that ends
    where it starts and that LosslessCut never exports; in a version 1 project,
    older than markers, it runs to the video's end, returned as infinity.
    The video is resolved the way LosslessCut does, from the project's folder
    on the host, then mapped back into the container.
    """
    try:
        text = Path(project).read_text(encoding="utf-8")
        # Ours are JSON, which writes an emoji as two escapes; json5 reads two characters.
        try:
            data = json.loads(text)
        except ValueError:
            data = json5.loads(text)
        if not data.get("mediaFileName"):
            raise click.ClickException(f"{on_host(project)}: names no video (mediaFileName)")
        video = in_container(os.path.normpath(
            os.path.join(os.path.dirname(on_host(project)), data["mediaFileName"])))
        segments = []
        for s in data.get("cutSegments", []):
            start, end = float(s.get("start", 0.0)), s.get("end")
            if end is None:
                end = math.inf if data.get("version") == 1 else start
            if s.get("selected", True):
                segments.append((start, float(end), str(s.get("name") or "")))
    except (ValueError, TypeError, AttributeError, RecursionError) as e:
        # Not JSON5, or JSON5 of another shape or nested without end.
        raise click.ClickException(
            f"{on_host(project)}: not a LosslessCut project that can be read ({e})") from e
    return video, segments


def open_project(project: str | Path, find: Callable[[str | Path, str], str] | None = None
                  ) -> tuple[str, list[tuple[float, float, str]]]:
    """`read_project`, with the video checked and every segment's end known.
    `find(project, video)` says which video a project means that names this one,
    because LosslessCut exports a project with the video's bare name."""
    named, segments = read_project(project)
    video = named
    try:
        if find:
            video = find(project, named)
        elif not os.path.isfile(video):
            raise FileNotFoundError(f"its video {on_host(video)} is not there; plug in its drive")
        info = probe(video)
        duration = info["duration"] or last_packet(video) - info["start_time"]
        if duration == math.inf:
            raise RuntimeError("it does not say when its frames are shown")
    except FileNotFoundError as e:
        raise click.ClickException(f"{on_host(project)}: {e}") from e
    except Exception as e:
        raise click.ClickException(
            f"{on_host(project)}: its video {on_host(video)} cannot be read ({e})") from e
    segments = [(max(0.0, start), min(end, duration), name) for start, end, name in segments
                if end != start]
    if not segments:
        raise click.ClickException(f"{on_host(project)}: has no segment that LosslessCut would export")
    return video, segments


def cut_project(project: str | Path, out_dir: str | Path, smart: bool = True,
                encode: Encode | None = None, find=None, note=None,
                rotation: Callable[[str], int | None] = lambda video: None,
                smeared: Callable[[str, list[float]], None] | None = None):
    """Cut every segment of a project into `out_dir`, exactly as it is.

    A segment whose name ends in a rank (`kong vault? #2`) gets it in front,
    `02_<video>-<from>-<to><ext>`, so a folder sorts best match first. A
    taken name or a failed cut is recorded and the next segment still runs.
    `note` is entered for each clip, see `_new_clip`, and `rotation(video)` says
    how far it is turned, see `Manifest.rotation`. `smeared` is called as in `_looked_through`.
    Returns (written, taken, failed): written as (clip, video, start, end).
    """
    video, segments = open_project(project, find)
    target, turned = output_folder(out_dir), rotation(video)
    written, taken, failed = [], [], []
    for start, end, name in segments:
        rank = RANK.search(name)
        prefix = f"{int(rank.group(1)):02d}_" if rank else ""
        try:
            if end <= start:
                raise ValueError(NOTHING_LEFT.format(start, end))
            out, a0, a1 = export_clip(video, start, end, str(target), smart=smart,
                                      prefix=prefix, encode=encode, note=note,
                                      rotation=turned, smeared=smeared)
            written.append((out, video, a0, a1))
        except NameTaken as e:
            taken.append(e.path)
        except WriteRefused:
            raise
        except Exception as e:
            failed.append(f"{on_host(video)} {start:.3f}-{end:.3f}: {e}")
    return written, taken, failed


def join_project(project: str | Path, out_dir: str | Path, find=None,
                 note=None, rotation: Callable[[str], int | None] = lambda video: None,
                 smeared: Callable[[str, list[float]], None] | None = None,
                 ) -> tuple[str, str, list[tuple[float, float]]]:
    """Write a project's segments as one video, `<project><ext>`, or
    `<project>-joined<ext>` when the source itself has that name, cut as
    `cut_project` cuts by default. They follow each other as in the source,
    and where two overlap, as widened search hits can, the moment is in it
    once. One segment that cannot be cut ends it, so a joined video never
    lacks a part. `note`, `rotation` and `smeared` are as in `cut_project`. Returns
    (file, video, the parts it holds)."""
    video, segments = open_project(project, find)
    for start, end, _ in segments:
        if end <= start:
            raise click.ClickException(f"{on_host(project)}: {NOTHING_LEFT.format(start, end)}")
    parts = merge_spans((start, end) for start, end, _ in segments)
    name = Path(project).stem + Path(video).suffix
    if name == Path(video).name:
        # Beside its project it would stand for the source in the next cut.
        name = f"{Path(project).stem}-joined{Path(video).suffix}"
    out = str(output_folder(out_dir) / name)
    with _new_clip(out, note) as part:
        try:
            _check_there(video, parts[-1][1])
            _check_size(video, parts)
            with _looked_through(video, parts, out, smeared, LOOK_S):
                smart_cut(video, parts, part, rotation(video))
            _check_undamaged(video, parts, part)
        except Exception as e:
            raise click.ClickException(f"{on_host(project)}: {e}") from e
    return out, video, parts

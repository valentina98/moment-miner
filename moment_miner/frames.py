import functools
import io
import itertools
import json
import math
import os
import queue
import subprocess
import tempfile
import threading
import time
from collections import deque
from contextlib import suppress
from pathlib import Path

import numpy as np

from . import ffbin
from .ffbin import ffmpeg_exe, ffprobe_exe
from .probe import (
    BREAK_S, KEEP_JUMPS, damaged, keyframe_before, known, last_frame_end, past_damage, picture_end,
    probe, time_jumps)

# Keep the short side at or above the embedding processor's input: SigLIP2-256
# resizes to a flat 256x256 with no crop, so a 180-row raster is upsampled 1.42x
# and the vertical detail the encoder sees is invented. 16:9 is the source aspect,
# and rawvideo piping requires known dimensions.
FRAME_W, FRAME_H = 456, 256

# Pixels a second above which leaving out frames saves more than looking for
# them costs: 4K, but not 1080p at 60 frames a second.
MANY_PIXELS = 1920 * 1080 * 90
LOOK_FRAMES = 30


@functools.lru_cache(maxsize=256)
def _longest_hole(path: str) -> float:
    """The seconds that `path` goes without a picture when only the frames are
    decoded that other frames need; infinite where that saves little or cannot
    be told, because every frame can be decoded instead.

    shortcut: judged by the first frames. An encoder that writes longer rows of
    unneeded ones later on moves the pictures there by as much; look in a second
    place when such a video turns up."""
    try:
        # A number of frames and not seconds: some files, AVI for one, have no
        # times on their packets, and ffprobe would read those to the end.
        info = json.loads(ffbin.run(
            [ffprobe_exe(), "-v", "error", "-select_streams", "V:0", "-skip_frame", "noref",
             "-read_intervals", f"%+#{LOOK_FRAMES}", "-show_entries",
             "stream=width,height,avg_frame_rate,has_b_frames"
             ":frame=best_effort_timestamp_time",
             "-of", "json", path], capture_output=True, text=True, check=True).stdout)
        [stream] = info["streams"]
        frames, seconds = map(int, stream["avg_frame_rate"].split("/"))
        rate = frames / seconds
        times = sorted(float(f["best_effort_timestamp_time"]) for f in info["frames"])
        # A B-frame lies between two needed frames. An unneeded one of another
        # kind can be the last of a video, whose end would then be missing.
        if (stream["width"] * stream["height"] * rate <= MANY_PIXELS
                or len(times) > LOOK_FRAMES * 2 / 3 or not stream["has_b_frames"]):
            return math.inf
        return max(b - a for a, b in zip(times, [*times[1:], times[0] + LOOK_FRAMES / rate]))
    except (subprocess.CalledProcessError, RuntimeError, ValueError, LookupError,
            ZeroDivisionError):
        return math.inf


def _needed_only(path: str, every: float) -> list[str]:
    """The options with which ffmpeg decodes only the frames that others need,
    for a picture each `every` seconds; none where a picture could move by more
    than a fifth of that. A camera's 4K at 50 frames a second decodes 2.4 times
    as fast, because two of its three frames are needed by no other."""
    return ["-skip_frame", "noref"] if _longest_hole(path) <= every / 5 else []


# MPEG files have no index, so that a seek can land on the keyframe after the time it is given.
WITHOUT_INDEX = {".ts", ".mts", ".m2ts", ".mpg", ".mpeg"}


def _start(path: str) -> float:
    """The time in the file at which it starts."""
    return known(path)["start_time"]


def last_keyframe(path: str, t: float) -> float:
    """The last keyframe before `t`, or a time from which it is likely to be found."""
    try:
        # Far back when the sound goes on for minutes after the last picture.
        for lookback in (3.0, 30.0):
            found = keyframe_before(path, t, _start(path), lookback, missing=None)
            if found is not None:
                return found
    except subprocess.CalledProcessError:  # The place is damaged, but ffmpeg may read on after it.
        return t - 3
    return 0.0


def _from(path: str, t: float, seconds: float | None = None) -> tuple[list[str], str]:
    """ffmpeg's options to read `path` from `t` on, up to `seconds` of it, in front of
    its `-i`, and what its filters have to begin with."""
    if Path(path).suffix.lower() not in WITHOUT_INDEX:
        # Without a seek to 0, after which an FLV or MKV whose picture starts late gives none.
        return [*(["-ss", f"{t:.3f}"] if t else []),
                *(["-t", f"{seconds:.3f}"] if seconds else [])], ""
    # A second of room makes it the keyframe before `t` at the latest, and the filter
    # drops what comes too early. Without -copyts ffmpeg shifts the times of a file
    # whose sound is left out. They count from the file's start, but the seek from 0.
    seek = max(0.0, last_keyframe(path, t) - 1)
    at = t + _start(path) - 0.001
    end = f":end={at + seconds:.6f}" if seconds else ""
    return (["-copyts", *(["-ss", f"{seek:.3f}"] if seek else [])],
            f"trim=start={at:.6f}{end},setpts=PTS-{at:.6f}/TB,")


def _fps(path: str, fps: float) -> str:
    """The filter that gives `fps` frames a second from the start of what is read, also
    where the first picture comes later."""
    return f"fps={fps:.6f}" + ":start_time=0" * (Path(path).suffix.lower() in WITHOUT_INDEX)


def extract_frames(
    path: str, t0: float, t1: float, n: int = 8,
    w: int = FRAME_W, h: int = FRAME_H, rotation: int | None = None,
    stills: "_Stills | None" = None,
) -> np.ndarray:
    """Uniformly sample up to n RGB frames from [t0, t1] → (k, h, w, 3) uint8.
    `rotation` here and below: see `Manifest.rotation`. `stills` takes in the
    pictures it asks for from the same decoding."""
    dur = max(t1 - t0, 0.1)
    seek, first = _from(path, t0, dur)
    proc = ffbin.run(
        [ffmpeg_exe(), "-v", "error", *_needed_only(path, dur / n),
         *seek, *ffbin.turn(rotation), "-i", path, *PICTURE,
         "-vf", f"{first}{_fps(path, n / dur)},scale={w}:{h}",
         "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
         *(stills.options(first) if stills else ())],
        capture_output=True, check=True, pass_fds=stills.pass_fds if stills else (),
    )
    buf = np.frombuffer(proc.stdout, np.uint8)
    k = len(buf) // (w * h * 3)
    return buf[: k * w * h * 3].reshape(k, h, w, 3)


def fitted(max_side: int) -> str:
    """The filter that shrinks a picture to `max_side` on its longer side."""
    return (f"scale='min(iw,{max_side})':'min(ih,{max_side})'"
            ":force_original_aspect_ratio=decrease")


# The picture track that `mm cut` cuts. ffmpeg would take the larger of two, or the one
# that is marked as the default.
PICTURE = ["-map", "0:V:0"]

# rgb24 keeps the PPM at 8 bits a channel; from 10-bit video ffmpeg would
# otherwise write 16.
_AS_PPM = ["-f", "image2pipe", "-c:v", "ppm", "-pix_fmt", "rgb24"]


def _read_ppm(file) -> np.ndarray | None:
    """The next picture of a file of PPMs, or None at its end."""
    # ffmpeg writes the header as "P6\n<w> <h>\n255\n".
    file.readline()
    size = file.readline().split()
    file.readline()
    if not size:
        return None
    w, h = map(int, size)
    return np.frombuffer(file.read(w * h * 3), np.uint8).reshape(h, w, 3)


def _read_time(file) -> tuple[float, int] | None:
    """The next time in the output of `-f framecrc`, with the size of its
    picture in bytes, or None at its end."""
    # "<stream>, <dts>, <pts>, <duration>, <size>, <checksum>", in millionths.
    for line in file:
        if not line.startswith(b"#"):
            _, _, pts, _, size, *_ = line.split(b",")
            return int(pts) / 1e6, int(size)
    return None


# A picture that is still shown this many seconds after the time of a still is the
# still itself; over a shorter time the next one is as good, and cheaper to find.
STANDS_S = 0.25


def _decoded(args: list[str]) -> bytes:
    """What ffmpeg writes, which is nothing where it comes to no picture. It calls that an
    error if it saw none on opening the file either, as in an MKV whose picture starts late.
    It is not to fail over a damaged picture: `_check_undamaged` says where that is."""
    try:
        return ffbin.run([ffmpeg_exe(), "-v", "error", "-max_error_rate", "1", *args],
                         capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as e:
        if b"Cannot determine format of input" not in e.stderr:
            raise
        return b""


# Neighbouring segments overlap, so that most of a segment's stills are also its
# neighbour's: twice the default eight are kept.
@functools.lru_cache(maxsize=16)
def _still(path: str, changed: int, t: str, max_side: int, options: tuple[str, ...]
           ) -> tuple[bytes, bool]:
    """The frame shown at `t` as a PPM file, and whether it stands there. `changed`, the
    time of the file, keeps a still of another file apart. Without one it is an
    EOFError, which is not kept: a drive can give nothing for a moment."""
    seek, first = _from(path, float(t))
    ppm = _decoded(
        # Not -t, which counts from the first frame that comes, however late that is.
        [*options, *seek, "-i", path, *PICTURE,
         "-vf", f"{first}trim=end={STANDS_S},{fitted(max_side)}", "-frames:v", "1", *_AS_PPM, "-"])
    if ppm:
        return ppm, False
    until = f"trim=end={float(t) + _start(path) + 0.001:.6f},"
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "still.ppm"
        # The last frame up to `t`, or the first of all when that comes later. Without
        # the accurate seek ffmpeg gives every frame from the keyframe on. FLV and AVI can
        # seek to one that is shown after `t`, so it is looked for further back as well.
        for back, up_to_t, only in ((0, until, []), (30, until, []), (float(t), until, []),
                                    (float(t), "", ["-frames:v", "1"])):
            if back:
                seek, _ = _from(path, max(0.0, float(t) - back))
            _decoded(
                [*options, "-noaccurate_seek", "-copyts", *seek,
                 "-i", path, *PICTURE, "-vf", up_to_t + fitted(max_side), "-fps_mode", "passthrough",
                 *only, "-f", "image2", "-update", "1", "-c:v", "ppm", "-pix_fmt", "rgb24", str(out)])
            if out.exists():
                return out.read_bytes(), True
    raise EOFError(f"no frame at {t} s")


def stands(window: np.ndarray) -> bool:
    """Whether all frames of a window are one picture: one that is held, as a slide is, or
    the last good one, which ffmpeg shows on over a damaged place."""
    return len(window) > 1 and bool((window == window[0]).all())


def damage_under(path: str, first: float, last: float, beyond: float = 1.0) -> list[tuple[float, float]]:
    """The damaged places behind a picture that stands from `first` to `last`, none when the
    picture is held. `beyond` is how far past `last` such a place can end."""
    places, start = [], max(0.0, first - 1)
    try:
        while start < last and (place := damaged(path, start, last + beyond)):
            places.append(place)
            start = place[1]
    except subprocess.CalledProcessError:
        places.append((max(first, start), last))
    return places


def _check_undamaged(path: str, first: float, last: float) -> None:
    """Refuse a video whose picture stands in all stills from `first` to `last` because it
    is damaged there."""
    if places := damage_under(path, first, last):
        raise RuntimeError(f"the picture at {places[0][0]:.1f} s cannot be decoded, so the file is damaged there")


def extract_stills(path: str, times, max_side: int, rotation: int | None = None,
                   for_each: bool = False) -> list[np.ndarray]:
    """One RGB frame at each of `times`, (h, w, 3) uint8, upright and in
    the shape of the stored frame (non-square pixels are not stretched),
    shrunk only when a side is over `max_side`. A caption model takes any shape, so nothing is
    fitted to a box, and the shape can change within a video.

    A seek per still rather than a pass over the span: on a 4K 50 fps
    source, eight seeks into an 8 s window take 4.0 s and one pass over it
    4.7 s, and at fewer stills a second the gap grows. A picture that stands, as a slide
    does and the last one of a video until its end, comes once for all `times` in a row
    that show it, because each still is paid for, or once for each of them with `for_each`.
    That one judges a whole video, so damage, over which the last good picture would stand
    too, is an error.
    """
    stills, seen = [], []
    options = (*_needed_only(path, min((b - a for a, b in zip(times, times[1:])), default=1.0)),
               *ffbin.turn(rotation))
    changed = os.stat(path).st_mtime_ns
    for t in times:
        with suppress(EOFError):
            ppm, stands = _still(path, changed, f"{t:.3f}", max_side, options)
            seen.append((stands, t))
            if for_each or not stands or stills[-1:] != [ppm]:
                stills.append(ppm)
    for stands, row in itertools.groupby(seen, key=lambda s: s[0]):
        if for_each and stands:
            standing = [t for _, t in row]
            _check_undamaged(path, standing[0], standing[-1])
    return [_read_ppm(io.BytesIO(ppm)) for ppm in stills]


# How many segments may wait for a picture while the frames are read on, 3 MB each.
MAX_LATE = 16


class _Stills:
    """The pictures `extract_stills` would seek to, at the centre of each
    `step` seconds from where an ffmpeg run starts to read, taken from what
    that run decodes for its frames.

    ffmpeg sends every frame that can be one of them, one too many now and then,
    and the time of each. Counted instead, they would be off by all that came
    before a change of the picture's size, where ffmpeg starts its filters anew.

    Pictures and times come through a pipe each, emptied by a thread, because
    ffmpeg stands still when one of its pipes is full. It cannot run far ahead
    of the frames, so few pictures wait here at a time."""

    def __init__(self, step: float, max_side: int):
        self._step = step
        # A picture is the first frame that is not before its time. The
        # millisecond is what the times are rounded by.
        self._could_be_one = (f"settb=1/1000000,select='not(n)+gt(floor((t+0.001)/{step:.9f}-0.5),"
                              f"floor((prev_t-0.001)/{step:.9f}-0.5))'")
        self._max_side = max_side
        pictures, into_pictures = os.pipe()
        times, into_times = os.pipe()
        self.pass_fds = (into_pictures, into_times)
        self._open = True
        self._arrived = queue.SimpleQueue(), queue.SimpleQueue()
        self._half: list = []
        self._held: list[tuple[float, np.ndarray | None]] = []
        self._size: int | None = None
        self._ended = False
        for out, read, arrived in zip((times, pictures), (_read_time, _read_ppm), self._arrived):
            threading.Thread(target=self._receive, args=(out, read, arrived), daemon=True).start()

    def options(self, first: str = "") -> list[str]:
        """What ffmpeg is told to write besides the frames; `first`: see `_from`."""
        into_pictures, into_times = self.pass_fds
        shown = f"{first}{self._could_be_one},{fitted(self._max_side)}"
        as_they_come = ["-fps_mode", "passthrough", "-enc_time_base", "1:1000000"]
        return [
            *PICTURE, "-vf", shown, *as_they_come, *_AS_PPM, f"pipe:{into_pictures}",
            # ffmpeg stretches every picture to the shape of the first one. Here it
            # does not, and one column more gives 640x360 and 360x640 another size.
            *PICTURE, "-autoscale", "0",
            "-vf", f"{shown}:flags=neighbor,format=gray,pad=iw+1",
            *as_they_come, "-f", "framecrc", f"pipe:{into_times}"]

    @staticmethod
    def _receive(out: int, read, arrived: queue.SimpleQueue) -> None:
        # The errors are those of something cut off, by an ffmpeg that was stopped.
        with suppress(ValueError, IndexError), open(out, "rb") as file:
            while (what := read(file)) is not None:
                arrived.put(what)
        arrived.put(None)

    def close(self) -> None:
        """ffmpeg has the pipes, or has ended: only then do the pictures end."""
        if self._open:
            self._open = False
            for into in self.pass_fds:
                os.close(into)

    def _next(self, timeout: float) -> bool:
        """Take in one more picture and its time; False when they have not come."""
        try:
            while len(self._half) < 2:
                self._half.append(self._arrived[len(self._half)].get(timeout=timeout))
        except queue.Empty:
            return False
        (when, picture), self._half = self._half, []
        if when is None or picture is None:
            self._ended = True
        else:
            t, size = when
            self._size = self._size or size
            self._held.append((t, picture if size == self._size else None))
        return True

    def _time(self, i: int) -> float:
        """The earliest that picture `i` can be, rounded as a seek's time is; the
        millionth lets in a frame that lies exactly on it."""
        return round((i + 0.5) * self._step, 3) - 1e-6

    def there(self, end: int) -> bool:
        """Whether the pictures before number `end` have come."""
        while not self._ended and not (self._held and self._held[-1][0] >= self._time(end - 1)):
            if not self._next(timeout=0):
                return False
        return True

    def take(self, i: int, n: int) -> list[np.ndarray] | None:
        """Pictures `i` to `i + n - 1`, or None when the video stands still at one of them
        or one has another shape than the first of the video. Asked for in the order of
        time: the ones before `i` are let go. Waits for them, which nobody may do while
        ffmpeg has frames left to write."""
        while not self.there(i + n):
            if not self._next(ffbin.TIMEOUT_S):
                raise ffbin.FFmpegTimeout(f"ffmpeg produced no picture in {ffbin.TIMEOUT_S:.0f} s")
        self._held = [(t, picture) for t, picture in self._held if t >= self._time(i)]
        found = [next((p for t, p in self._held if 0 <= t - self._time(k) < STANDS_S), None)
                 for k in range(i, i + n)]
        return None if any(picture is None for picture in found) else found


def _stream_frames(path: str, fps: float, w: int, h: int, options=(),
                   stills: _Stills | None = None):
    """Yield (h, w, 3) frames from one sequential decode of the whole file.

    A whole-file decode has no fixed length, so it is held to ffbin.TIMEOUT_S
    per frame instead. Only time spent waiting on ffmpeg counts: the caller
    embedding a window between frames is not a stall. `stills`: see
    `extract_frames`.
    """
    first = ""
    if Path(path).suffix.lower() in WITHOUT_INDEX:
        # Counted from the start of the file as in `_from`, and not of the picture. Not
        # with -copyts: ffmpeg would leave a jump back in the times of a damaged file.
        about = probe(path)
        if time_jumps(path, about)[1]:
            options = [*KEEP_JUMPS, *options]
        options = [*past_damage(path), *options]
        first = f"setpts=PTS+{about['video_start'] - about['start_time']:.6f}/TB,"
    proc = subprocess.Popen(
        [ffmpeg_exe(), "-v", "error", *options, "-i", path, *PICTURE,
         "-vf", f"{first}{_fps(path, fps)},scale={w}:{h}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
         *(stills.options(first) if stills else ())],
        stdin=ffbin.NO_INPUT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        pass_fds=stills.pass_fds if stills else (),
    )
    if stills:
        stills.close()
    timeout = ffbin.TIMEOUT_S
    waiting_since = [None]
    stalled = threading.Event()
    done = threading.Event()

    def watch():
        while not done.wait(min(1.0, timeout / 10)):
            t = waiting_since[0]
            if t is not None and time.monotonic() - t > timeout:
                stalled.set()
                proc.kill()
                return

    threading.Thread(target=watch, daemon=True).start()
    size = w * h * 3
    try:
        while True:
            waiting_since[0] = time.monotonic()
            buf = proc.stdout.read(size)
            waiting_since[0] = None
            if stalled.is_set():
                raise ffbin.FFmpegTimeout(
                    f"ffmpeg produced no frame in {timeout:.0f} s")
            if len(buf) < size:
                ffbin.check_not_killed(proc.args[0], proc.wait(timeout))
                return
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        done.set()
        proc.stdout.close()
        proc.terminate()
        proc.wait()


def extract_windows(
    path: str, spans, n: int = 8, win: float = 8.0,
    w: int = FRAME_W, h: int = FRAME_H, rotation: int | None = None,
):
    """Yield (t0, t1, frames) per span, decoding the video once where it can.

    One ffmpeg per span decodes every second of footage twice at 50% overlap,
    and each call pays its own process start and seek: more than twice the time
    of a single pass, for the same pixels.

    A span is served from the sequential pass only when the pass samples the
    same instants the per-span seek would: the span must be exactly `win` long
    (so `fps=n/span` equals the pass rate) and must start on a frame of the
    pass's own grid. The last span of a video is on neither: the pass would give
    it other frames, so it keeps its own seek.

    A span in which the picture ends has fewer than `n` frames. `frames` is None
    for a span the file could not produce, as when it is cut off.
    Spans are yielded as the decode reaches them rather than in the order given;
    rows are keyed by segment id, so nothing downstream depends on the order.
    """
    for t0, t1, frames, _ in _windows(path, spans, n, win, w, h, rotation):
        yield t0, t1, frames


def windows_and_stills(path: str, spans, times_of, max_side: int, n: int = 8, win: float = 8.0,
                       rotation: int | None = None, w: int = FRAME_W, h: int = FRAME_H):
    """What `extract_windows` yields and, as a fourth value, the span's pictures
    at `times_of(t0, t1)`, the centres of equal slices of it, in the shape
    `extract_stills` gives them. The frames are the same to the byte, because
    ffmpeg only writes a second output from what it decodes for them anyway.

    A picture is the first frame at or after its time, as after a seek; where the
    container counts in whole frames, as AVI does, a seek can give the one before.
    Pictures that lie on no grid the pass over the video can take them from are
    sought one by one. None instead of the pictures says that they could not be
    had in time."""
    return _windows(path, spans, n, win, w, h, rotation, times_of, max_side)


def _picture_ends(path: str, last: float) -> bool:
    """Whether the picture itself is over after the frame at `last`, and not the file."""
    source = probe(path)
    end = picture_end(source)
    try:
        stop = last_frame_end(path, max(0.0, last - 1), end, source["start_time"])
    except (ffbin.FFmpegTimeout, ValueError):
        return False
    return stop is not None and stop >= end - BREAK_S


def _windows(path, spans, n, win, w, h, rotation, times_of=None, max_side=0):
    spans = list(spans)
    rate = n / win
    direct, seq = [], {}
    for t0, t1 in spans:
        idx = t0 * rate
        if abs((t1 - t0) - win) < 1e-6 and abs(idx - round(idx)) < 1e-6:
            seq.setdefault(round(idx) + n - 1, []).append((t0, t1))
        else:
            direct.append((t0, t1))

    def second_output(length: float, every: float) -> tuple[_Stills | None, float]:
        """The pictures of a run that reads `length` seconds for a frame each
        `every` seconds, and the seconds between two of them; none where they
        need frames that this run leaves out."""
        if times_of is None:
            return None, 0.0
        step = length / len(times_of(0.0, length))
        # shortcut: Windows hands ffmpeg no pipes beside the standard ones, so each picture
        # is sought there; send them through a socket when `mm process` is too slow there.
        lacks = os.name == "nt" or _needed_only(path, every) and not _needed_only(path, step)
        return None if lacks else _Stills(step, max_side), step

    def sought(t0: float, t1: float) -> list[np.ndarray] | None:
        with suppress(Exception):  # The frames of the span can be used all the same.
            return extract_stills(path, times_of(t0, t1), max_side, rotation) if times_of else None

    if seq:
        pending = dict(seq)
        buf: list[np.ndarray] = []
        stills, step = second_output(win, 1 / rate)
        # Never waits for a picture while frames come: over a gap in the video
        # ffmpeg repeats the last frame, and can stand still with a full pipe of
        # them before it comes to the picture.
        late = deque()

        def on_grid(t0: float) -> bool:
            return stills is not None and abs(t0 / step - round(t0 / step)) < 1e-6

        def there(t0: float) -> bool:
            return not on_grid(t0) or stills.there(round((t0 + win) / step))

        def pictures(t0: float, t1: float) -> list[np.ndarray] | None:
            return (stills.take(round(t0 / step), round(win / step)) if on_grid(t0)
                    else sought(t0, t1))

        i = -1
        for i, frame in enumerate(
                _stream_frames(path, rate, w, h,
                               [*_needed_only(path, 1 / rate), *ffbin.turn(rotation)], stills)):
            buf.append(frame)
            if len(buf) > n:
                buf.pop(0)
            late += [(t0, t1, np.stack(buf)) for t0, t1 in pending.pop(i, ())]
            while late and (there(late[0][0]) or len(late) > MAX_LATE):
                t0, t1, window = late.popleft()
                yield t0, t1, window, pictures(t0, t1) if there(t0) else None
        for t0, t1, window in late:
            yield t0, t1, window, pictures(t0, t1)
        # Where the file breaks off, no clip can be cut from a span that goes past it.
        ends = bool(pending) and _picture_ends(path, i / rate)
        for last, waiting in pending.items():
            got = i - last + n
            for t0, t1 in waiting:
                yield (t0, t1, np.stack(buf[-got:]), sought(t0, t1)) if ends and got > 0 else (
                    t0, t1, None, None)

    for t0, t1 in direct:
        dur = max(t1 - t0, 0.1)
        stills, step = second_output(dur, dur / n)
        try:
            frames = extract_frames(path, t0, t1, n=n, w=w, h=h, rotation=rotation, stills=stills)
            if not len(frames) and t0 + dur / n < picture_end(probe(path)) and _picture_ends(path, t0):
                # A slide that came before the span still stands in it, and the pass over
                # the video repeats such a picture too.
                from PIL import Image

                [slide] = extract_stills(path, [t0], max(w, h), rotation)
                frames = np.stack([np.asarray(Image.fromarray(slide).resize((w, h)))] * n)
        except (ffbin.FFmpegTimeout, ffbin.FFmpegKilled):
            raise
        except Exception:
            yield t0, t1, None, None
            continue
        finally:
            if stills:
                stills.close()
        yield t0, t1, frames, stills.take(0, round(dur / step)) if stills else sought(t0, t1)


def frame_batches(path: str, fps: float, batch: int = 64,
                  w: int = FRAME_W, h: int = FRAME_H, rotation: int | None = None):
    """Yield (frames, times) from one sequential decode of the whole file.

    Batched because a dense pass over a long clip does not fit in memory: an hour at
    5 fps is 18k frames, which is 6 GB of raster at this size.
    """
    buf, ts = [], []
    for i, f in enumerate(_stream_frames(path, fps, w, h, ffbin.turn(rotation))):
        buf.append(f)
        ts.append(i / fps)
        if len(buf) == batch:
            yield np.stack(buf), np.asarray(ts, dtype=np.float64)
            buf, ts = [], []
    if buf:
        yield np.stack(buf), np.asarray(ts, dtype=np.float64)

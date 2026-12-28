import functools
import json
import math
import ntpath
import os
import re
import sqlite3
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import click
import json5
import numpy as np

from . import ffbin
from .ffbin import ffmpeg_exe
from .guard import WriteRefused, output_folder, writable, write_text
from .hostpaths import in_container, on_host
from .manifest import PARTIAL
from .probe import (BREAK_S, damaged, frames_around, has_picture, interlaced, keyframe_before,
                    last_frame_end, last_packet, longest_gap, malformed, may_lack_its_end,
                    packet_times, picture_sizes, picture_span, probe, seek_delay,
                    unreadable_sound)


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
# A time this close to a frame means that frame: LosslessCut and others write
# the time of a frame with 3 or 6 digits, and rounding to 3 moves it this far.
ROUNDED_S = 0.0005
COLORS = ("color_range", "color_primaries", "color_trc", "colorspace")
# Screen recordings store one frame for as long as nothing changes. One that is
# held this long into a clip or up to its end is shown there: a guess at what a
# viewer sees, not measured.
HELD_S = 0.1

NOTHING_LEFT = "nothing to cut from {:.3f} s on: the part, or the video, ends at {:.3f} s"

# The type of an H.264 frame that nothing after it reaches behind, and those of
# HEVC.
IDR = 5
CLEAN = {"h264": (IDR,), "hevc": (19, 20)}
# H.265 stores each half of an interlaced frame as a picture of its own. ffmpeg
# decodes these without joining them, and x265 is not told that they are halves.
H265_FIELDS = ("this interlaced H.265 video would come out at half its height; cut single clips "
               "with --no-smart, which starts at the keyframe before")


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
        said = ""
        if encode:
            said = _reencode(path, start, end, part, encode, source, codec, rotation)
        elif smart:
            _check_size(path, [(start, end)])
            smart_cut(path, [(start, end)], part, rotation)
        else:
            _stream_copy(path, start, end, part, rotation)
        _check_undamaged(path, [(start, end)], part, said)
    return out, start, end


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
    """Refuse a cut that smartcut would give another size: it encodes in that of
    the video's start."""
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
    if not (complaints.strip() or after - before > BREAK_S or malformed(out, length, len(times))):
        return
    for start, end in spans:
        if place := damaged(path, start, end):
            raise RuntimeError("the video is damaged between {:.2f} and {:.2f} s, and the clip "
                               "would lack that; cut the parts before and after it".format(*place))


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
    # ffmpeg takes the format from the ending, and for .m4v one that smartcut writes
    # without a picture.
    m4v = Path(out).suffix.lower() == ".m4v"
    part = str(Path(out).with_name(PARTIAL + Path(out).name + (".mp4" if m4v else "")))
    try:
        yield part
        with note(part, out) if note else nullcontext():
            if Path(out).exists():
                raise NameTaken(out)
            os.rename(part, out)
    finally:
        if os.path.exists(part):
            os.remove(part)


def _without(unreadable: list[int]) -> list[str]:
    """ffmpeg's options to leave out the sound tracks that it cannot read. It cannot
    write one to MP4 or MKV, and a copy in a MOV lacks the settings of its format."""
    return [arg for i in unreadable for arg in ("-map", f"-0:a:{i}")]


def _say_rotation(clip: str, rotation: int) -> None:
    """Write into a finished clip how far players turn it; its packets stay as
    they are. smartcut only copies what the source says."""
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
                           "`mm rotate` set it; cut single clips with --re-encode")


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
            [ffmpeg_exe(), "-y", "-v", "error", *before, *ffbin.turn(rotation), "-i", path, *after,
             *mapping, *left_out, "-c", "copy", "-avoid_negative_ts", "make_zero", out],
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


def _complete_cutter(cutter) -> None:
    """Eight things smartcut 1.7 leaves out.

    It muxes the frames it re-encodes without a packet duration.
    The MP4's last sample then lasts 0, its edit list ends where that sample
    starts, and every decoder drops the last frame of a cut that ends between
    keyframes (upstream skeskinen/smartcut#27, unanswered). Gives each such
    packet one frame's duration; remuxed source packets keep their own.

    A GOP that does not start with an IDR frame can need the GOP before it.
    smartcut encodes the frames that do again in HEVC, but fails when that is
    the file's first and has no decode times, as in MKV. In H.264 it copies
    them all, and a decoder drops frames. Encodes such a GOP again, unless it
    follows the copy of the GOP before it.

    A part that starts while a frame is held has no picture until the next one,
    and one that ends so is too short, because the frame gets the length of any
    other. Shows the frame at each start in the source's `held_starts`, and once
    more before each end in its `held_ends`. An MP4 ends with the frame that is
    decoded last, which has to be that one: with B-frames it is not.

    It encodes interlaced frames as progressive ones, which a player shows with
    both fields at once.

    It encodes the ends of a lossless video with loss. ffmpeg's H.264 decoder,
    which many players use, shows garbage when lossless frames follow others.

    It encodes AV1 as 8-bit 4:2:0 without the source's color tags, and at the
    default speed of ffmpeg's encoder, where a frame takes seconds. The fastest
    normal one is seven times as slow as the realtime mode, which also keeps the
    picture better at the same `crf`, with 5% more bytes for these frames.
    AV1, VP9 and HEVC from x265 it holds down to the bit rate of the source, which
    encoded a second time looks worse.

    With B-frames, the first frames it copies are decoded at the times of frames
    before the clip. Behind a frame that was held for a minute that is a minute
    before the start, and the file counts it into its length. So it does with a
    frame's duration, which in the source is the time until the next is decoded,
    not shown.

    More than two minutes before the GOP it looks for, it seeks to 30 s before
    it. Where no keyframe lies in between, that is the same place again, and it
    never ends. Seeks once for each GOP."""
    if getattr(cutter, "_completed", False):
        return
    from av.codec.context import Flags

    segment, finish, fetch_frame = cutter.segment, cutter.finish, cutter.fetch_frame
    init, init_encoder, remux_segment = cutter.__init__, cutter.init_encoder, cutter.remux_segment
    fetch_packet = cutter.fetch_packet

    def with_the_same_colors(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if self.codec_name == "libaom-av1":
            self.out_stream.codec_context.pix_fmt = self.in_stream.codec_context.pix_fmt
            for part in COLORS:
                setattr(self.out_stream.codec_context, part, getattr(self.in_stream.codec_context, part))

    def as_the_source_needs(self):
        init_encoder(self)
        if self.media_container.lossless:
            del self.encoding_options["crf"]  # which goes before `qp`, and at 10 bits has loss at 0
            self.encoding_options["qp"] = "0"
        if self.codec_name == "av1":
            self.encoding_options |= {"usage": "realtime", "cpu-used": "8"}
            self.encoding_options |= {part: str(int(getattr(self.in_stream.codec_context, part)))
                                      for part in COLORS}
        if self.codec_name in ("av1", "vp9"):
            self.encoding_options["b"] = "0"
        elif self.codec_name == "hevc" and "crf" in self.encoding_options:
            self.encoding_options["x265-params"] += (
                f":crf={self.encoding_options['crf']}:strict-cbr=0:vbv-maxrate=0:vbv-bufsize=0")
        if self.media_container.held_ends:
            self.encoding_options["bf"] = "0"
            if "x265-params" in self.encoding_options:  # these hold the source's own number
                self.encoding_options["x265-params"] += ":bframes=0"

    def one_frame(self):
        lasts = 1 / self.in_stream.guessed_rate
        # A frame that is repeated before an end has to come after the one it repeats.
        return min(lasts, HELD_S / 2) if self.media_container.held_ends else lasts

    def with_held_frames(self, *args, **kwargs):
        def shown_at(t):
            frame = self.shown
            frame.pts, frame.time_base = math.ceil(t / self.in_time_base), self.in_time_base
            return frame

        start = self.held_start
        for frame in fetch_frame(self, *args, **kwargs):
            if frame.interlaced_frame and self.codec_name == "hevc":
                raise RuntimeError(H265_FIELDS)
            if frame.interlaced_frame and not self.enc_codec.is_open:
                self.enc_codec.flags |= Flags.interlaced_dct | Flags.interlaced_me
            if start is not None and frame.pts * (frame.time_base or self.in_time_base) >= start:
                yield shown_at(start)
                start = None
            # Kept for the next part too, which can start while it is still held.
            self.shown = frame
            yield frame
        if start is not None:
            yield shown_at(start)
        if self.held_end is not None:
            self.media_container.repeated += 1
            yield shown_at(self.held_end - one_frame(self))

    def filled(self, packets):
        frame = round(one_frame(self) / self.out_time_base)
        for p in packets:
            p.duration = p.duration or frame
        shown = sorted(packets, key=lambda p: p.pts)
        for p, following in zip(shown, shown[1:]):
            p.duration = max(1, min(p.duration, following.pts - p.pts))
        return packets

    def decoded_close_to_the_start(self, s):
        packets, frame = remux_segment(self, s), round(one_frame(self) / self.out_time_base)
        early = [p for p in packets if p.dts is not None and p.dts < 0]
        for i, p in enumerate(early):
            p.dts = max(p.dts, (i - len(early)) * frame)
        return packets

    def seeking_once(self, *args):
        source, sought = self.input_av_container, set()

        def seek(t, **kwargs):
            if t not in sought:
                sought.add(t)
                source.seek(t, **kwargs)

        self.input_av_container = _Instead(source, seek=seek)
        try:
            yield from fetch_packet(self, *args)
        finally:
            self.input_av_container = source

    def needs_the_gop_before(self, gop):
        source = self.media_container
        if self.last_remuxed_segment_gop_index == gop - 1:
            return False
        if self.codec_name == "h264" and not source.gop_has_rasl[gop]:
            # Behind other frames its B-frames are put in the wrong order.
            return (source.gop_start_nal_types[gop] != IDR and self.segment_start_in_output > 0
                    and self.in_stream.codec_context.has_b_frames)
        untimed = source.gop_start_times_dts[gop - 1] == -100_000_000   # smartcut's own mark
        return source.gop_has_rasl[gop] and (self.codec_name == "h264" or untimed)

    def decodable(self, s):
        source = self.media_container
        self.held_start = s.start_time if s.start_time in source.held_starts else None
        self.held_end = s.end_time if s.end_time in source.held_ends else None
        if (needs_the_gop_before(self, s.gop_index) or s.gop_index == 0 and source.starts_beside
                or self.held_end is not None and self.codec_name in CLEAN):
            s.require_recode = True
        if not s.require_recode:  # a copied frame keeps the time it has in the source
            self.held_end = None
        return segment(self, s)

    cutter.segment = lambda self, s: filled(self, decodable(self, s))
    cutter.finish = lambda self: filled(self, finish(self))
    cutter.fetch_frame = with_held_frames
    cutter.__init__ = with_the_same_colors
    cutter.init_encoder = as_the_source_needs
    cutter.remux_segment = decoded_close_to_the_start
    cutter.fetch_packet = seeking_once
    cutter._completed = True


class _Instead:
    """`of`, with some of its attributes replaced."""

    def __init__(self, of, **replaced):
        self.__dict__.update(replaced, of=of)

    def __getattr__(self, name):
        return getattr(self.of, name)


def _open_known(path: str, *args, **kwargs):
    """A video for smartcut 1.7, which asks every sound track for its decoder,
    without those that ffmpeg cannot read, such as an iPhone's spatial sound."""
    import av

    video = av.open(path, *args, **kwargs)
    known = [s for s in video.streams.audio if s.codec_context is not None]
    return _Instead(video, streams=_Instead(video.streams, audio=known))


def _mend(container) -> None:
    """Two kinds of file that smartcut 1.7 reads wrong.

    In a recording that starts between two keyframes, it takes the end of the
    frames before the first one for the end of the first GOP. Every GOP then
    has the end of the one before it, and the clip gets no picture.

    A cut starts at the first GOP, wherever the file does. A recording can start
    with sound alone, which is then left out. A video trimmed without encoding
    starts at a keyframe before its start and hides what comes too early, which
    is then copied too. The GOP that the file starts in is encoded from there,
    as one with those before it when its first frames can need them."""
    if len(container.gop_end_times_dts) > len(container.gop_start_times_dts):
        del container.gop_end_times_dts[0]
    gops, start = container.gop_start_times_pts_s, container.start_time
    codec = container.video_stream.codec_context.name
    while len(gops) > 1 and gops[1] <= start:
        joined = codec in CLEAN and container.gop_start_nal_types[1] not in CLEAN[codec]
        for of_each in (gops, container.gop_start_times_dts, container.gop_start_nal_types,
                        container.gop_leading_end_dts, container.gop_has_rasl):
            del of_each[1 if joined else 0]
        del container.gop_end_times_dts[0]
    container.starts_beside = (gops[0] < start - ROUNDED_S or gops[0] - start > HELD_S
                               and codec in CLEAN)
    if container.starts_beside:
        gops[0] = start


def _mark_open_gops(container, start: float, end: float) -> None:
    """Tell smartcut which H.264 GOPs between `start` and `end` begin with an
    IDR frame, and which show frames before their first one. It looks for the
    second only in HEVC, as `gop_has_rasl`, and for the first only at the start
    of a packet, where an MP4 can hold something else."""
    if (container.video_stream.codec_context.name != "h264"
            or all(nal == IDR for nal in container.gop_start_nal_types)):
        return
    import av
    from av.bitstream import BitStreamFilterContext
    from smartcut.nal_tools import get_h264_nal_unit_type

    shown = np.array([float(t) for t in container.gop_start_times_pts_s])
    first = int(np.searchsorted(shown, start, side="right")) - 1
    seen = set()
    with av.open(container.path, metadata_errors="ignore") as source:
        video = source.streams.video[0]
        annexb = BitStreamFilterContext("h264_mp4toannexb", video)
        if first > 0:
            source.seek(container.gop_start_times_dts[first], stream=video)
        for packet in source.demux(video):
            if packet.pts is None or not packet.is_keyframe:
                continue
            t = float(packet.pts * packet.time_base)
            gop = max(0, int(np.searchsorted(shown, t, side="right")) - 1)  # 0 if hidden
            if shown[gop] > end:
                break
            if gop not in seen:
                seen.add(gop)
                nal = get_h264_nal_unit_type(b"".join(map(bytes, annexb.filter(packet))))
                container.gop_start_nal_types[gop] = nal
                container.gop_has_rasl[gop] = nal != IDR and t > shown[gop]


def _is_lossless(container) -> bool:
    """Whether an H.264 video is stored without loss, which only its headers say."""
    if (container.video_stream.codec_context.name != "h264"
            or "4:4:4" not in (container.video_stream.codec_context.profile or "")):
        return False
    said = ffbin.run([ffmpeg_exe(), "-v", "info", "-nostats", "-i", container.path, "-map", "0:v:0",
                      "-c", "copy", "-frames:v", "1", "-bsf:v", "trace_headers", "-f", "null", "-"],
                     check=True, capture_output=True, text=True, errors="replace").stderr
    return re.search(r"qpprime_y_zero_transform_bypass_flag\s+1 = 1", said) is not None


def _starts_clean(container, start: float, end: float) -> bool:
    """Whether no GOP between `start` and `end` needs the one before it, as in
    the files of most cameras."""
    clean = CLEAN.get(container.video_stream.codec_context.name, ())
    shown = [float(t) for t in container.gop_start_times_pts_s]
    first = max(0, int(np.searchsorted(shown, start, side="right")) - 1)
    return all(nal in clean
               for nal, t in zip(container.gop_start_nal_types[first:], shown[first:]) if t < end)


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


class _NoPackets:
    """What smartcut asks of a track, for one that adds nothing."""

    def segment(self, _):
        return []

    finish = list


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
    """Frame-accurate export via the `smartcut` package (optional extra): the
    `spans` of `path`, in time order and apart from each other, as one video.

    Stream copy can only begin on a keyframe, so a plain copy snaps
    backwards and hands back up to one GOP of footage nobody asked for
    (0.48 s on the Canon sources here). smartcut recodes only the GOPs
    it has to at both ends and passes the rest through untouched: the
    copied interior decodes bit-identically to the source.

    Pinned deliberately. The package was deprecated in February 2026, but
    it is MIT, pure Python, and its only heavy dependency is PyAV; if a
    future PyAV breaks it, vendoring the five modules it uses is the
    escape hatch. Do not replace it with hand-rolled ffmpeg calls — that
    is what this code used to be, and it cut four frames early on real
    50 fps footage while passing its own tests.
    """
    try:
        from fractions import Fraction

        from smartcut.cut_video import (AudioExportInfo, AudioExportSettings,
                                        VideoCutter, VideoExportMode,
                                        VideoExportQuality, VideoSettings,
                                        smart_cut as _smart_cut)
        from smartcut import media_container
    except ImportError as exc:  # pragma: no cover - depends on install extras
        raise RuntimeError(
            "smart cut needs the 'smartcut' extra: pip install -e '.[smartcut]'"
        ) from exc
    _complete_cutter(VideoCutter)

    media_container.av_open = _open_known
    try:
        container = media_container.MediaContainer(path)
    except BlockingIOError as e:  # what ffmpeg says when it finds no packet for long
        raise RuntimeError(f"smart cut failed: it cannot read this file to its end ({e.strerror}), "
                           "as when a place in it is damaged; try single clips with --no-smart "
                           "or --re-encode, and check them") from e
    container.av_container = container.av_container.of

    def exact(t: float) -> Fraction:
        """The time of the frame that `t` means, or `t` between two frames.
        smartcut compares exactly, and a rounded time is off its frame."""
        t, times = Fraction(t), container.video_frame_times
        i = np.searchsorted(times, t + container.start_time)
        near = min((f - container.start_time for f in times[max(0, i - 1):i + 1]),
                   key=lambda f: abs(f - t), default=t)
        # The file's start is itself rounded to a microsecond.
        if abs(near - t) <= ROUNDED_S + 1e-6:
            return near
        # With only keyframes, as in ProRes, the next frame's time gives the
        # same picture and leaves nothing to encode, which smartcut cannot do
        # in most such codecs. Behind a frame that is held for longer, it would
        # give the clip another length, so there H.264 and HEVC are encoded, and
        # the others fail.
        if only_keyframes:
            following = times[i] - container.start_time if i < len(times) else container.duration
            held = Fraction(3, 2) / container.video_stream.guessed_rate
            if following - t < (held if source_codec in CLEAN else max(held, HELD_S)):
                return following
        return t

    def keep_date(output):
        # smartcut copies no tags. A factory is its one hook that gets the
        # output file before the header, which holds the date, is written.
        if shot_at := container.av_container.metadata.get("creation_time"):
            output.metadata["creation_time"] = shot_at
        return _NoPackets()

    try:
        source_codec = container.video_stream.codec_context.name
        if source_codec == "h264" and container.av_container.format.name == "avi":
            raise RuntimeError("smart cut failed: an AVI does not say when its H.264 frames "
                               "are shown; try single clips with --re-encode")
        color = container.video_stream.codec_context.pix_fmt or ""
        if source_codec == "h264" and color.startswith("gbrp"):
            raise RuntimeError("smart cut failed: it cannot encode RGB color; try single clips "
                               "with --no-smart, which keeps it, or with --re-encode")
        _mend(container)
        only_keyframes = len(container.video_keyframe_indices) == len(container.video_frame_times)
        times = [t - container.start_time for t in container.video_frame_times]
        frames, container.repeated = 0, 0
        begins, ends = None, 0
        container.held_starts, container.held_ends = set(), set()
        asked, spans = spans, [(exact(start), exact(end)) for start, end in spans]
        for (start, end), (a, b) in zip(spans, asked):
            # smartcut writes such a part without a picture and reports nothing.
            first, last = np.searchsorted(container.video_frame_times, [
                start + container.start_time, end + container.start_time])
            stop, copied = end + container.start_time, False
            # smartcut then takes all that is left, and rounds to a microsecond.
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
            first = max(first, container.video_keyframe_indices[0])  # none before can be shown
            if first >= last:
                raise RuntimeError(f"no picture between {a:.3f} and {b:.3f} s")
            frames += int(last - first)
            # Sound before the first GOP is left out, see _mend.
            start = max(start, container.gop_start_times_pts_s[0] - container.start_time)
            if begins is None:
                begins = 0 if held else times[first] - start
            # What is copied to its end stops where the source's own picture does.
            ends += (times[-1] if copied else end) - start
        whole = [float(t + container.start_time) for t in (spans[0][0], spans[-1][1])]
        _mark_open_gops(container, *whole)
        audio = [AudioExportSettings(codec="passthru")] * len(container.audio_tracks)
        try:
            container.lossless = _is_lossless(container)
            failure = _smart_cut(
                container,
                spans,
                out,
                audio_export_info=AudioExportInfo(output_tracks=audio),
                video_settings=VideoSettings(VideoExportMode.SMARTCUT,
                                             VideoExportQuality.NEAR_LOSSLESS, "copy"),
                log_level="error",
                external_generator_factories=[keep_date],
            )
            # smartcut loses frames of some rare kinds, such as MPEG-2 with open
            # GOPs, and reports nothing. Counting decodes the whole clip.
            if failure is None and not only_keyframes and not _starts_clean(container, *whole):
                if (got := _frames(out) - container.repeated) != frames:
                    failure = RuntimeError(f"{got} of {frames} frames came out")
            if failure is None:
                _check_picture(out, begins, ends, container.video_stream.guessed_rate,
                               bool(container.audio_tracks))
        except Exception as exc:   # it returns some and raises others
            failure = exc
    finally:
        container.close()
    if failure is not None:
        no_help = isinstance(failure, (OSError, ffbin.FFmpegKilled)) or H265_FIELDS in str(failure)
        way_out = "" if no_help else (
            "; try single clips with --re-encode"
            + ("" if source_codec in _SOURCE_CODEC else " --codec h264, or prores for editing"))
        raise RuntimeError(f"smart cut failed: {failure}{way_out}") from failure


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
    end = min(end, length)
    keyframe = keyframe_before(path, start, offset, missing=None)
    seek = max(0.0, (keyframe or 0.0) - 1)
    cmd = [ffmpeg_exe(), "-y", "-v", "error", "-copyts"]
    # Without a seek to 0, after which an FLV gives no picture.
    cmd += ["-ss", f"{seek:.6f}"] if seek else []
    # Turned below and not here, because ffmpeg would do it before the two half
    # pictures of an interlaced frame are merged.
    cmd += [*ffbin.turn(None if rotation is None else 0),
            "-i", path, "-ss", f"{max(0.0, start + offset - ROUNDED_S):.6f}",
            "-t", f"{end - start:.6f}", "-map", "0:v:0"]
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
        cmd += ["-b:v", str(source["bit_rate"])]
    # -t counts from the first frame kept, which can be later than `start`.
    filters, shown = [f"trim=end={end + offset - ROUNDED_S:.6f}"], "PTS"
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
    if held_start:
        filters = [f"trim=start={held + offset - ROUNDED_S:.6f}:end={end + offset - ROUNDED_S:.6f}"]
        shown = f"max(PTS\\,{tick(start)})"
    held, _ = frames_around(path, end, max(0.0, keyframe_before(path, end, offset) - 1), offset)
    held_end = held is not None and end - max(start, held) > HELD_S
    if held_end:
        # Once more just before the end, because not every file can say how long
        # its last frame lasts.
        filters.append("tpad=stop=1:stop_mode=clone")
        shown = f"if(gt(PTS\\,{tick(held)})\\,{end + offset - 0.04:.6f}/TB\\,{shown})"
    if held_end or Path(out).suffix.lower() == ".avi":
        # The last frame has to be decoded last, see _complete_cutter, and an AVI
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
            f"duration=min(DURATION\\,{end - start + ROUNDED_S:.6f}/TB-PTS)"]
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
    _check_picture(out, begins, end - start, encode.fps or source["fps"],
                   encode.audio and source["has_audio"])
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
        if out.exists():
            taken.append(str(out))
            continue
        if manifest is not None:
            try:
                manifest.add_project(out, video_id, path)
            except sqlite3.Error as e:
                click.echo(f"{on_host(out)} cannot be noted in the data folder ({e}): after an export from "
                           "LosslessCut, `mm cut` finds its video only by the name", err=True)
        write_project(out, path, [
            {"start": h["t0"], "end": h["t1"], "name": f"{query}? #{rank}"}
            for rank, h in sorted(video_hits, key=lambda rh: rh[1]["t0"])])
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


@functools.cache  # once, not for each project
def _say_other_drive(here: str, there: str) -> None:
    click.echo(f"LosslessCut cannot open the projects on {here} whose videos are on {there}: it finds a video "
               "only on the project's own drive. Search again with the results on that drive", err=True)


def write_project(out: Path, path: str, segments: list[dict]) -> None:
    """Every segment needs a `name`, or LosslessCut does not open the project."""
    video, folder = on_host(path), on_host(out.parent)
    drives = [ntpath.splitdrive(p)[0].upper() for p in (folder, video)]
    if drives[0] != drives[1]:
        _say_other_drive(*drives)
    try:
        video = os.path.relpath(video, folder)
    except ValueError:  # Windows has no relative path from one drive to another.
        pass
    write_text(out, json.dumps({
        "version": 2,
        "mediaFileName": video,
        "cutSegments": segments,
    }, indent=2))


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
                rotation: Callable[[str], int | None] = lambda video: None):
    """Cut every segment of a project into `out_dir`, exactly as it is.

    A segment whose name ends in a rank (`kong vault? #2`) gets it in front,
    `02_<video>-<from>-<to><ext>`, so a folder sorts best match first. A
    taken name or a failed cut is recorded and the next segment still runs.
    `note` is entered for each clip, see `_new_clip`, and `rotation(video)` says
    how far it is turned, see `Manifest.rotation`.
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
                                      rotation=turned)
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
                 ) -> tuple[str, str, list[tuple[float, float]]]:
    """Write a project's segments as one video, `<project><ext>`, or
    `<project>-joined<ext>` when the source itself has that name, cut as
    `cut_project` cuts by default. They follow each other as in the source,
    and where two overlap, as widened search hits can, the moment is in it
    once. One segment that cannot be cut ends it, so a joined video never
    lacks a part. `note` and `rotation` are as in `cut_project`. Returns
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
            smart_cut(video, parts, part, rotation(video))
            _check_undamaged(video, parts, part)
        except Exception as e:
            raise click.ClickException(f"{on_host(project)}: {e}") from e
    return out, video, parts

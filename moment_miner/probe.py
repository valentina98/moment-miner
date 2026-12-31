import functools
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import threading
from contextlib import suppress

from . import ffbin
from .ffbin import ffprobe_exe
from .timefmt import parse_ts

# A time this close to a frame means that frame: LosslessCut and others write
# the time of a frame with 3 or 6 digits, and rounding to 3 moves it this far.
ROUNDED_S = 0.0005
# Screen recordings store one frame for as long as nothing changes. One that is
# held this long into a clip or up to its end is shown there: a guess at what a
# viewer sees, not measured.
HELD_S = 0.1
# H.265 stores each half of an interlaced frame as a picture of its own. ffmpeg
# decodes these without joining them, and x265 is not told that they are halves.
H265_FIELDS = ("this interlaced H.265 video would come out at half its height; cut single clips "
               "with --no-smart, which starts at the keyframe before")

# The last frame of a whole file can end a little before the length its
# container gives; a gap longer than this is a break.
BREAK_S = 0.5
# ffmpeg closes a jump ahead in the times of an MPEG file from this length on, unless it
# is told not to with KEEP_JUMPS. Only for a picture that is held: after a single wrong time
# ffmpeg would then move all that follows.
CLOSED_S = 10.0
KEEP_JUMPS = ["-dts_delta_threshold", "1000000"]
# No picture is held longer than this. ffprobe also shows a jump back of over a minute as
# one ahead by a day.
HELD_AT_MOST_S = 3600.0
# So many bytes of an MPEG file in which no packet is found are damage. A recording is
# padded with fewer from one picture to the next.
DAMAGED_BYTES = 256 << 10
# How far apart the places are at which the size of the picture is looked at. A
# broadcast or a shared screen keeps one for longer than this.
SIZE_STEP_S = 5.0


def probe(path: str) -> dict:
    try:
        out = ffbin.run(
            [ffprobe_exe(), "-v", "error", "-print_format", "json",
             "-show_format", "-show_streams", path],
            capture_output=True, text=True, check=True,
        ).stdout
    except subprocess.CalledProcessError as e:
        why = (e.stderr.strip().splitlines() or ["no reason given"])[-1].removeprefix(f"{path}: ")
        raise RuntimeError(f"not a video that can be read: {why}") from e
    info = json.loads(out)
    # Without a cover, which some files name first: `V` is the same for ffmpeg.
    pictures = [s for s in info["streams"] if s["codec_type"] == "video"
                and not s.get("disposition", {}).get("attached_pic")]
    v = pictures[0] if pictures else None
    if v is None:
        raise ValueError(f"no video stream: {path}")
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    # Cameras keep the start timecode on a data track (Canon's tmcd), others
    # on the video stream or the file, an MKV in capitals.
    timecode = next((said for part in (*info["streams"], info["format"])
                     for name, said in (part.get("tags") or {}).items()
                     if name.lower() == "timecode"), None)
    duration = float(info["format"].get("duration") or v.get("duration") or 0)
    said = next((d for d in v.get("side_data_list") or () if "rotation" in d), {})
    return {
        "duration": duration,
        # The picture's own length, because sound can go on after the last
        # frame; 0 where the file does not say (FLV, WMV, MPEG).
        # For some MKVs ffprobe gives the length of the file as the stream's.
        "video_duration": float(_duration_tag(v) or v.get("duration") or 0),
        # MPEG-TS timestamps do not start at 0.
        "start_time": float(info["format"].get("start_time") or 0),
        "video_start": float(v.get("start_time") or info["format"].get("start_time") or 0),
        # When the camera was set. Reported, never depended on: a camera with
        # an unset clock writes a wrong time rather than none.
        "shot_at": (info["format"].get("tags") or {}).get("creation_time"),
        "width": v.get("width"),
        "height": v.get("height"),
        # How far players turn the picture, clockwise in degrees; ffprobe counts
        # the other way round.
        "rotation": -int(said.get("rotation", 0)) % 360,
        "mirrored": _mirrors(said.get("displaymatrix", "")),
        "container": info["format"].get("format_name", ""),
        "codec": v.get("codec_name"),
        "b_frames": bool(v.get("has_b_frames")),
        "profile": v.get("profile"),
        "bit_rate": int(v["bit_rate"]) if v.get("bit_rate") else None,
        "timecode": timecode,
        "timecode_tracks": [s["index"] for s in info["streams"] if s.get("codec_tag_string") == "tmcd"],
        "picture_tracks": len(pictures),
        "has_audio": a is not None,
        "audio_start": float((a or {}).get("start_time") or info["format"].get("start_time") or 0),
        "subtitles": any(s["codec_type"] == "subtitle" for s in info["streams"]),
        "pix_fmt": v.get("pix_fmt"),
        "fps": _ratio(v.get("r_frame_rate")),
        "audio_codec": (a or {}).get("codec_name"),
        "audio_codecs": [s.get("codec_name") for s in info["streams"] if s["codec_type"] == "audio"],
        "audio_rate": (a or {}).get("sample_rate"),
        "audio_channels": (a or {}).get("channels"),
    }


def time_jumps(path: str, source: dict) -> tuple[float | None, bool, bool]:
    """Where the times of an MPEG file jump, so that ffmpeg gives others when it reads the
    whole file than after a seek: the second at which another recording begins, None when
    none does, whether a picture is held for so long that it needs KEEP_JUMPS, as over a
    damaged place, and whether the sound stops for so long. `source` is what `probe` says of
    the file. Reads the file once without decoding it. RuntimeError when a time of the picture
    is wrong as well, because with KEEP_JUMPS ffmpeg then moves all that follows it."""
    listed = ffbin.run(
        [ffprobe_exe(), "-v", "error", "-show_entries",
         "packet=codec_type,stream_index,dts_time,size,pos", "-of", "csv=p=0:nk=1",
         *past_damage(path), path],
        decodes_s=source["duration"], capture_output=True, text=True)
    ffbin.check_not_killed(listed.args[0], listed.returncode)
    times: dict[str, dict[int, list[float]]] = {"video": {}, "audio": {}}
    # Where the packet with each time lies, less the bytes of all packets before it: from one
    # to the next this grows by what belongs to no packet. Many small frames have no place of
    # their own, because they begin in the middle of a packet of the file.
    unread: dict[float, int] = {}
    passed = last = 0
    for line in listed.stdout.splitlines():
        kind, stream, time, size, pos = line.split(",")[:5]
        if kind in times and time != "N/A":
            times[kind].setdefault(int(stream), []).append(float(time))
            if kind == "video":
                unread[float(time)] = last = last if pos == "N/A" else int(pos) - passed
        passed += int(size)
    # The first stream of each kind, as everywhere else.
    picture, sound = (min(streams.items(), default=(0, []))[1] for streams in times.values())

    def goes_on(before: float, now: float) -> bool:
        return before - BREAK_S <= now <= before + CLOSED_S

    def held(before: float, now: float) -> bool:
        """Whether one picture stands from `before` to `now`, as a slide does. The sound
        then goes on in the middle, unless the file is damaged there; a file without sound
        does not say."""
        middle = (before + now) / 2
        return before < now < before + HELD_AT_MOST_S and (
            not sound or unread[now] - unread[before] > DAMAGED_BYTES
            or any(abs(t - middle) < 1 for t in sound))

    # A single wrong time is damage.
    wrong = None
    while len(picture) > 1 and not goes_on(*picture[:2]):
        if picture.pop(0) > picture[0]:
            wrong = 0.0
    # A wrong time in the sound leaves a jump back.
    pauses = [now - before for before, now in zip(sound, sound[1:]) if not goes_on(before, now)]
    silent = bool(pauses) and all(0 < pause < HELD_AT_MOST_S for pause in pauses)
    before, holds = picture[0] if picture else 0.0, False
    for now, after in zip(picture, picture[1:]):
        if not goes_on(before, now):
            if not goes_on(now, after):
                if not before < now < after:  # as the pictures of a slide show do
                    wrong = before - picture[0]
                continue
            if not held(before, now):
                return before - picture[0], holds, silent
            holds = True
        before = now
    if holds and wrong is not None:
        raise RuntimeError(f"one of its times is wrong at about {wrong:.1f} s, and elsewhere it has no "
                           f"new picture for over {CLOSED_S:.0f} s, so what follows cannot be read at its own time")
    return None, holds, silent


def picture_end(source: dict) -> float:
    """The second of the file at which the picture of `source`, as `probe` gives
    it, ends; infinite where the file does not say."""
    if not source["video_duration"]:
        return math.inf
    # ffmpeg writes into an MKV when the picture ends, not how long it is.
    # shortcut: mkvmerge writes how long, which is too early for a picture that starts
    # late; tell the two apart by `_STATISTICS_TAGS` when such a file loses its end.
    began = 0 if "matroska" in source["container"] else source["video_start"]
    return began - source["start_time"] + source["video_duration"]


def _mirrors(matrix: str) -> bool:
    """Whether players mirror the picture, by ffprobe's print of the display
    matrix: a line for each row, its number in front."""
    rows = [[int(n) for n in line.partition(":")[2].split()] for line in matrix.split("\n") if line]
    return bool(rows) and rows[0][0] * rows[1][1] < rows[0][1] * rows[1][0]


def unreadable_sound(path: str) -> list[int]:
    """Which sound tracks have no decoder, counted from 0, such as the spatial
    sound an iPhone stores beside the stereo track. Asked of PyAV, because
    smartcut and faster-whisper read with it: ffprobe also names formats that
    nothing here can decode. None without PyAV, which those two bring."""
    try:
        import av
    except ImportError:
        return []
    with av.open(path, metadata_errors="ignore") as video:
        return [i for i, s in enumerate(video.streams.audio) if s.codec_context is None]


def _duration_tag(stream: dict) -> float | None:
    """A stream's length as Matroska keeps it, in a tag ("00:00:20.000000000")
    that can carry a language, as in `DURATION-eng`."""
    for key, value in (stream.get("tags") or {}).items():
        if key.partition("-")[0] == "DURATION":
            try:
                return parse_ts(value)
            except ValueError:
                pass
    return None


def has_picture(path: str) -> bool:
    """Whether a file just written holds a video packet. ffmpeg calls one of
    sound alone, or of nothing, a success."""
    done = ffbin.run(
        [ffprobe_exe(), "-v", "error", "-select_streams", "V:0", "-show_entries", "packet=size",
         "-of", "csv=p=0", "-read_intervals", "%+#1", path],
        capture_output=True, text=True,
    )
    ffbin.check_not_killed(done.args[0], done.returncode)
    return bool(done.stdout.strip())


def may_lack_its_end(path: str) -> bool:
    """Whether an MP4, MOV, MKV or WebM looks like an interrupted copy: it ends in zeros,
    or is shorter than its headers say. Reads a few bytes of it."""
    size, at = os.path.getsize(path), 0
    with open(path, "rb") as f:
        head = f.read(8)
        mkv = head[:4] == b"\x1aE\xdf\xa3"
        if not mkv and head[4:] not in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"):
            return False
        f.seek(max(0, size - 4096))
        if not any(f.read()):
            return True
        if mkv:  # a header, then one part with the rest
            for _ in range(2):
                f.seek(at + 4)
                field = f.read(8).ljust(8, b"\0")
                n = 9 - field[0].bit_length()
                length = int.from_bytes(field[:n], "big") - (1 << 7 * n)
                if n > 8 or length == (1 << 7 * n) - 1:  # the size is not known
                    return False
                at += 4 + n + length
            return at > size
        while at + 16 <= size:
            f.seek(at)
            length, _, long_length = struct.unpack(">I4sQ", f.read(16))
            length = long_length if length == 1 else length
            if length < 8:  # 0 is a part that goes on to the end, however long that is
                return False
            at += length
    return at > size


def last_frame_end(path: str, start: float, end: float, offset: float = 0.0) -> float | None:
    """When the last frame that decodes in [start, end] stops being shown, or
    None when none does. `offset` is the file's `start_time`.

    Decodes, because an MP4 lists every packet up front: one whose tail is
    zeros, as an interrupted copy can leave it, still names them all.
    """
    last = _last_frame_end(path, start, end, offset)
    if last is None and start > 0:
        # In an MPEG-TS a seek can land behind the last keyframe, from which nothing
        # decodes. A second of room makes it the one before `start` at the latest.
        # Without one within minutes the file has broken off long before.
        with suppress(subprocess.CalledProcessError):
            before = keyframe_before(path, start, offset, missing=None)
            if before is not None:
                last = _last_frame_end(path, max(0.0, before - 1), end, offset)
    return last


def _interval(start: float, end: float, offset: float = 0.0) -> str:
    """What ffprobe is told to read [start, end] of a file that starts at `offset`. Its
    start without a seek: an MPEG-TS is sought by when a frame is decoded, and with B-frames
    the first one is before it is shown, so that a seek to there lands behind it."""
    at = f"{start + offset:.6f}" if start else ""
    return f"{at}%{end + offset:.6f}"


def _last_frame_end(path: str, start: float, end: float, offset: float) -> float | None:
    # Not check=True: a damaged file is what this is for.
    done = ffbin.run(
        [ffprobe_exe(), "-v", "error", "-select_streams", "V:0",
         # pkt_duration_time is the older ffprobe's name for duration_time.
         "-show_entries", "frame=best_effort_timestamp_time,duration_time,pkt_duration_time",
         "-of", "json", "-read_intervals", _interval(start, end, offset), *past_damage(path), path],
        capture_output=True, text=True,
    )
    ffbin.check_not_killed(done.args[0], done.returncode)
    out = done.stdout
    return max(
        (float(f["best_effort_timestamp_time"])
         + float(f.get("duration_time") or f.get("pkt_duration_time") or 0) - offset
         for f in json.loads(out or "{}").get("frames", []) if "best_effort_timestamp_time" in f),
        default=None)


_known = functools.lru_cache(maxsize=256)(lambda path, changed: probe(path))


def known(path: str) -> dict:
    """What `probe` says of a file, asked for once unless the file changes."""
    return _known(path, os.stat(path).st_mtime_ns)


# How much damage in an MPEG-TS is read through, 9 s of a camera's.
# shortcut: a part right after a longer place cannot be cut, until one turns up; each
# call takes about 0.2 s longer for every MB.
DAMAGE_BYTES = 32 << 20


def past_damage(path: str) -> list[str]:
    """The option, in front of the input, with which ffmpeg and ffprobe find what comes after
    a damaged place of an MPEG-TS. They give up after 64 KB of it without, and as they look
    for a time all over the file, also on the way to a part far from that place."""
    return ["-resync_size", str(DAMAGE_BYTES)] if known(path)["container"] == "mpegts" else []


def lost_after(source: dict) -> float:
    """So long can two frames of `source` be apart in a clip before it is looked at whether
    pictures are lost between them. One that stands for HELD_S longer is not noticed."""
    return min(BREAK_S, HELD_S + 1 / (source["fps"] or 25))


def lost_silently(source: dict) -> bool:
    """Whether ffmpeg says nothing of pictures that are lost, as of MPEG-2 in an MP4."""
    return source["codec"] == "mpeg2video" and "mp4" in source["container"]


def longest_gap(times: list[float]) -> tuple[float, float]:
    """The two frames next to each other, in the order they are shown, that are
    furthest apart; (0, 0) for fewer than two."""
    times = sorted(times)
    return max(zip(times, times[1:]), key=lambda pair: pair[1] - pair[0], default=(0.0, 0.0))


def _decode(path: str, start: float, end: float, *options: str) -> list[float | str]:
    """What ffmpeg says while it decodes from `start`, which counts from 0, to
    `end`, one of the file's own: the time of each frame, and its complaints as
    text, in that order. Not with ffprobe, which stops at the first damage."""
    container = known(path)["container"]
    # Of packets that are missing in an MPEG-TS ffmpeg tells only at this level, unless the
    # number of those of the picture tells it: they are counted to 16 and from 0 again.
    level = "debug" if container == "mpegts" else "info"
    # Everything it needs to know of an MKV is at its front. It looks at pictures too, and
    # complains of damage there before it gives out the first one. Not with a seek, which
    # then goes by times that count from 0.
    if "matroska" in container and not start:
        options = *options, "-analyzeduration", "0", "-probesize", "5000"
    done = ffbin.run(
        [ffbin.ffmpeg_exe(), "-v", f"repeat+level+{level}", "-nostats", "-copyts", *options, *past_damage(path),
         *(["-ss", f"{start:.6f}"] if start else []), "-i", path, "-to", f"{end:.6f}",
         "-map", "0:V:0", "-vf", "showinfo=checksum=0", "-fps_mode", "passthrough",
         "-enc_time_base", "1:1000000", "-f", "null", "-"],
        decodes_s=end - start, capture_output=True, text=True, errors="replace")
    ffbin.check_not_killed(done.args[0], done.returncode)
    if "allocate memory" in done.stderr:  # it goes on without the frames
        raise ffbin.FFmpegKilled("ffmpeg did not get the memory it needs")
    said, base = [], 0.0
    for line in done.stderr.splitlines():
        # Of a damaged MPEG-TS packet it only warns.
        if re.search(r"\[error\]|\[fatal\]|\[warning\] .*corrupt|Continuity check failed", line):
            said.append(line)
        elif found := re.search(r"config in time_base: (\d+/\d+)", line):
            base = _ratio(found[1])
        elif found := re.search(r"Parsed_showinfo.* pts: *(-?\d+) ", line):
            said.append(int(found[1]) * base)
    return said


def smeared_at(path: str, start: float, end: float, stopped: threading.Event | None = None) -> list[float]:
    """The times of the pictures that ffmpeg had to patch up in [start, end], or since the
    keyframe before it, the first one after each keyframe: it is smeared, and so can be
    those after it, until the next one. Decodes that part, without the pictures that no
    other is made from: one of those is smeared alone, for a moment that nobody sees.
    Raises once `stopped` is set."""
    source = known(path)
    if source["codec"] not in ("h264", "mpeg2video", "mpeg4"):  # of the others ffmpeg does not say it
        return []
    offset = source["start_time"]
    keyframe = keyframe_before(path, start, offset)
    # From further ahead, because it also marks what comes right after a seek.
    seek = max(0.0, keyframe - 1)
    # With several, ffmpeg says it of an MPEG-4 picture only now and then.
    threads = ["-threads", "1"] if source["codec"] == "mpeg4" else []
    said = ffbin.run_unless(
        stopped or threading.Event(),
        [ffbin.ffmpeg_exe(), "-v", "repeat+info", "-nostats", "-debug_ts", "-copyts", *threads,
         "-skip_frame", "noref", "-skip_loop_filter", "all", *past_damage(path),
         *(["-ss", f"{seek:.6f}"] if seek else []), "-i", path, "-to", f"{end + offset:.6f}",
         "-map", "0:V:0", "-fps_mode", "passthrough", "-f", "null", "-"], decodes_s=end - seek)
    times, patched, smeared = [], False, False
    # The line of -debug_ts that follows the complaint, and not one of a filter: from ffmpeg 7
    # on those run beside the decoder, and are some pictures behind. Its `pts_time` is rounded.
    for found in re.finditer(r"corrupt decoded frame|decoder -> pts:(-?\d+) .*keyframe:(\d) .*time_base:(\d+/\d+)",
                             said):
        pts, key, base = found.groups()
        if pts is None:
            patched = True
            continue
        t = int(pts) * _ratio(base) - offset
        smeared = smeared and key == "0"
        if patched and not smeared and keyframe - 0.001 < t < end:
            times.append(t)
            smeared = True
        patched = False
    return times


def _goes_on(path: str, t: float, end: float, source: dict) -> bool:
    """Whether the frame at `t` is not the last one: by the length that the file names, or
    because it lists another, up to 30 s past `end`."""
    if BREAK_S < picture_end(source) - t < math.inf:
        return True
    offset = source["start_time"]
    try:
        return any(p - offset > t + 1e-3 for p in _packet_pts(path, _interval(t, end + 30, offset)))
    except subprocess.CalledProcessError:  # it does, behind a damaged place
        return True


def damaged(path: str, start: float, end: float, longer: float = BREAK_S) -> tuple[float, float] | None:
    """The times between which the picture of [start, end] is damaged for longer
    than `longer`. Decodes that part. A picture that is held leaves the same gap."""
    source = probe(path)
    offset, lists_all = source["start_time"], "mp4" in source["container"]
    # Of an MPEG-TS a seek can land behind the keyframe that `start` needs, which
    # leaves a gap in a whole file.
    first = max(0.0, keyframe_before(path, start, offset) - 1)

    def allowed(before, after, begins):
        """How long a gap can be. A trimmed file can begin with frames that refer to one it lacks,
        and the last frame of a whole one can end early."""
        return BREAK_S if before < begins or after == end and not _goes_on(path, before, end, source) else longer

    def decode(*options):
        said = _decode(path, first, end + offset, *options)
        shown = [t - offset for t in said if not isinstance(t, str)]
        # The place can begin ahead of the part. And a TV recording can begin in
        # the middle of a GOP, which has no picture.
        begin = max((t for t in shown if t <= start), default=start if first or lists_all
                    else min(shown, default=start))
        begins = min(shown, default=end)
        shown = [begin, *sorted(t for t in shown if begin < t < end), end]
        return said, [(before, after) for before, after in zip(shown, shown[1:])
                      if after - max(before, start) > longer
                      and after - max(before, start) > allowed(before, after, begins)]

    said, places = decode()
    if not places or not (lost_silently(source) or any(isinstance(line, str) for line in said)):
        return None
    # Without a picture ahead of the place, what ffmpeg says first could as well be about
    # where the seek landed: it says all of a damaged keyframe before it gives out any.
    back = 0.0
    while first and not lists_all and places and not any(
            t - offset < places[0][0] - .001 for t in said if not isinstance(t, str)):
        first = max(0.0, keyframe_before(path, max(0.0, first - back), offset) - 1)
        back = 2 * back + 1  # few steps through a long place, as each one decodes again
        said, places = decode()
    if lists_all:  # the frames of a damaged place too, so it holds a picture where it lists none
        listed = [t - offset for t in _packet_pts(path, _interval(start, end, offset))]
        return next((place for place in places
                     if any(place[0] + .001 < t < place[1] - .001 for t in listed)), None)
    # Of any other file, a complaint counts when it comes during the gap or right
    # before, and not one about a place ahead of the part. ffmpeg reads some
    # frames ahead of the one it gives out, and with one thread not many.
    # shortcut: damage in the few frames behind a held picture counts as well,
    # until ffmpeg says in its complaints which frame they are about.
    said, places = decode("-threads", "1")
    reader = f"[{source['container']} @"
    for place in places:
        shown = [t - offset for t in said if not isinstance(t, str) and t - offset <= place[0]]
        since = max(place[0] - 1, min([place[0] - 0.3, *shown[-8:]]))
        first_shown, after = min(shown, default=math.inf), -math.inf
        for what in said:
            if not isinstance(what, str):
                after = max(after, what - offset)
            # What the decoder says ahead of the first picture may only be about what was trimmed
            # away. What the reader of the file says there is about damage some pictures on, or
            # after a seek about the front of the file.
            elif since < (max(after, first_shown) + .001 if reader in what and not first else after) < place[1]:
                return place
    return None


# ffmpeg's filters that read how a packet is built. For H.264 and H.265 the one
# that only splits it into its units, so that nothing unusual inside one counts.
_PARSERS = {"h264": "filter_units=pass_types=0-31", "hevc": "filter_units=pass_types=0-63",
            "prores": "prores_metadata", "vp9": "vp9_metadata",
            "av1": "filter_units=pass_types=1-15"}


def malformed(path: str, length: float, packets: int) -> bool:
    """Whether one of the picture's `packets` is not built as its codec says. An
    MP4 lists those of a damaged place as if they were whole. Reads all of the
    file, `length` seconds, and decodes nothing. Also True for a codec that
    ffmpeg can only decode to find out, such as MJPEG and MPEG-4, which are
    quick to decode."""
    parser = _PARSERS.get(probe(path)["codec"])
    if parser is None:
        return True
    done = ffbin.run([ffbin.ffmpeg_exe(), "-v", "error", "-i", path, "-map", "0:V:0", "-c", "copy",
                      "-bsf:v", parser, "-f", "framecrc", "-"], decodes_s=length,
                     capture_output=True, text=True, errors="replace")
    ffbin.check_not_killed(done.args[0], done.returncode)
    # A packet of AV1 that is all zeros is left out without a word.
    passed = sum(not line.startswith("#") for line in done.stdout.splitlines())
    return bool(done.stderr.strip()) or passed < packets


def packet_times(path: str, length: float) -> list[float]:
    """When each frame of a file of `length` seconds is shown, by its packets; not
    all say it."""
    out = ffbin.run(
        [ffprobe_exe(), "-v", "error", "-select_streams", "V:0", "-show_entries",
         "packet=pts_time", "-of", "json", path],
        decodes_s=length, capture_output=True, text=True, check=True).stdout
    return [float(p["pts_time"]) for p in json.loads(out).get("packets", []) if "pts_time" in p]


def _ratio(value: str | None) -> float:
    """ffprobe rationals ("25/1"); 0.0 when absent or degenerate."""
    if not value:
        return 0.0
    num, _, den = value.partition("/")
    try:
        d = float(den) if den else 1.0
        return float(num) / d if d else 0.0
    except ValueError:
        return 0.0


def _packet_pts(path: str, interval: str, keyframes: bool = False, seconds: float = 0.0) -> list[float]:
    """The timestamps of the frames, or of the keyframes alone, in `interval`,
    in the file's order. `seconds` is how long that is, where it can be long. An
    AVI with B-frames gives none: then NaN, and for a keyframe the time at which
    it is decoded.

    Reads packet flags (no decoding); frame-level pts_time is empty on
    some ffprobe builds.
    """
    out = ffbin.run(
        [ffprobe_exe(), "-v", "error", "-select_streams", "V:0",
         "-show_entries", "packet=pts_time,dts_time,flags", "-of", "csv=p=0",
         "-read_intervals", interval, *past_damage(path), path],
        decodes_s=seconds, capture_output=True, text=True, check=True,
    ).stdout
    pts = []
    for line in out.splitlines():
        shown, decoded, flags = line.split(",")[:3]
        if keyframes and "K" not in flags:
            continue
        try:
            pts.append(float(decoded if keyframes and shown == "N/A" else shown))
        except ValueError:
            pts.append(math.nan)
    return pts


def keyframe_before(path: str, t: float, offset: float = 0.0, lookback: float = 30.0,
                    missing: float | None = 0.0) -> float | None:
    """Latest keyframe timestamp <= t. `offset` is the file's `start_time`.

    Looks close to `t` first, because ffprobe stops at a damaged place on the
    way, and widens the search window for long-GOP files before giving up and
    returning `missing`.
    """
    for lb in (2.0, lookback, lookback * 10):
        start = max(0.0, t - lb)
        last = start == 0.0 or lb > lookback
        try:
            keyframes = _packet_pts(path, _interval(start, t + 0.5, offset), True)
        except subprocess.CalledProcessError:  # a seek into a damaged place
            if last:
                raise
            continue
        candidates = [p - offset for p in keyframes if p - offset <= t + 1e-3]
        if candidates:
            return max(candidates)
        if last:
            break
    return missing


def frames_around(path: str, t: float, seek: float, offset: float = 0.0
                  ) -> tuple[float | None, float | None]:
    """The times of the last frame before `t` and of the first from `t` on, None
    where there is none or the file does not say. `seek` is a time at or before
    the keyframe that `t` needs."""
    # ffprobe stops at the first packet past the end, which can come ahead of
    # frames that are shown earlier, and in an MP4 with B-frames a seek can land
    # behind a frame that is held for long. So a side without a frame looks on.
    back, ahead = 0, 1
    while True:
        start = max(0.0, seek - back)
        try:
            pts = [p - offset for p in _packet_pts(path, _interval(start, t + ahead, offset))]
        except subprocess.CalledProcessError:  # a seek into a damaged place
            if not start:
                raise
            pts = []
        if any(map(math.isnan, pts)):
            return None, None
        before = max((p for p in pts if p < t - 1e-3), default=None)
        later = min((p for p in pts if p >= t - 1e-3), default=None)
        no_before, no_later = before is None and start > 0, later is None and ahead < 600
        if not (no_before or no_later):
            return before, later
        back = 30 + 20 * back if no_before else back
        ahead = 30 * ahead if no_later else ahead


def gap_since_keyframe(path: str, t: float, until: float, offset: float = 0.0,
                       longer: float = BREAK_S) -> float | None:
    """The last frame ahead of the first gap of more than `longer` between the keyframe that
    the frame at `t` needs and `until`. When that gap is a damaged place, the frame at `t` is
    made from pictures that are lost. The keyframe when damage ahead of it keeps this from
    being read."""
    keyframe = keyframe_before(path, t, offset)
    try:
        pts = _packet_pts(path, _interval(max(0.0, keyframe - 1), until, offset), seconds=until - keyframe)
    except subprocess.CalledProcessError:
        return keyframe
    times = sorted(p - offset for p in pts if keyframe - 1e-3 <= p - offset < until)
    return next((a for a, b in zip(times, [*times[1:], until]) if b - a > longer), None)


def whole_from(path: str, t: float) -> float | None:
    """From when on the picture is whole again after a damaged place that ends at `t`: from
    the next keyframe on, because what comes before it refers to the pictures that are lost.
    None without one."""
    offset = known(path)["start_time"]
    for ahead in (30, 600):
        try:
            keyframes = _packet_pts(path, _interval(max(0.0, t - 1), t + ahead, offset), True)
        except subprocess.CalledProcessError:  # there is more damage than is read through
            return t
        if after := [k - offset for k in keyframes if k - offset >= t - 1e-3]:
            return min(after)
    return None


def interlaced(path: str, start: float, end: float, frames_only: bool = False) -> bool:
    """Whether the file, or a frame between the two times, the file's own, says
    that it is interlaced. Not every file does: some have it on the frames only.
    `frames_only` leaves out what the file says.

    Keyframes are quick to decode; all frames are where none decodes alone, as
    in an MP4 that stores each field as a picture."""
    for skip in ("nokey", "default"):
        says = set(ffbin.run(
            [ffprobe_exe(), "-v", "error", "-select_streams", "V:0", "-skip_frame", skip,
             "-show_entries", "stream=field_order:frame=interlaced_frame", "-of", "csv=p=0",
             "-read_intervals", f"{start:.6f}%{end:.6f}", *past_damage(path), path],
            decodes_s=end - start, capture_output=True, text=True,
            check=True).stdout.replace(",", " ").split())
        if says & {"0", "1"}:
            break
    return "1" in says or not frames_only and bool(says & {"tt", "bb", "tb", "bt"})


def last_packet(path: str) -> float:
    """When the last packet of picture or sound ends, for a file that does not
    say how long it is, as browsers record WebM. Reads all of it."""
    out = ffbin.run([ffprobe_exe(), "-v", "error", "-show_entries",
                     "packet=pts_time,duration_time", "-of", "json", path],
                    capture_output=True, text=True, check=True).stdout
    return max((float(p["pts_time"]) + float(p.get("duration_time") or 0.04)
                for p in json.loads(out).get("packets", []) if "pts_time" in p), default=math.inf)


def picture_span(path: str, length: float) -> tuple[float, float, float] | None:
    """When the first frame of a clip is shown, when its last one is and until
    when; None without a frame. NaN if some have no time, as most in an MPEG-PS.
    `length` is how long the clip should be: only its first and last second are read."""
    out = json.loads(ffbin.run(
        [ffprobe_exe(), "-v", "error", "-select_streams", "V:0",
         "-show_entries", "packet=pts_time,duration_time:format=start_time", "-of", "json",
         # The second one has an end too, far past the clip's, because without it
         # ffprobe on Windows can stop after a few packets.
         "-read_intervals", f"%+1,{max(0.0, length - 1):.6f}%+3600", path],
        capture_output=True, text=True, check=True).stdout)
    offset = float(out["format"].get("start_time") or 0)
    frames = [(float(p.get("pts_time", "nan")) - offset, float(p.get("duration_time") or 0))
              for p in out.get("packets", [])]
    if not frames:
        return None
    if any(math.isnan(t) for t, _ in frames):
        return math.nan, math.nan, math.nan
    last, lasts = max(frames)
    return min(frames)[0], last, last + lasts


# Of a video in one of these, any change makes the number of bytes another, unlike of PCM sound.
_VARYING = {"h264", "hevc", "av1", "vp9", "mpeg4", "prores", "mjpeg", "aac", "opus", "alac", "flac"}


def picture_id(path: str, length: float) -> str | None:
    """The same for a file into which a program wrote a title, a date or keywords, and another
    when its picture, its sound or how players turn it changed: a hash of what the header
    says of both, with their number of bytes, and of the packets at both ends. None where
    that does not show a change in the middle, as in an MKV, an MPEG-TS or with PCM sound,
    where one of them starts late, and for a file that cannot be read. `length` is how long the video is, or was before its
    file changed."""
    done = ffbin.run(
        [ffprobe_exe(), "-v", "error", "-show_data_hash", "sha256", "-show_entries",
         "packet=stream_index,size,data_hash:stream=index,codec_type,codec_name,width,height,start_time,"
         "duration,nb_frames,bit_rate,extradata_hash:stream_disposition=attached_pic:stream_side_data=displaymatrix",
         # The first second, by time: a count of packets would count a cover too. An end
         # for the second part as well: see `picture_span`.
         "-read_intervals", f"%1,{max(0.0, length - 1):.6f}%+3600", "-of", "json", path],
        capture_output=True, text=True)
    ffbin.check_not_killed(done.args[0], done.returncode)
    info = json.loads(done.stdout or "{}") if not done.returncode else {}
    # Not a cover, which such a program can add.
    streams = {s["index"]: s for s in info.get("streams", ()) if s["codec_type"] in ("video", "audio")
               and not s["disposition"]["attached_pic"]}
    sizes = {i: {p["size"] for p in info["packets"] if p["stream_index"] == i} for i in streams}
    if not streams or not all(
            s.get("nb_frames") and s.get("bit_rate") and s.get("codec_name") in _VARYING
            and float(s.get("start_time", "inf")) < 0.5  # else its first second is not read
            # Some cameras give each picture as many bytes, some encoders each piece of sound.
            and len(sizes[i]) > 1 for i, s in streams.items()):
        return None
    packets = [(p["stream_index"], p["data_hash"]) for p in info["packets"] if p["stream_index"] in streams]
    return hashlib.sha256(json.dumps([streams, packets]).encode()).hexdigest()


def _keyframe_sizes(path: str, intervals: str, seconds: float) -> list[tuple[float, int, int]]:
    done = ffbin.run(
        [ffprobe_exe(), "-v", "error", "-select_streams", "V:0", "-skip_frame", "nokey",
         "-show_entries", "frame=best_effort_timestamp_time,width,height", "-of", "json",
         "-read_intervals", intervals, *past_damage(path), path],
        decodes_s=seconds, capture_output=True, text=True, errors="replace",
    )  # Not check=True: other checks say what is wrong with a damaged file.
    ffbin.check_not_killed(done.args[0], done.returncode)
    return sorted((float(f["best_effort_timestamp_time"]), f["width"], f["height"])
                  for f in json.loads(done.stdout or "{}").get("frames", [])
                  if "best_effort_timestamp_time" in f and "width" in f)


def picture_sizes(path: str, start: float, end: float, offset: float = 0.0,
                  indexed: bool = True) -> list[tuple[float, int, int]]:
    """The width and height of the picture at `start`, and each one it changes to
    before `end`, with its time; empty when no keyframe can be read there. Only
    a keyframe can change it. `indexed` says whether a seek finds the keyframe
    before a time.

    Decodes one keyframe every SIZE_STEP_S, and all of the part when these
    differ or the file has no index."""
    if indexed:
        steps = max(1, math.ceil((end - start) / SIZE_STEP_S))
        points = (start + i * (end - start) / steps for i in range(steps + 1))
        seen = _keyframe_sizes(path, ",".join(f"{t + offset:.6f}%+#1" for t in points),
                               end - start)
        if len({(width, height) for _, width, height in seen}) < 2:
            return [(start, width, height) for _, width, height in seen[:1]]
    first = keyframe_before(path, start, offset)
    seen = _keyframe_sizes(path, _interval(max(0.0, first - 1), end, offset), end - first)
    sizes = []
    for t, width, height in seen:
        t -= offset
        if t <= start + 1e-3:
            sizes = [(start, width, height)]
        elif t < end - 1e-3 and (not sizes or sizes[-1][1:] != (width, height)):
            sizes.append((t, width, height))
    return sizes


def seek_delay(path: str, t: float) -> float:
    """How far past the keyframe at `t` a seek in an MP4 or MOV must aim to
    find it. ffmpeg searches by decode time, and takes every frame to be
    decoded as long before it is shown as the first one; with uneven frame
    times a keyframe can be decoded later than that.

    In an MPEG-TS it seeks 3/23 s early instead, and H.265 can decode a keyframe
    still earlier: negative by as much as that is short."""
    out = ffbin.run(
        [ffprobe_exe(), "-v", "error", "-select_streams", "V:0",
         "-show_entries", "packet=pts_time,dts_time", "-of", "csv=p=0",
         "-read_intervals", f"%+#1,{t - 2:.6f}%{t + 0.5:.6f}", *past_damage(path), path],
        capture_output=True, text=True, check=True,
    ).stdout
    frames = [(float(shown), float(shown) - float(decoded))
              for shown, decoded in (line.split(",")[:2] for line in out.split())
              if "N/A" not in (shown, decoded)]
    if not frames:
        return 0.0
    ahead = min(frames, key=lambda f: abs(f[0] - t))[1]
    if probe(path)["container"] == "mpegts":
        return min(0.0, 3 / 23 - ahead)
    return max(0.0, frames[0][1] - ahead)

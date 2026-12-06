import json

from . import ffbin
from .ffbin import ffprobe_exe


def probe(path: str) -> dict:
    out = ffbin.run(
        [ffprobe_exe(), "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", path],
        capture_output=True, text=True, check=True,
    ).stdout
    info = json.loads(out)
    v = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if v is None:
        raise ValueError(f"no video stream: {path}")
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    # Cameras keep the start timecode on a data track (Canon's tmcd), others
    # on the video stream or the file.
    timecode = next((t["timecode"] for t in [*(s.get("tags") or {} for s in info["streams"]),
                                              info["format"].get("tags") or {}]
                     if t.get("timecode")), None)
    # A camera held upright stores the frames lying down and marks the turn:
    # in the display matrix, or in the older `rotate` tag.
    rotation = next((d["rotation"] for d in v.get("side_data_list") or [] if "rotation" in d),
                    (v.get("tags") or {}).get("rotate") or 0)
    return {
        "duration": float(info["format"].get("duration") or v.get("duration") or 0),
        # When the camera was set. Reported, never depended on: a camera with
        # an unset clock writes a wrong time rather than none.
        "shot_at": (info["format"].get("tags") or {}).get("creation_time"),
        "width": v.get("width"),
        "height": v.get("height"),
        "rotation": int(float(rotation)),
        # Width of a pixel over its height: 1 unless the format stores a wide
        # picture in fewer columns. ffprobe leaves it out or says 0:1 when unset.
        "pixel_aspect": _ratio((v.get("sample_aspect_ratio") or "").replace(":", "/")) or 1.0,
        "codec": v.get("codec_name"),
        "profile": v.get("profile"),
        "bit_rate": int(v["bit_rate"]) if v.get("bit_rate") else None,
        "timecode": timecode,
        "has_audio": a is not None,
        "pix_fmt": v.get("pix_fmt"),
        "fps": _ratio(v.get("r_frame_rate")),
        "audio_codec": (a or {}).get("codec_name"),
        "audio_rate": (a or {}).get("sample_rate"),
        "audio_channels": (a or {}).get("channels"),
    }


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


def _keyframe_pts(path: str, start: float, end: float) -> list[float]:
    """Keyframe timestamps in [start, end], from packet flags.

    Reads packet flags (no decoding); frame-level pts_time is empty on
    some ffprobe builds.
    """
    out = ffbin.run(
        [ffprobe_exe(), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0",
         "-read_intervals", f"{start}%{end}", path],
        capture_output=True, text=True, check=True,
    ).stdout
    pts = []
    for line in out.splitlines():
        value, _, flags = line.partition(",")
        try:
            parsed = float(value)
        except ValueError:
            continue
        if "K" in flags:
            pts.append(parsed)
    return sorted(pts)


def keyframe_before(path: str, t: float, lookback: float = 30.0) -> float:
    """Latest keyframe timestamp <= t (for lossless stream-copy cuts).

    Widens the search window once for long-GOP files before giving up
    and returning 0.0.
    """
    for lb in (lookback, lookback * 10):
        start = max(0.0, t - lb)
        candidates = [p for p in _keyframe_pts(path, start, t + 0.5) if p <= t + 1e-3]
        if candidates:
            return max(candidates)
        if start == 0.0:
            break
    return 0.0


def keyframe_after(path: str, t: float, lookahead: float = 30.0) -> float | None:
    """Earliest keyframe strictly after t; None when the file has none left."""
    for la in (lookahead, lookahead * 10):
        candidates = [p for p in _keyframe_pts(path, max(0.0, t - 0.1), t + la)
                      if p > t + 1e-3]
        if candidates:
            return min(candidates)
    return None

"""Per-machine index speed, so that `mm index` can say how long it will take.

Index time is almost all per-segment work (decode 8 frames, embed them), so
one rate -- seconds per segment -- predicts a run from its segment count.
The rate is measured on the first seconds of a real video, stream-copied so
nothing is re-encoded: decode cost follows the camera's codec, frame rate and
bitrate, and generated clips measured 30% fast (easy to decode) or 20% slow
(noise) against the same machine's real run. It is stored in the data dir
keyed by machine and backend, so a data dir moved to another machine gets a
fresh measurement there. Every video indexed later adds its own segments and
time, because a computer busy during those seconds would make each estimate
too long. What paid requests cost and how long they took is
kept in the same file, so that the next paid run starts with an estimate.
"""

import json
import os
import platform
import tempfile
import time
from contextlib import closing
from pathlib import Path

from . import ffbin
from .ffbin import ffmpeg_exe
from .guard import WriteRefused, writable, write_text
from .indexer import index_pending, windows
from .manifest import Manifest
from .probe import probe
from .store import SegmentStore

SAMPLE_S = 24.0


def machine_key() -> str:
    """CPU model, core count and GPU: what the rate depends on.

    Not the hostname -- under Docker that is a fresh container id every run.
    """
    cpu = platform.processor() or platform.machine()
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    gpu = "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return f"{cpu} x{os.cpu_count()} / {gpu}"


def _path(data_dir) -> Path:
    return Path(data_dir) / "calibration.json"


def _entries(data_dir) -> dict:
    try:
        entries = json.loads(_path(data_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return entries if isinstance(entries, dict) else {}


def _store(data_dir, name: str, entry: dict) -> None:
    path = _path(data_dir)
    writable(path).parent.mkdir(parents=True, exist_ok=True)
    entries = {**_entries(data_dir), f"{machine_key()} / {name}": entry}
    write_text(path, json.dumps(entries, indent=2) + "\n")


def load_rate(data_dir, backend_name: str) -> dict | None:
    return _entries(data_dir).get(f"{machine_key()} / {backend_name}")


def load_speed(data_dir, backend_name: str) -> dict | None:
    """The measured speed; None for an entry that no video can be added to, so
    that it is measured again."""
    entry = load_rate(data_dir, backend_name)
    try:
        _speed(entry["segments"], entry["seconds"])
        return entry
    except (TypeError, KeyError, ZeroDivisionError):
        return None


def add_paid(data_dir, name: str, **run) -> None:
    """Add one run's counts to the totals of `name`, which `load_rate`
    returns: totals, so that a short run does not replace a long one."""
    before = load_rate(data_dir, name) or {}
    _store(data_dir, name, {
        **{k: round(before.get(k, 0) + v, 1) for k, v in run.items()},
        "measured_at": time.strftime("%Y-%m-%d %H:%M"),
    })


def _speed(segments: int, seconds: float) -> dict:
    """What is stored of a measured speed: the totals, to which a later video
    can be added, and what they come to."""
    return {"s_per_segment": float(f"{seconds / segments:.3g}"), "segments": segments,
            "seconds": round(seconds, 3), "measured_at": time.strftime("%Y-%m-%d %H:%M")}


def add_indexed(data_dir, backend_name: str, segments: int, seconds: float) -> None:
    """Add an indexed video to the measured speed, which stays an average over
    all segments, so that a short video counts little. Without a measurement
    nothing is stored: a single short clip says too little."""
    if before := load_speed(data_dir, backend_name):
        try:
            _store(data_dir, backend_name,
                   _speed(before["segments"] + segments, before["seconds"] + seconds))
        except WriteRefused:
            pass  # An estimate is no reason to stop a run of hours.


def calibrate(data_dir, backend, video, log=print, seconds: float = SAMPLE_S) -> dict:
    """Index the first `seconds` of `video` with `backend`; store s/segment."""
    writable(data_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=data_dir) as tmp:
        folder = Path(tmp) / "sample"
        folder.mkdir()
        sample = folder / f"sample{Path(video).suffix}"
        ffbin.run(
            [ffmpeg_exe(), "-v", "error", "-y", "-t", f"{seconds}", "-i", str(video),
             "-map", "0:v:0", "-c", "copy", str(sample)],
            check=True, capture_output=True,
        )
        sampled = probe(str(sample))["duration"]
        manifest = Manifest(Path(tmp) / "manifest.db")
        manifest.scan(folder)
        t = time.time()
        with closing(manifest.conn):  # Windows deletes no file that is open.
            result = index_pending(manifest, SegmentStore(Path(tmp) / "data", backend.name),
                                   backend, use_asr=False, log=lambda *_: None)
        elapsed = time.time() - t
    if not result["segments"]:
        raise RuntimeError(f"calibration sample produced no segments: {result}")
    entry = _speed(result["segments"], elapsed)
    _store(data_dir, backend.name, entry)
    log(f"calibrated: {entry['s_per_segment']} s per segment "
        f"({machine_key()}, {backend.name}, first {sampled:.0f} s of {Path(video).name})")
    return entry


def estimate(rows, rate: dict, win: float, stride: float,
             max_duration: float | None = None, note=lambda path, duration: None,
             ) -> tuple[int, float, float, dict[str, str], list[str]]:
    """(segments, video seconds, estimated seconds, {path: error}, too long)
    for the videos in `rows`. A file that cannot be probed is left out of the
    sums and returned with its error; one longer than `max_duration` seconds is
    left out and returned in the last list, as the index pass leaves it out.
    `note` is called with each length read from a file, for rows without one."""
    segments, seconds, failed, too_long = 0, 0.0, {}, []
    for row in rows:
        if (duration := row["duration"]) is None:
            try:
                duration = probe(row["path"])["duration"]
            except Exception as e:
                failed[row["path"]] = f"{type(e).__name__}: {e}"
                continue
            note(row["path"], duration)
        if max_duration is not None and duration > max_duration:
            too_long.append(row["path"])
            continue
        seconds += duration
        segments += len(list(windows(duration, win, stride)))
    return segments, seconds, segments * rate["s_per_segment"], failed, too_long

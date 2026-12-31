import functools
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

# How long one ffmpeg/ffprobe call may take, or a streaming decode or a stream
# copy may go without producing anything. Every timed call does bounded work --
# a probe, a seek, one window -- so a call this slow is a dead drive or a file
# the decoder loops on, not a slow machine.
TIMEOUT_S = 300.0
# Seconds that a second of video may take to decode: three times what 4K at 50
# frames a second took on two cores of a busy laptop, each frame a keyframe.
DECODE_RATE = 30.0
# Never longer than this, because a dead drive takes as long to be noticed.
DECODE_LIMIT_S = 3600.0
# ffmpeg reads its input for commands, and that input holds the answers to our
# own questions, or the list a shell loop goes through.
NO_INPUT = subprocess.DEVNULL
# What ffmpeg and ffprobe write on every system; Python would expect the system's own.
ENCODING = "utf-8"


@functools.lru_cache(maxsize=1)
def ffmpeg_exe() -> str:
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError("ffmpeg not found: install it or `pip install imageio-ffmpeg`")


@functools.lru_cache(maxsize=1)
def ffprobe_exe() -> str:
    path = shutil.which("ffprobe")
    if path:
        return path
    raise RuntimeError("ffprobe not found: install ffmpeg system-wide")


def turn(rotation: int | None) -> list[str]:
    """ffmpeg's option, in front of its `-i`, to show a video turned clockwise by
    `rotation` degrees whatever the file says; none, to go by the file."""
    return [] if rotation is None else ["-display_rotation:V:0", str(-rotation)]


class FFmpegTimeout(RuntimeError):
    pass


class FFmpegKilled(RuntimeError):
    """The system ended ffmpeg, or a cut, so what it left unread or unwritten says nothing about the file."""


def check_not_killed(cmd: str, returncode: int) -> None:
    if returncode == -9:  # SIGKILL, a name that Python does not have on Windows
        raise FFmpegKilled(f"{Path(cmd).name} was killed, as happens when memory runs out")


def run(cmd: list[str], decodes_s: float = 0.0, **kwargs) -> subprocess.CompletedProcess:
    """subprocess.run with TIMEOUT_S, and DECODE_RATE more for each second of video
    that it decodes; the hung process is killed, not left behind."""
    limit = min(TIMEOUT_S + DECODE_RATE * decodes_s, DECODE_LIMIT_S)
    if kwargs.get("text"):
        kwargs.setdefault("encoding", ENCODING)
    try:
        return subprocess.run(cmd, timeout=limit, stdin=NO_INPUT, **kwargs)
    except subprocess.TimeoutExpired:
        raise FFmpegTimeout(f"{Path(cmd[0]).name} gave no result in {limit:.0f} s") from None
    except subprocess.CalledProcessError as e:
        check_not_killed(cmd[0], e.returncode)
        raise


def run_unless(stopped: threading.Event, cmd: list[str], decodes_s: float) -> str:
    """What `cmd` writes on stderr. It has the time that `run` gives it, and is killed
    as soon as `stopped` is set: a thread that waits for it cannot be ended otherwise."""
    until = time.monotonic() + min(TIMEOUT_S + DECODE_RATE * decodes_s, DECODE_LIMIT_S)
    with subprocess.Popen(cmd, stdin=NO_INPUT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                          text=True, encoding=ENCODING, errors="replace") as proc:
        try:
            while not stopped.is_set() and time.monotonic() < until:
                try:
                    return proc.communicate(timeout=0.2)[1]
                except subprocess.TimeoutExpired:
                    pass
            raise FFmpegTimeout(f"{Path(cmd[0]).name} was stopped before it had a result")
        finally:
            proc.kill()


def run_while_growing(cmd: list[str], out: str | Path, **kwargs) -> subprocess.CompletedProcess:
    """Like `run`, for a call whose length grows with its input -- a stream copy
    of a 15 GB file outlasts any fixed limit. It is killed only once `out` stops
    growing for TIMEOUT_S."""
    size, since = None, time.monotonic()
    with subprocess.Popen(cmd, stdin=NO_INPUT, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, **kwargs) as proc:
        try:
            while True:
                try:
                    stdout, stderr = proc.communicate(timeout=min(1.0, TIMEOUT_S / 2))
                    check_not_killed(cmd[0], proc.returncode)
                    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)
                except subprocess.TimeoutExpired:
                    now = os.path.getsize(out) if os.path.exists(out) else None
                    if now != size:
                        size, since = now, time.monotonic()
                    elif time.monotonic() - since > TIMEOUT_S:
                        raise FFmpegTimeout(
                            f"{Path(cmd[0]).name} wrote nothing in {TIMEOUT_S:.0f} s") from None
        except BaseException:  # a stopped `mm` too, whose ffmpeg would work on
            proc.kill()
            raise

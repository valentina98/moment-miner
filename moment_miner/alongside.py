"""Captions bought while the videos are indexed, so that each video is read once.

The indexer knows nothing of them: `CaptionsAlongside.read` stands in for its
reader, and what it buys lies in captions.db, where the indexer looks for the
captions of a video before it stores its segments.
"""

import functools
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

from .batches import Batches
from .captions import (MAX_STILL_SIDE, STOP_AFTER, CaptionBackend, CaptionCache, MayBePaidTwice,
                       MissingCaptionCredentials, ModelRefused, SecondRequestFailed, still_times)
from .frames import extract_windows, stands, windows_and_stills
from .indexer import segment_id
from .manifest import Manifest
from .timefmt import fmt_ts


class CaptionsAlongside:
    """Buys a caption for each segment that is read and has none in `cache`.

    A caption that fails does not stop the indexing: it is left to
    `caption_indexed`, which runs afterwards and buys what is missing. So is
    every later one once `stopped` says why no more are bought here.

    One request is on its way while the segments after it are embedded, and its
    caption is stored before the next request, so a run that is stopped has
    paid for nothing it does not keep. With `batch` they go into `batches`."""

    def __init__(self, manifest: Manifest, cache: CaptionCache, backend: CaptionBackend,
                 stills_per_second: float, batch: bool = False, log=print, answered=None):
        self.manifest, self.cache, self.backend = manifest, cache, backend
        self.times = functools.partial(still_times, rate=stills_per_second)
        self.log, self.answered = log, answered
        self.batches = Batches(cache) if batch else None
        self.bought = 0
        self.stopped: Exception | None = None
        # Whether a second purchase could pay for the same captions again.
        self.unsure = False
        # The seconds that the video being read has waited for its captions.
        self.waited = 0.0
        self.started = False
        self._asked: set[str] = set()
        self._failed_in_a_row = 0
        self._request = None
        self._asker = ThreadPoolExecutor(1)

    def start(self, on_the_way=()) -> None:
        """Buy from now on, but for the segments whose caption is `on_the_way`."""
        if self.batches:
            self.batches.open(self.backend, self.log, self.answered)
        self._asked = set(on_the_way)
        self.started = True

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        # What is on its way is paid for, also when the run is stopped; a batch
        # that was not sent is not.
        self._settle()
        if self.batches and kind is None and not self.stopped:
            self._on_its_own(self.batches.flush)
        self._asker.shutdown()

    def read(self, path: str, spans, n: int, win: float, rotation: int | None, w: int, h: int):
        """What `extract_windows` yields, to the byte."""
        self.waited = 0.0
        spans = list(spans)
        lacking = self._on_its_own(self._lacking, path, spans) or {}
        if not lacking:
            yield from extract_windows(path, spans, n=n, win=win, rotation=rotation, w=w, h=h)
            return
        for t0, t1, frames, stills in windows_and_stills(
                path, spans, self.times, MAX_STILL_SIDE, n=n, win=win, rotation=rotation,
                w=w, h=h):
            # One that gave fewer frames is left for later: the file may break
            # off there, or the drive may be about to go. So is one whose picture
            # stands: the indexer leaves it out if the file is damaged there.
            if (t0 in lacking and frames is not None and len(frames) == n and not stands(frames)
                    and stills is not None and len(stills) and not self.stopped):
                started = time.monotonic()
                self._on_its_own(self._buy, lacking[t0], stills)
                self.waited += time.monotonic() - started
            yield t0, t1, frames
        started = time.monotonic()
        self._settle()
        self.waited += time.monotonic() - started

    def stop(self, why: Exception, unsure: bool = False) -> None:
        self.stopped, self.unsure = why, unsure
        self.log(f"no captions from here on: {why}")

    def _on_its_own(self, work, *args):
        """Do `work`, whose errors end the captions here and not the indexing."""
        try:
            return work(*args)
        except Exception as e:
            # Of an error that nobody foresaw, nobody knows what it left behind.
            self.stop(e, unsure=isinstance(e, MayBePaidTwice) or not isinstance(e, RuntimeError))
            # Ctrl-C while a batch was sent, which needs its error shown.
            if isinstance(e.__cause__, KeyboardInterrupt):
                raise KeyboardInterrupt from e

    def _lacking(self, path: str, spans) -> dict[float, dict]:
        if not self.started or self.stopped:
            return {}
        known = self.manifest.video(path)
        if self.manifest.is_another_file(known):  # Changed since the scan, so the next run indexes it.
            return {}
        video = known["id"]
        segments = [{"id": segment_id(video, t0), "video_id": video, "path": path,
                     "t0": t0, "t1": t1} for t0, t1 in spans]
        return {s["t0"]: s for s in segments
                if s["id"] not in self._asked and self.cache.get(s) is None}

    def _buy(self, segment: dict, stills) -> None:
        try:
            self.manifest.check_still(segment["path"], segment["video_id"])
        except RuntimeError:
            return  # Only this video's captions: the indexing ends with an error for it too.
        if self.batches:
            self._asked.add(segment["id"])
            self.batches.add(segment, stills, wait=False)
            return
        self._settle()
        if not self.stopped:
            self._asked.add(segment["id"])
            self._request = (segment, len(stills), self._asker.submit(
                self.backend.caption, stills, segment["t1"] - segment["t0"]))

    def _settle(self) -> None:
        """Wait for the caption that is on its way, and store it."""
        if self._request is None:
            return
        segment, stills, reply = self._request
        lost = None
        try:
            try:
                axes = reply.result()
            except SecondRequestFailed as e:
                axes, lost = e.axes, e
                self.backend.unfilled += not e.again
            finally:
                if self.answered:
                    self.answered(stills)
            self.cache.put(segment["id"], segment["t0"], segment["t1"], axes, self.backend.name,
                           ask_again=bool(lost and lost.again))
            self.bought += 1
            self._failed_in_a_row = 0
            if lost:
                self.log(f"    caption at {fmt_ts(segment['t0'])}: {lost}")
                if isinstance(lost.cause, MissingCaptionCredentials):
                    raise lost.cause
        except MissingCaptionCredentials as e:
            self.stop(e)
        except sqlite3.Error as e:
            self.stop(RuntimeError(f"cannot write captions to {self.cache.path}: {e}"), unsure=True)
        except Exception as e:
            self.log(f"    caption at {fmt_ts(segment['t0'])}: ERROR: {e}")
            self._failed_in_a_row = 0 if isinstance(e, ModelRefused) else self._failed_in_a_row + 1
            if self._failed_in_a_row >= STOP_AFTER:
                self.stop(RuntimeError(f"{STOP_AFTER} requests failed in a row"))
        self._request = None

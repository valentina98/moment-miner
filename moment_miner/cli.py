import csv
import errno
import glob
from collections import Counter, defaultdict
import json as jsonlib
import math
import os
import re
import signal
import sqlite3
import subprocess
import sys
import time
from statistics import mode
from importlib.resources import files as pkg_files
from contextlib import contextmanager, suppress
from pathlib import Path

import click

from . import ffbin, guard, home
from .locate import LOCATORS
from .hostpaths import UserPath, on_host
from .manifest import Manifest
from .motion import STATIC_MAX
from .store import SegmentStore
from .timefmt import fmt_ts, parse_ts


@click.group()
@click.version_option(package_name="moment-miner", prog_name="mm")
@click.option("--data-dir", type=UserPath(file_okay=False),
              show_default="the folder picked at the first start, or ~/.mm_data",
              help="Where everything the tool keeps lives: the index, the "
                   "caption cache, labels and exported clips (cuts/). Any "
                   "folder works, a footage folder included.")
@click.pass_context
def main(ctx, data_dir):
    """Moment Miner: search large video archives, cut lossless clips.

    Options that you would type every time go into config.yaml in the data folder.
    """
    # Into a file or a pipe Windows writes its old character set, which has no
    # place for most of the letters that names of videos can have.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors=stream.errors)
    # A `kill` or a closed terminal unwinds like Ctrl-C, so a stopped run
    # still removes its partial clip and settles the captions it bought.
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.default_int_handler)
    helps = ctx.invoked_subcommand == "help" or "--help" in sys.argv
    ctx.obj = Path(data_dir).expanduser() if data_dir else home.data_folder(asks=not helps)
    guard.arm(ctx.obj)
    ctx.call_on_close(guard.disarm)


def _alone(data_dir, work: str) -> guard.Lock:
    """End this command if another one does the same `work` in the data folder:
    "index", which writes the index, "paid", which buys for captions.db, or "shorten",
    which writes the list of videos that could go."""
    lock = guard.Lock(data_dir, work)
    if not lock.take():
        raise click.ClickException(
            f"another mm command is working on {on_host(data_dir)}; run this one again when it "
            "has ended, or stop that one first: what it has done is kept")
    click.get_current_context().call_on_close(lock.release)
    return lock


def _ranker_names() -> list[str]:
    from .rankers import ranker_names

    return ranker_names()


def _set_name(ctx, param, value):
    """A caption set's name, also used as a file name by `caption-export`."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise click.BadParameter(
            f"{value!r}: use letters, digits, '.', '_' and '-', starting with a letter or digit")
    return value


def _set_names(ctx, param, values):
    return tuple(_set_name(ctx, param, v) for v in values)


def _prompt_names() -> list[str]:
    from .axes import Axes

    return sorted(Axes().prompts)


def _finite(ctx, param, value):
    # FloatRange lets nan and inf through, and neither makes a count or a limit.
    if value is not None and not math.isfinite(value):
        raise click.BadParameter(f"must be a finite number; got {value!r}")
    return value


def _speech_language(ctx, param, value):
    # Whisper refuses an unknown code too, but only once for every video.
    if value is not None:
        from .asr import languages

        try:
            known = languages()
        except ImportError:  # `--no-asr` needs no speech library
            return value
        if value == "False":  # what YAML makes of `no`, Norwegian, in a profile
            value = "no"
        if value not in known:
            raise click.BadParameter(f"{value!r} is no language code, such as `en`, `bg` or `de`")
    return value


@main.command(name="help")
@click.argument("command", required=False)
@click.pass_context
def help_cmd(ctx, command):
    """Show help for mm or a specific COMMAND."""
    if command is None:
        click.echo(main.get_help(ctx.parent))
        return
    cmd = main.get_command(ctx, command)
    if cmd is None:
        raise click.BadParameter(
            f"unknown command {command!r}; commands: "
            + ", ".join(main.list_commands(ctx)))
    click.echo(cmd.get_help(click.Context(cmd, info_name=f"mm {command}", obj=ctx.obj)))


@main.command()
@click.argument("folder", type=UserPath(exists=True, file_okay=False))
@click.option("--backend", default="siglip", show_default=True)
@click.option("--window", default=8.0, show_default=True,
              type=click.FloatRange(min=0, min_open=True), callback=_finite,
              help="Segment length (s).")
@click.option("--stride", default=4.0, show_default=True,
              type=click.FloatRange(min=0, min_open=True), callback=_finite,
              help="Segment stride (s).")
@click.option("--asr/--no-asr", default=True, show_default=True,
              help="Recognize speech, also in videos indexed without it; their "
                   "vectors are not computed again.")
@click.option("--asr-model", default="small", show_default=True)
@click.option("--speech-language", callback=_speech_language, metavar="CODE",
              help="Language spoken in the videos, such as `en` or `bg`. Without it, "
                   "it is guessed for each video, which goes wrong with short or "
                   "noisy sound.")
@click.option("--reindex/--no-reindex", is_flag=True,
              help="Re-process videos even if already indexed.")
@click.option("--estimate/--no-estimate", default=True, show_default=True,
              help="Print an ETA first. The first run on a machine measures its "
                   "speed on 24 s of the first video (`mm calibrate`).")
@click.option("--skip", multiple=True, metavar="PATTERN",
              help="Leave out videos matching PATTERN, written as in .gitignore and "
                   "matched against the path under FOLDER: `edited/`, `2M4A7515.MP4`, "
                   "`*-merged-*`. Repeatable. A video already indexed that matches is "
                   "removed from the index.")
@click.option("--max-duration", type=click.FloatRange(min=0, min_open=True), callback=_finite, metavar="SECONDS",
              help="Leave out videos longer than SECONDS in this run. They stay "
                   "pending, so a run without the limit indexes them; a video "
                   "already indexed stays in the index.")
@click.option("--yes/--no-yes", is_flag=True,
              help="Do not ask before indexing videos again for another model, "
                   "segment length or stride, or before adding speech to videos "
                   "indexed without it.")
@click.pass_obj
def index(data_dir, folder, backend, window, stride, asr, asr_model, speech_language, reindex,
          estimate, skip, max_duration, yes):
    """Scan FOLDER recursively and index new, changed and failed videos.

    Skips the clips this tool exported, videos matching --skip, and videos
    longer than --max-duration. Asks before it indexes videos again for another
    model, segment length or stride, and before it adds speech to videos indexed
    without it.

    Never captions and never spends: `mm caption` does that. A video that was
    renamed or moved is not indexed again, and keeps its captions.
    """
    _alone(data_dir, "index")
    if left_out := _index(data_dir, folder, backend, window, stride, asr, asr_model,
                          speech_language, reindex, estimate, skip, max_duration, yes):
        raise click.ClickException("\n  ".join(["not everything was indexed:", *left_out]))


def _log(msg):
    """A line beside a progress bar. tqdm, not click.progressbar: click draws
    nothing when stdout is not a terminal, and `make index` runs docker without
    -t. Log lines still go through click.echo, which flushes; tqdm.write does
    not, and a piped stdout would hold every line back until the run ends."""
    from tqdm import tqdm

    with tqdm.external_write_mode():
        click.echo(msg)


@contextmanager
def _says_when_unwritable():
    try:
        yield
    except (sqlite3.DatabaseError, OSError, RuntimeError) as e:
        # LanceDB, which holds the segments, gives only the number, Windows' or Linux'.
        full = getattr(e, "errno", None) == errno.ENOSPC or re.search(r"\(os error (28|112)\)", str(e))
        if full or isinstance(e, sqlite3.OperationalError):
            without = " without --reindex" * bool(click.get_current_context().params.get("reindex"))
            raise click.ClickException(
                "stopped, because the index cannot be written: "
                f"{'the disk is full' if full else e}. What it holds is kept, and the same "
                f"command{without} goes on from there") from e
        if isinstance(e, sqlite3.DatabaseError):
            raise click.ClickException("stopped, because manifest.db or captions.db in the data "
                                       f"folder cannot be read: {e}") from e
        raise


@_says_when_unwritable()
def _index(data_dir, folder, backend, window, stride, asr, asr_model, speech_language, reindex,
           estimate, skip, max_duration, yes, alongside=None, confirm=None) -> list[str]:
    """`mm index`; returns what could not be done, a sentence for each.

    With `alongside`, a `CaptionsAlongside`, the captions are bought from the
    same reading. `confirm(manifest, store, pending, other)` then asks the one
    question of the run: `pending` holds (video id, path, seconds) of each video
    to be indexed, and `other` says whether something else than captions, as
    the speech of videos indexed earlier, needs a yes as well."""
    from tqdm import tqdm

    from .calibrate import add_indexed
    from .captions import CAPTIONS_DB, CaptionCache
    from .embeddings import backend_class, get_backend
    from .indexer import add_speech, index_pending, index_settings, refresh_segments

    try:
        captions = CaptionCache(data_dir) if (data_dir / CAPTIONS_DB).exists() else None
    except RuntimeError as e:
        raise click.ClickException(str(e)) from e
    manifest = Manifest(data_dir / "manifest.db")
    counts = manifest.scan(folder, skip)
    unreadable = counts.pop("unreadable")
    if why := unreadable.get(str(Path(folder).resolve())):
        raise click.ClickException(f"cannot be opened: {on_host(folder)} ({why})")
    for path, why in unreadable.items():
        click.echo(f"cannot be opened: {on_host(path)} ({why})")
    # Docker Desktop binds an unmounted drive as an empty folder, so an empty
    # scan with nothing indexed there before is a mistake, not a no-op. A video
    # left out by --skip was still found.
    if not unreadable and not any(counts[k] for k in (
            "new", "changed", "unchanged", "missing", "skipped", "excluded", "hidden")):
        raise click.ClickException(
            f"no videos found under {on_host(folder)} -- is the drive mounted?")
    _follow_moved(manifest, counts, data_dir, folder)
    be = backend_class(backend)
    excluded, hidden = counts.pop("excluded"), counts.pop("hidden")
    _forget(manifest, excluded, data_dir, "matches --skip")
    _forget(manifest, hidden, data_dir, "hidden, or deleted on its drive")
    gone = _forget_missing(manifest, counts, data_dir, folder, unreadable)
    counts["removed"] += len(excluded) + len(hidden)
    for path in manifest.drop_outdated_rotations():
        click.echo(f"{on_host(path)}: the file has changed since `mm rotate` turned it, so what was "
                   "set is forgotten; if the video still lies on its side, turn it again")
    skipped = counts["skipped"]
    counts["skipped"] = len(skipped)
    click.echo(f"scan: {counts}")
    for parent, n in sorted(Counter(str(Path(p).parent) for p in skipped).items()):
        click.echo(f"skipped: {n} video(s) matching --skip in {on_host(parent)}")
    settings = index_settings(be.name, window, stride, frame_size=be.frame_size)
    manifest.forget_failures(settings)
    pending = [r for r in (map(manifest.video, manifest.paths(folder)) if reindex
                           else manifest.pending(settings, folder)) if r["path"] not in gone]
    to_index = [r for r in pending
                if max_duration is None or not r["duration"] or r["duration"] <= max_duration]
    if to_index:  # Before any question and anything paid, so that a missing model stops the run here.
        be = get_backend(backend)
    store = SegmentStore(data_dir, be.name)
    # The status is one for all models: a video that failed with another one
    # can still hold segments of this one, and so can a new copy of a video.
    # What this one began or failed on, somebody has asked for already.
    again = [] if yes or reindex else [
        r for r in pending
        if (r["status"] == "done" and not manifest.unfinished(r["path"], be.name)
            or manifest.settings_differ(r, settings))
        and (max_duration is None or r["duration"] <= max_duration)]
    if again and store.count():
        # A model that holds segments of a video but no settings for them
        # indexed the file as it was before, or was stopped while it replaced
        # them, maybe under a copy's path: they are wrong, so no question.
        held = {v for s in store.segments() for v in (s["path"], s["video_id"])}
        again = [r for r in again if held.isdisjoint((r["path"], r["id"]))
                 or manifest.recorded_settings(r["path"], be.name)]
    kept = set()
    if again and not _index_again(manifest, data_dir, be, again, settings, asr, estimate,
                                  ask=not confirm):
        kept = {r["id"] for r in again}
        pending = [r for r in pending if r["id"] not in kept]
        click.echo(f"left as is: {len(again)} video(s) indexed earlier")
    speechless = []
    if asr:
        indexing = {r["id"] for r in pending}
        # By id, because identical files share their speech.
        speechless = list({
            r["id"]: r for r in sorted(manifest.not_transcribed(folder),
                                       key=lambda r: r["error"] is not None)
            if r["id"] not in indexing and os.path.exists(r["path"])
            and (max_duration is None or r["duration"] <= max_duration)}.values())
    # One whose speech failed was to have it, so it is tried again unasked.
    optional = [r for r in speechless if not r["error"]]
    if optional and not yes and not _add_speech_too(optional, ask=not confirm):
        click.echo(f"left without speech: {len(optional)} video(s) indexed earlier")
        speechless = [r for r in speechless if r["error"]]
    eta, segments, failed = (_estimate(manifest, data_dir, be, pending, window, stride, asr, max_duration)
                             if estimate and pending and to_index else (None, None, {}))
    if confirm:
        confirm(manifest, store, _lengths(manifest, pending, failed, max_duration),
                bool(again or optional) and not yes)
    if reindex:  # After the question, so that a no leaves the index as it is.
        manifest.reset(folder, be.name)
    started = time.time()
    with tqdm(total=segments, unit="segment", disable=not pending, mininterval=1.0,
              dynamic_ncols=True) as bar:
        result = index_pending(
            manifest, store, be, use_asr=asr, asr_model=asr_model,
            speech_language=speech_language,
            captions=captions,
            win=window, stride=stride, log=_log, progress=bar.update,
            folder=folder,
            failed=failed,
            max_duration=max_duration,
            kept=kept,
            timed=lambda segments, seconds: add_indexed(
                data_dir, be.name, segments, seconds - (alongside.waited if alongside else 0)),
            gone=gone,
            read=alongside and alongside.read,
        )
    minutes = (time.time() - started) / 60
    if speechless and not result["not_found"]:
        started = time.time()
        speech = add_speech(manifest, speechless, folder, asr_model, speech_language,
                            log=click.echo)
        result["speech_failed"] += speech["errors"]
        result["not_found"] = speech["not_found"]
        click.echo(f"speech: added to {speech['spoken']} video(s) indexed earlier, "
                   f"{speech['wordless']} without a spoken word, {speech['errors']} failed; "
                   f"took {(time.time() - started) / 60:.1f} min, no vector was computed again")
    refreshed = 0 if result["not_found"] else refresh_segments(
        manifest, store, captions, folder, {r["id"] for r in speechless})
    if refreshed:
        click.echo(f"refreshed: {refreshed} segment(s) indexed earlier took the captions and "
                   "speech stored since")
    # At the end, because a copy elsewhere takes over what this run indexed.
    _report_stale_elsewhere(manifest, settings, folder)
    took = f"; took {minutes:.1f} min"
    if eta is not None:
        took += f", estimated {eta / 60:.1f}"
    click.echo(f"done: {result}{took if pending else ''}")
    left_out = []
    if unreadable:
        left_out.append(f"{len(unreadable)} file(s) or folder(s) could not be opened, named above; "
                        "what the index holds of them is kept, and --skip leaves them out")
    if result["errors"]:
        left_out.append(f"{result['errors']} video(s) could not be read: `mm status --errors` "
                        "names them, and the next `mm index` tries them again")
    if result["speech_failed"]:
        left_out.append(f"the speech of {result['speech_failed']} video(s) could not be read; "
                        "the next `mm index` tries it again, --no-asr leaves it out")
    if result["not_found"]:
        left_out.append(f"stopped, because the last {result['not_found']} video(s) cannot be found "
                        "any more -- is the drive still connected? The next `mm index` goes on "
                        "with them")
    return left_out


def _lengths(manifest, pending, failed, max_duration) -> list[tuple[str, str, float]]:
    """(video id, path, seconds) of the videos that the index pass will read."""
    from .probe import probe

    lengths = []
    for row in pending:
        path = row["path"]
        # What the estimate has read. Without one, the file says it.
        duration = manifest.video(path)["duration"]
        if duration is None and path not in failed:
            with suppress(Exception):  # The index pass says what is wrong with it.
                duration = probe(path)["duration"]
                manifest.note_length(path, duration)
        if duration and (max_duration is None or duration <= max_duration):
            lengths.append((row["id"], path, duration))
    return lengths


class _PaidRun:
    """What a paid command does around its requests: says what it will buy and
    about what that costs, waits for a yes, and keeps what the run used for the
    next estimate.

    Kept are tokens, because a request's price follows from them: the stills
    make the input, and a reply is about as long however many there are.
    `name(stills)` is what runs with such requests are kept under, and
    `price(input tokens)` gives the dollars per million input and output tokens
    of a request that long, and `share` the part of it that is charged.
    `takes` says how long the run takes when its own work does not decide it."""

    def __init__(self, data_dir, backend, name, budget, yes, price, share=1, takes=None):
        self.data_dir, self.backend, self.name = data_dir, backend, name
        self.budget, self.yes = budget, yes
        self.price, self.share, self.takes = price, share, takes
        self.sent = []
        self.counted = 0
        self.started = time.time()

    def confirm(self, what: str, stills: list[int], doing: str = "Spend", needed: bool = True) -> bool:
        """`stills` holds the number of them in each request to be sent, `doing`
        begins the question. A no ends the run, unless it can do without: then False."""
        from .calibrate import load_rate

        rate = load_rate(self.data_dir, self.name(stills))
        if rate:
            per_still = rate["input_tokens"] / rate["stills"]
            reply = rate["output_tokens"] / rate["requests"]
            usd = 0.0
            for n in stills:
                per_input, per_output = self.price(n * per_still)
                usd += self.share * (n * per_still * per_input + reply * per_output) / 1e6
            cost = f"about ${usd:.2f}" if usd >= 0.01 else "under $0.01"
            if self.takes:
                takes = f", {self.takes}"
            elif rate.get("timed_stills"):
                minutes = sum(stills) * rate["seconds"] / rate["timed_stills"] / 60
                takes = f" and {max(minutes, 1):.0f} min"
            else:
                takes = ", time not known"
            click.echo(f"estimate: {what}: {cost}{takes}, by what earlier runs here used")
            if usd > self.budget:
                click.echo(f"that is over --paid-budget-usd {self.budget:g}: buying stops there, "
                           f"about {100 * self.budget / usd:.0f}% of the way")
        else:
            click.echo(f"estimate: {what}: cost not known, no earlier run like it here; "
                       "this one measures it")
        if not self.yes:
            try:
                click.confirm(f"{doing} up to ${self.budget:g}?", abort=True)
            except click.Abort as e:
                if needed or isinstance(e.__context__, KeyboardInterrupt):
                    raise
                return False
        self.started = time.time()
        return True

    def answered(self, stills: int):
        # A request without a reply used no tokens: counted, it would make the
        # next estimate too low.
        if self.backend.output_tokens > self.counted:
            self.counted = self.backend.output_tokens
            self.sent.append(stills)

    def record(self):
        from .calibrate import add_paid

        if self.sent:
            stills = sum(self.sent)
            try:
                add_paid(self.data_dir, self.name(self.sent), requests=len(self.sent),
                         stills=stills, input_tokens=self.backend.input_tokens,
                         output_tokens=self.backend.output_tokens,
                         timed_stills=0 if self.takes else stills,
                         seconds=0 if self.takes else time.time() - self.started)
            except guard.WriteRefused as e:
                # What was bought is stored; only the next estimate lacks this run.
                click.echo(f"warning: {e.message}", err=True)


def _rate(data_dir, be, video):
    """This machine's index speed with `be`, measured on `video` the first time."""
    from .calibrate import calibrate, load_speed

    rate = load_speed(data_dir, be.name)
    if rate is None:
        click.echo("calibrating: first index on this machine, measuring its "
                   "speed once (about a minute)...")
        rate = calibrate(data_dir, be, video, log=click.echo)
    return rate


def _index_again(manifest, data_dir, be, again, settings, asr, estimate, ask=True) -> bool:
    """Ask whether the videos in `again`, all indexed earlier, are to be
    indexed under `settings` too: on an archive that takes hours. Without `ask`
    this only names them, for a question that comes later."""
    from .indexer import windows

    reasons = Counter((manifest.why_pending(r, settings),
                       manifest.recorded_settings(r["path"], be.name) is not None,
                       r["status"] == "pending") for r in again)
    for (reason, replaces, new_copy), n in reasons.items():
        click.echo(f"indexed earlier{' as an identical file elsewhere' if new_copy else ''}: "
                   f"{n} video(s) need indexing again ({reason})"
                   + (", which replaces the segments they have" if replaces else ""))
    if not ask:
        return True
    takes = ""
    if estimate:
        try:
            rate = _rate(data_dir, be, again[0]["path"])
            segments = sum(len(list(windows(r["duration"], settings["win"], settings["stride"])))
                           for r in again)
            takes = (f", ~{segments * rate['s_per_segment'] / 60:.1f} min"
                     + (" plus speech recognition" if asr else ""))
        except Exception as e:
            click.echo(f"estimate: unavailable ({e})")
    return _confirm(f"Index these {len(again)} video(s) again{takes}? "
                    "No leaves them as they are and goes on with the others",
                    "--yes indexes them again without asking")


def _add_speech_too(videos, ask=True) -> bool:
    """Ask whether to transcribe `videos`, all indexed without speech: speech
    recognition is on by default, and on an archive it takes hours. `ask` as in
    `_index_again`."""
    minutes = sum(r["duration"] for r in videos) / 60
    click.echo(f"indexed without speech: {len(videos)} video(s), {minutes:.1f} min of video")
    # The model hears half a minute at a time, and a shorter video takes as long.
    takes = f"about {max(1, round(sum(math.ceil(r['duration'] / 30) for r in videos) / 2))} min"
    if not ask:
        click.echo(f"their speech is added too, which takes {takes} on a laptop's CPU; "
                   "--no-asr leaves it out")
        return True
    return _confirm(f"Add their speech? It takes {takes} on a laptop's CPU. "
                    "No leaves them as they are and goes on with the others",
                    "--yes adds the speech without asking, --no-asr leaves it out",
                    unanswered_is_no=True)


def _confirm(question, unanswered, unanswered_is_no=False) -> bool:
    """`unanswered_is_no`: go on when nobody can answer, as in a run without a
    terminal. Ctrl-C at the question ends the run either way."""
    try:
        return click.confirm(question)
    except click.Abort as e:
        click.echo()  # the question has not ended its line
        # click raises the same Abort for both; its context tells which it was.
        if unanswered_is_no and isinstance(e.__context__, EOFError):
            click.echo(f"no answer counts as no; {unanswered}")
            return False
        raise click.ClickException(f"no answer, so nothing was indexed; {unanswered}") from None


def _estimate(manifest, data_dir, be, pending, window, stride, asr, max_duration=None):
    """The ETA line, the segment count the progress bar fills, and the files
    whose probe failed here, which the index pass marks failed without waiting
    on the same hung probe a second time."""
    from tqdm import tqdm

    from .calibrate import estimate

    try:
        rate = _rate(data_dir, be, pending[0]["path"])
        # Seconds for a folder, an hour for an archive on an external drive.
        lengths = tqdm(pending, desc="reading how long each video is", unit="video", delay=3,
                       leave=False, dynamic_ncols=True)
        segments, seconds, eta, failed, too_long = estimate(lengths, rate, window, stride,
                                                            max_duration, manifest.note_length)
    except Exception as e:
        click.echo(f"estimate: unavailable ({e})")
        return None, None, {}
    for path, error in failed.items():
        click.echo(f"estimate: {on_host(path)} could not be probed, skipped this run ({error})")
    note = "; speech recognition comes on top" if asr else ""
    left_out = f", {len(too_long)} longer than --max-duration left out" if too_long else ""
    click.echo(f"estimate: {len(pending) - len(failed) - len(too_long)} video(s), {seconds / 60:.1f} min of "
               f"video, {segments} segments{left_out}, ~{eta / 60:.1f} min at "
               f"{rate['s_per_segment']} s/segment{note}")
    return eta, segments, failed


@main.command()
@click.argument("video", type=UserPath(exists=True, dir_okay=False))
@click.option("--backend", default="siglip", show_default=True)
@click.pass_obj
def calibrate(data_dir, video, backend):
    """Measure this machine's index speed on the first seconds of VIDEO.

    Pick a video from the camera you index most. `mm index` runs this by
    itself on the first video it indexes, and every video indexed later corrects
    the speed. Run it again when the old speed no longer counts, as after an
    update that makes indexing faster.
    """
    from .calibrate import calibrate as run
    from .embeddings import get_backend

    _alone(data_dir, "index")
    try:
        run(data_dir, get_backend(backend), video, log=click.echo)
    except (sqlite3.Error, OSError, RuntimeError, subprocess.SubprocessError) as e:
        raise click.ClickException(f"the speed could not be measured: {e}") from e


def _follow_moved(manifest, counts, data_dir, folder):
    """A video in FOLDER whose content the index holds under a path that is gone,
    new there or back again, keeps its segments, those of every model. For a new one
    the old path is forgotten when it is under FOLDER too; elsewhere, and when the
    index held both as copies, it can be on a drive that is away."""
    stores, left = {b: SegmentStore(data_dir, b) for b in SegmentStore.backends(data_dir)}, set()
    # What this run forgets. A path among them can still open a file: through a
    # link, or on Windows after a rename that changed only capitals.
    leaving = {p for why in ("missing", "excluded", "hidden") for p in counts[why]}
    for path, known in manifest.identical(folder).items():
        gone = [p for p in known if p in leaving or _is_gone(p)]
        # A copy that was never indexed can be gone itself by now.
        if not gone or path in leaving or not os.path.isfile(path):
            continue
        is_copy = manifest.was_indexed(path)
        # In this order a run stopped in between finds the same move again.
        manifest.start_move(path)
        vid = manifest.video(path)["id"]
        models = [b for b, store in stores.items() if store.move(vid, path)]
        if not models:
            continue
        manifest.take_over(path, known, models)
        click.echo(f"found again: {on_host(path)} (was {on_host(gone[-1])})")
        if not is_copy:
            left.update(gone)
    if left:
        _drop_videos(manifest, data_dir, sorted(left & leaving))
        for why in ("missing", "excluded", "hidden"):
            counts[why] = [p for p in counts[why] if p not in left]


def _forget_missing(manifest, counts, data_dir, folder, unreadable=()) -> set[str]:
    """Drop videos whose file is gone, and return those that stay: all when every
    one under FOLDER is gone, else those of each folder directly in it whose
    videos are all gone. One that was never indexed does not count.

    All of them missing at once is what a different mount root looks like, or a
    drive that is away, not a deletion, and indexing them again takes hours.
    Another drive can be in its place, so what this run found is no sign that it
    is there. Nor is anything but the return of a video that went missing in the
    same run: until then they stay, and two drives can take turns in one place.
    """
    missing, added = counts.pop("missing"), counts.pop("added")
    root, kept = Path(folder).resolve(), manifest.kept_missing()

    def part(path):  # The folder directly in FOLDER that holds it, or FOLDER.
        return root.joinpath(*Path(path).relative_to(root).parts[:-1][:1])

    here = set(manifest.paths(folder)).difference(missing, added, unreadable)
    # One that cannot be read counts neither as missing nor as back.
    unread = {p for p in kept if p in unreadable or p in here and not os.path.exists(p)}
    back = {(kept[p], part(p)) for p in here & kept.keys() - unread}
    known, there = here - kept.keys(), {p for p in missing if os.path.exists(p)}
    parts = {root, *map(part, known | there)} if known else set()
    gone = {p for p in missing if ((kept[p], part(p)) in back if p in kept else part(p) in parts)
            or known and (p in there or manifest.video(p)["indexed_at"] is None)}
    stay, now = set(missing) - gone, time.time()
    manifest.set_kept_missing(folder, {p: kept.get(p, now) for p in stay | unread})
    if stay and not here:
        click.echo(f"kept: all {len(stay)} indexed video(s) under {on_host(folder)} are "
                   "missing -- a different mount root? Nothing removed; `mm prune` "
                   "removes them after asking.")
    else:
        for p, n in sorted((away := Counter(map(part, stay))).items()):
            others = " and all others missing there" * (p == root and len(away) > 1)
            click.echo(f"kept: {n} video(s) in {on_host(p)} are missing -- is their drive away? If "
                       f"you deleted them, `mm prune \"{on_host(p)}\"` removes them{others} after asking.")
    _forget(manifest, sorted(gone - there), data_dir, "file no longer on disk")
    _forget(manifest, sorted(gone & there), data_dir, "cut by mm or behind a link to a folder")
    counts["removed"] = len(gone)
    return stay


def _is_mounted(path) -> bool:
    """False in a container for a path outside the folders that this run got: nothing
    can be said about it. Those above a mounted one are there too, empty and on the
    container's own disk."""
    if not os.environ.get("MM_HOST_PATHS"):
        return True
    while not os.path.exists(path):
        path = os.path.dirname(path)
    return os.stat(path).st_dev != os.stat("/").st_dev


def _is_gone(path) -> bool:
    """False for a file that may be there but cannot be reached."""
    try:
        os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        pass
    return False


def _forget(manifest, paths, data_dir, why):
    """Drop videos during `mm index`, one line each saying why."""
    if not paths:
        return
    _drop_videos(manifest, data_dir, paths)
    for path in paths:
        click.echo(f"removed: {on_host(path)} ({why})")


def _drop_videos(manifest, data_dir, paths):
    """Remove these videos' rows for every model and their manifest entries. The
    caption cache keeps their captions, so a video that comes back is not
    captioned twice."""
    stores = [SegmentStore(data_dir, b) for b in SegmentStore.backends(data_dir)]
    for path in paths:
        manifest.start_forget(path)
        for store in stores:
            store.delete_path(path)
        manifest.forget(path)
    for store in stores:
        if store.count():
            store.rebuild_fts()


def _report_stale_elsewhere(manifest, settings, folder):
    inside = {r["path"] for r in manifest.pending(settings, folder)}
    reasons = Counter(manifest.why_pending(r, settings)
                      for r in manifest.pending(settings) if r["path"] not in inside)
    for reason, n in reasons.items():
        click.echo(f"left as is: {n} video(s) outside {on_host(folder)} need re-indexing "
                   f"({reason}); `mm index` on their folder updates them")


_yes_option = click.option("--yes/--no-yes", is_flag=True,
                           help="Do not ask before a paid run; --paid-budget-usd still holds.")


def _frame_size(ctx, param, value):
    try:
        w, h = (int(v) for v in value.lower().split("x"))
    except ValueError:
        raise click.BadParameter(f"expected WxH, e.g. 640x360; got {value!r}")
    if w <= 0 or h <= 0:
        raise click.BadParameter(f"both sides must be positive; got {value!r}")
    return w, h


@main.command(
    epilog="Caption prompts: " + ", ".join(_prompt_names()))
@click.argument("folder", type=UserPath(exists=True))
@click.option("--model", default="claude-haiku-5-5", show_default=True,
              help="Claude or GPT model id, such as gpt-6-luna, or 'mock'. A Claude model "
                   "spends money on ANTHROPIC_API_KEY, a GPT model on OPENAI_API_KEY, so "
                   "both need --paid-budget-usd.")
@click.option("--paid-budget-usd", type=float, default=None,
              help="Stop sending requests once this run has spent this much, in "
                   "USD; the last one can pass it. Without it nothing is bought.")
@click.option("--backend", default="siglip", show_default=True,
              help="Which index to caption. The embedding model is not loaded.")
@click.option("--caption-set", default="default", show_default=True, callback=_set_name,
              help="Keep this pass's captions under NAME in the cache, e.g. to "
                   "compare two prompts or models with `mm caption-compare "
                   "default NAME`. Search reads one set; `mm caption-use` says which.")
@click.option("--caption-prompt", default="general", show_default=True,
              help="Caption prompt: a name (listed below, or from the axes.yaml in "
                   "the data folder) or a file path.")
@click.option("--stills-per-second", default=1.0, show_default=True,
              type=click.FloatRange(min=0, min_open=True), callback=_finite,
              help="Stills sent per second of segment, at least one a segment, "
                   "each at the centre of an equal slice of it. Each still is "
                   "about width x height / 750 input tokens (~300 for a 16:9 "
                   "still, at most 640 px on its long side), the dominant cost "
                   "of a caption pass.")
@click.option("--force/--no-force", is_flag=True,
              help="Caption again even where the cache already has one.")
@click.option("--only-marked/--no-only-marked", is_flag=True,
              help="Leave out the segments `mm mark` marked not important; a "
                   "segment without a mark is still captioned.")
@click.option("--batch/--no-batch", is_flag=True,
              help="Buy the captions in Anthropic's message batches: half the "
                   "price, mostly within an hour, 24 at the latest. A run that "
                   "is stopped finds its batches when it is started again.")
@click.option("--drop-batch", metavar="ID", multiple=True,
              help="With --batch: give up a batch that can no longer be read at "
                   "Anthropic, or that a stopped run may have sent, and buy its captions "
                   "again. Can be repeated.")
@_yes_option
@click.pass_obj
def caption(data_dir, folder, model, paid_budget_usd, backend,
            caption_set, caption_prompt, stills_per_second, force, only_marked, batch, drop_batch, yes):
    """Caption the already-indexed segments under FOLDER, or of one video.

    FOLDER may name a single video, so that --force buys new captions for
    that video alone.

    Spends, as `mm mark` and `mm probe --ranker jev` do, and asks first with
    an estimate from what earlier runs cost. Reads the segments from the
    index instead of re-embedding, decodes only the stills each caption
    needs, and rewrites the searchable text; a pass into another
    --caption-set leaves it as it was. Captions are cached in the data
    folder, so a segment is never bought twice.
    """
    from .indexer import caption_indexed

    if drop_batch and not batch:
        raise click.UsageError("--drop-batch needs --batch")
    caption_backend, paid = _caption_model(data_dir, model, paid_budget_usd,
                                           caption_prompt, batch, yes)
    _alone(data_dir, "paid")
    index_lock = _alone(data_dir, "index")
    store = SegmentStore(data_dir, backend)
    try:
        result = caption_indexed(
            Manifest(data_dir / "manifest.db"), store, caption_backend,
            folder,
            data_dir=data_dir, caption_set=caption_set,
            stills_per_second=stills_per_second,
            force=force, only_marked=only_marked, batch=batch, drop_batch=drop_batch,
            index_lock=index_lock, log=click.echo,
            confirm=paid and (lambda stills, needed: paid.confirm(
                _what_is_bought(data_dir, caption_backend, caption_set, stills), stills,
                needed=needed)),
            answered=paid and paid.answered,
        )
    except click.Abort:
        raise
    except RuntimeError as e:
        # No usable key, an unknown price, a spent budget, an unwritable cache,
        # or no index yet.
        raise click.ClickException(str(e)) from e
    finally:
        if paid:
            paid.record()
    click.echo(f"done: {result}")
    _say_spent(data_dir, caption_backend, caption_set)
    failed = []
    if result["without_caption"]:
        failed.append(f"{result['without_caption']} segment(s) got no caption: the same command"
                      + (", without --force," if force and result["captioned"] else "")
                      + " tries them again")
    if result["older_kept"]:
        failed.append(f"{result['older_kept']} segment(s) keep an older caption: only --force buys "
                      "them again, and it buys every caption of the video or folder you name")
    if result["errors"] and not failed:
        failed.append("captions that an earlier run sent failed, see above")
    if failed:
        raise click.ClickException("\n  ".join(["not every caption was made:", *failed]))


def _caption_model(data_dir, model, paid_budget_usd, caption_prompt, batch, yes):
    """What buys the captions, and the `_PaidRun` around it; none for the mock."""
    from .captions import BATCH_SHARE, get_caption_backend, model_price

    if batch and not model.startswith("claude-"):
        raise click.UsageError("--batch needs a Claude model")
    try:
        caption_backend = get_caption_backend(
            model, prompt=caption_prompt,
            paid_budget_usd=paid_budget_usd, data_dir=data_dir)
    except (ValueError, OSError) as e:
        # An unknown model or prompt, or a prompt file that cannot be read.
        raise click.BadParameter(str(e), param_hint="--model / --caption-prompt") from e
    return caption_backend, None if model == "mock" else _PaidRun(
        data_dir, caption_backend, lambda stills: f"{model} captions of {mode(stills)} stills",
        paid_budget_usd, yes, lambda n: model_price(model, n),
        share=BATCH_SHARE if batch else 1, takes="mostly within an hour" if batch else None)


def _what_is_bought(data_dir, caption_backend, caption_set, stills) -> str:
    from .captions import CaptionCache

    return (f"{len(stills)} captions by {caption_backend.name} from {sum(stills)} stills"
            + ("" if caption_set == CaptionCache(data_dir).search_set
               else f" for set {caption_set!r}, which search does not read"))


def _say_spent(data_dir, caption_backend, caption_set) -> None:
    from .captions import CaptionCache

    click.echo(f"spent: ${caption_backend.spent_usd:.4f}")
    if caption_set != (searched := CaptionCache(data_dir).search_set):
        click.echo(f"set {caption_set!r} is kept in the cache only; search reads {searched!r} "
                   f"until `mm caption-use {caption_set}`")


# The options of both commands, but for those of `mm caption` that are about
# segments indexed earlier, and `--no-estimate`, without which nobody could say
# what the captions of the new videos cost.
_BOTH = [*(p for p in index.params if p.name not in ("estimate", "yes")),
         *(p for p in caption.params if p.name in (
             "model", "paid_budget_usd", "caption_set", "caption_prompt",
             "stills_per_second", "batch"))]


@main.command(params=_BOTH, epilog="Caption prompts: " + ", ".join(_prompt_names()))
@click.option("--yes/--no-yes", is_flag=True,
              help="Do not ask at the start; --paid-budget-usd still holds.")
@click.pass_obj
def process(data_dir, folder, backend, model, paid_budget_usd, caption_set,
            caption_prompt, stills_per_second, batch, yes, **indexing):
    """Do everything that is set up for the videos under FOLDER, all its
    subfolders included: index them and, with a budget, caption them.

    The budget is --paid-budget-usd, here or in the profile's `caption:`
    section. Without one the captions are skipped, and nothing is spent.

    Does what `mm index` and then `mm caption` do, whose options and profile
    sections it takes, in less time, because each video is read once. Videos
    indexed earlier get the captions they lack at the end.

    Asks once, at the start, with an estimate of the time and the cost. When no
    caption can be bought, the videos are indexed all the same, and `mm caption`
    or the same command buys what is missing. A run that is stopped goes on
    where it was, and no caption is bought twice.
    """
    from .alongside import CaptionsAlongside
    from .captions import CaptionCache, still_times
    from .indexer import (LEFT_LACKING, CaptionsOnTheWay, caption_indexed, captions_to_buy,
                          segments_to_come)
    from .batches import UNCONFIRMED, Batches

    if model != "mock" and paid_budget_usd is None:
        click.echo("captions: skipped, no budget set; --paid-budget-usd DOLLARS "
                   "buys them")
        click.get_current_context().invoke(
            index, folder=folder, backend=backend, yes=yes, **indexing)
        return
    caption_backend, paid = _caption_model(data_dir, model, paid_budget_usd,
                                           caption_prompt, batch, yes)
    _alone(data_dir, "paid")
    index_lock = _alone(data_dir, "index")
    try:
        cache = CaptionCache(data_dir, caption_set)
    except RuntimeError as e:
        raise click.ClickException(str(e)) from e
    alongside = CaptionsAlongside(
        Manifest(data_dir / "manifest.db"), cache, caption_backend, stills_per_second, batch,
        log=_log, answered=paid and paid.answered)

    declined, away = False, set()

    def confirm(manifest, store, pending, other):
        nonlocal declined
        wanted = segments_to_come(manifest, store, folder, pending, indexing["window"],
                                  indexing["stride"], indexing["max_duration"])
        away.update(p for p in {s["path"] for s in wanted} if not os.path.exists(p))
        wanted = [s for s in wanted if s["path"] not in away]
        ends = {}
        for s in wanted:
            ends[s["path"]] = max(ends.get(s["path"], 0), s["t1"])
        try:
            to_buy, again, sent, _ = captions_to_buy(
                cache, Batches(cache), caption_backend, wanted, ends, batch, log=click.echo)
        except CaptionsOnTheWay as e:
            to_buy, again = [], set()
            alongside.stop(e)
        except RuntimeError as e:
            raise click.ClickException(str(e)) from e
        if to_buy:
            try:
                caption_backend.preflight()
                cache.check_writable()
            except RuntimeError as e:
                alongside.stop(e)
        question = None
        if alongside.stopped:
            if pending or other:
                question = "Index the videos without captions?"
        elif to_buy and paid:
            videos = {vid for vid, *_ in pending}
            later = sum(s["video_id"] not in videos for s in to_buy)
            if later < len(to_buy):
                paid.takes = ("mostly within an hour of the last video" if batch
                              else "bought while the videos are read") + (
                    f", {later} of them afterwards for videos indexed earlier" if later else "")
            if not paid.confirm(_what_is_bought(data_dir, caption_backend, caption_set, stills := [
                    len(still_times(s["t0"], s["t1"], stills_per_second)) for s in to_buy]), stills,
                    "Go on, and spend" if pending or other else "Spend",
                    needed=bool(pending or other or len(to_buy) > len(again))):
                click.echo(LEFT_LACKING)
                to_buy, declined = [], True
        elif other:
            question = "Go on?"
        if question and not yes and not _confirm(question, "--yes goes on without asking"):
            raise click.Abort
        if not alongside.stopped and (to_buy or batch and sent):
            alongside.start(sent)

    def segments():
        return segments_to_come(
            Manifest(data_dir / "manifest.db"), SegmentStore(data_dir, backend), folder,
            max_duration=indexing["max_duration"])

    def lacking():
        return {s["id"] for s in segments() if s["path"] not in away and cache.get(s) is None}

    missing = None
    try:
        with alongside:
            left_out = _index(data_dir, folder, backend, estimate=True, yes=yes,
                              alongside=alongside, confirm=confirm, **indexing)
        if alongside.bought:
            unfilled = caption_backend.unfilled
            click.echo(f"captions: {alongside.bought} bought while the videos were indexed"
                       + (f", {unfilled} of them with a part missing" if unfilled else ""))
        if alongside.unsure:
            left_out.append(f"no more captions were bought: {alongside.stopped}")
        elif not alongside.started:  # Nobody has said yes to buying any.
            if alongside.stopped:
                left_out.append(f"no captions were bought: {alongside.stopped}")
        elif (lacking() or cache.to_ask_again(caption_backend.name) & {
                s["id"] for s in segments() if s["path"] not in away}
              or batch and alongside.batches.rows()):
            if paid:
                paid.started = time.time()  # the indexing is no part of what captions take
            try:
                result = caption_indexed(
                    Manifest(data_dir / "manifest.db"), SegmentStore(data_dir, backend),
                    caption_backend, folder, data_dir=data_dir, caption_set=caption_set,
                    stills_per_second=stills_per_second, batch=batch, batches=alongside.batches,
                    index_lock=index_lock, log=click.echo, answered=paid and paid.answered,
                    confirm=(lambda *_: False) if declined else None,
                    max_duration=indexing["max_duration"], away=away)
                click.echo(f"captions: {result}")
                # Without those that have no picture, which nobody can buy.
                missing = result["without_caption"]
            except RuntimeError as e:
                left_out.append(str(e))
        # A second answer too, whose segment has its first one.
        sent = {s["id"] for s in segments()} & set(Batches(cache).on_the_way())
        coming, unsure = sent & Batches(cache).accepted(), Batches(cache).unconfirmed()
        if sent & unsure and not any(UNCONFIRMED in why for why in left_out):
            left_out.append(f"{len(sent & unsure)} caption(s) may be on the way: the same command "
                            "with --batch says what to do")
        if coming:
            left_out.append(f"{len(coming)} caption(s) are on the way: the same command with "
                            "--batch fetches them")
        if missing is None:
            missing = len(lacking() - sent)
        if missing:
            left_out.append(f"{missing} segment(s) have no caption: the same command" + (
                " with --batch buys them" if sent else ", or `mm caption`, buys them"))
    finally:
        if paid:
            paid.record()
    _say_spent(data_dir, caption_backend, caption_set)
    if left_out:
        raise click.ClickException("\n  ".join(["not everything was done:", *left_out]))


@main.command()
@click.argument("folder", type=UserPath(exists=True))
@click.option("--model", default="claude-haiku-5-5", show_default=True,
              help="Claude or GPT model id, or 'mock'. Spends as `mm caption` does.")
@click.option("--paid-budget-usd", type=float, default=None,
              help="Stop sending requests once this run has spent this much, in "
                   "USD; the last one can pass it. Without it nothing is bought.")
@click.option("--backend", default="siglip", show_default=True,
              help="Which index to mark. The embedding model is not loaded.")
@click.option("--force/--no-force", is_flag=True,
              help="Ask again for a video that was marked before.")
@click.option("--footage", default="", metavar="TEXT",
              help="What kind of video it is, for the question the model gets, "
                   "e.g. parkour.")
@click.option("--keep", default="", metavar="TEXT",
              help="What to look for in it, e.g. 'moves, tricks'. Without it: "
                   "anything a viewer would want to see.")
@_yes_option
@click.pass_obj
def mark(data_dir, folder, model, paid_budget_usd, backend, force, footage, keep, yes):
    """Find the long parts of the indexed videos under FOLDER, or of one video,
    in which nothing is going on, for `mm shorten` and
    `mm caption --only-marked`.

    One request per video: the model sees the whole video as numbered grids
    of one still a second (81 to an image) and names the parts of 10 seconds or
    more that nobody would miss, and the best part. When it would leave out the
    whole video, a second request asks whether the video can go, and only then
    is it marked as holding nothing. About 59 image tokens a second
    of video and request on Claude 4.7 and later models; older ones see each
    grid shrunk to 1456x815.
    """
    from .captions import get_caption_backend, model_price
    from .indexer import mark_indexed

    try:
        mark_backend = get_caption_backend(
            model, paid_budget_usd=paid_budget_usd)
    except (ValueError, OSError) as e:
        raise click.BadParameter(str(e), param_hint="--model") from e
    _alone(data_dir, "paid")
    paid = None if model == "mock" else _PaidRun(
        data_dir, mark_backend, lambda _: f"{model} marks", paid_budget_usd, yes,
        lambda n: model_price(model, n))
    try:
        result = mark_indexed(
            Manifest(data_dir / "manifest.db"), SegmentStore(data_dir, backend),
            mark_backend, folder, data_dir=data_dir, force=force, footage=footage,
            keep=keep, log=click.echo,
            confirm=paid and (lambda stills: paid.confirm(
                f"marks for {len(stills)} video(s) by {model} from {sum(stills)} stills",
                stills)),
            answered=paid and paid.answered)
    except click.Abort:
        raise
    except RuntimeError as e:
        raise click.ClickException(str(e)) from e
    finally:
        if paid:
            paid.record()
    click.echo(f"done: {result}")
    click.echo(f"spent: ${mark_backend.spent_usd:.4f}")
    if result["errors"]:
        raise click.ClickException(f"not every video was marked: {result['errors']} failed, see above")


@main.command("caption-compare")
@click.argument("caption_sets", nargs=-1, required=True, callback=_set_names)
@click.option("-o", "--output", default=None, type=UserPath(file_okay=False),
              help="Folder for the page and its key "
                   "[default: DATA_DIR/cuts/caption-compare_<time>/].")
@click.option("--frames-dir", default=None, type=UserPath(exists=True, file_okay=False),
              help="Use stills already extracted here, named <seg id>_*.jpg, "
                   "instead of decoding the videos.")
@click.option("--blind/--no-blind", default=True, show_default=True,
              help="Hide which set wrote which caption and shuffle their "
                   "order, so a comparison can be judged without knowing.")
@click.option("--seed", default=0, show_default=True, help="Shuffle seed.")
@click.pass_obj
def caption_compare(data_dir, caption_sets, output, frames_dir, blind, seed):
    """Render CAPTION_SETS from the cache side by side as one HTML page.

    Compares the segments every set has captioned. Marks where the models
    disagree, and by default hides which set is which so the result can be
    judged blind. Each segment shows its stills when its video is on disk.
    """
    from .captions import CaptionCache
    from .compare import build

    if output:
        guard.output(output)
    sets = {name: CaptionCache(data_dir, name).rows() for name in caption_sets}
    for name, rows in sets.items():
        if not rows:
            raise click.ClickException(f"no captions in set {name!r}; `mm status` lists the sets")
    folder = Path(output) if output else _cut_dir(data_dir, "caption-compare")
    page = _new_file(folder, "caption-comparison.html")
    key_path = _new_file(folder, "caption-comparison-key.csv") if blind else None
    manifest = Manifest(data_dir / "manifest.db")
    videos = {vid: manifest.video(vid) for vid in {r["video_id"] for rows in sets.values() for r in rows}}
    try:
        html, order_map = build(
            sets, videos={vid: row["path"] for vid, row in videos.items() if row},
            frames_dir=Path(frames_dir) if frames_dir else None, blind=blind, seed=seed,
            rotation=manifest.rotation)
    except ValueError as e:
        raise click.ClickException(str(e)) from e
    guard.write_text(page, html, new=True)
    click.echo(f"wrote {on_host(page)} ({page.stat().st_size / 1e6:.1f} MB)")
    if key_path:
        guard.write_csv(key_path, list(order_map[0]), order_map, new=True)
        click.echo(f"key: {on_host(key_path)} — leave it shut until every segment is judged")


@main.command("caption-export")
@click.argument("caption_set", default="default", callback=_set_name)
@click.option("-o", "--output", default=None, type=UserPath(file_okay=False),
              help="Folder for the CSV [default: DATA_DIR/cuts/caption-export_<time>/].")
@click.pass_obj
def caption_export(data_dir, caption_set, output):
    """Write CAPTION_SET from the cache as `<CAPTION_SET>.csv`, for use outside the tool."""
    from .captions import CaptionCache

    if output:
        guard.output(output)
    cache = CaptionCache(data_dir, caption_set)
    if not cache.rows():
        raise click.ClickException(f"no captions in set {caption_set!r}; `mm status` lists the sets")
    path = _new_file(Path(output) if output else _cut_dir(data_dir, "caption-export"),
                     f"{caption_set}.csv")
    click.echo(f"wrote {on_host(path)} ({cache.export(path)} captions)")


@main.command("caption-use")
@click.argument("caption_set", callback=_set_name)
@click.pass_obj
def caption_use(data_dir, caption_set):
    """Let search read the captions of CAPTION_SET, and no others, from now on.

    Buys and deletes nothing: the set read before stays, and the same command
    with its name goes back to it. `mm status` lists the sets. `mm eval` and
    `mm probe` read what search reads."""
    from .captions import DEFAULT_SET
    from .indexer import use_captions

    _alone(data_dir, "index")
    cache = _caption_set(data_dir, caption_set, may_be_empty=caption_set == DEFAULT_SET)
    if caption_set == cache.search_set and not cache.coming_set:
        click.echo(f"search reads set {caption_set!r} already")
        return
    try:
        cache.check_writable()
        manifest = Manifest(data_dir / "manifest.db")
        cache.announce()
        for backend in SegmentStore.backends(data_dir):
            captioned, n, waiting = use_captions(manifest, SegmentStore(data_dir, backend), cache)
            click.echo(f"index {backend!r}: {captioned} of {n} segments have a caption in set "
                       f"{caption_set!r}" + (f"; {waiting} of changed videos keep their old text "
                                             "until `mm index`" if waiting else ""))
        cache.let_search_read()
    except (RuntimeError, sqlite3.Error) as e:
        raise click.ClickException(f"{e}; run the same command again") from e
    click.echo(f"search reads set {caption_set!r}")


def _caption_set(data_dir, caption_set, may_be_empty=False):
    from .captions import CaptionCache

    cache = CaptionCache(data_dir, caption_set)
    sets = [name for name, _ in cache.sets()]
    if caption_set not in sets and not may_be_empty:
        raise click.ClickException(f"no captions in set {caption_set!r}; there are: "
                                   f"{', '.join(sets) or 'none'}")
    return cache


@main.command("caption-drop")
@click.argument("axis", required=False)
@click.option("--caption-set", default=None,
              callback=lambda c, p, v: None if v is None else _set_name(c, p, v),
              help="Delete this whole set of captions instead, for example those "
                   "of a model that turned out worse.")
@click.option("--yes/--no-yes", is_flag=True, help="Delete without asking.")
@click.pass_obj
def caption_drop(data_dir, axis, caption_set, yes):
    """Delete AXIS, a caption part no longer in use, from every caption set,
    or one whole --caption-set that search does not read, after asking.

    Captions were paid for, so nothing else deletes them."""
    from .batches import Batches
    from .captions import CONSOLE_BATCHES, CaptionCache

    if bool(axis) == bool(caption_set):
        raise click.UsageError("say what to delete: either AXIS or --caption-set NAME")
    if caption_set:
        _alone(data_dir, "paid")
        _alone(data_dir, "index")
        batches = Batches(CaptionCache(data_dir, caption_set))
        cache = _caption_set(data_dir, caption_set, may_be_empty=bool(batches.rows()))
        if caption_set == cache.search_set:
            raise click.ClickException(f"search reads set {caption_set!r}; `mm caption-use` with "
                                       "another set first")
        if cache.coming_set:
            raise click.ClickException(f"`mm caption-use {cache.coming_set}` was stopped before "
                                       "its end, so search finds captions of two sets; run it "
                                       f"again, or `mm caption-use {cache.search_set}`")
        unsure = batches.unconfirmed()
        if sent := batches.accepted():
            raise click.ClickException(
                f"{len(sent)} captions of set {caption_set!r} are on the way and will be paid for; "
                "fetch them with `mm caption --batch` and this --caption-set, then delete the set")
        what = (f"set {caption_set!r}: {dict(cache.sets()).get(caption_set, 0)} caption(s)"
                + (f" by {', '.join(models)}" if (models := cache.models()) else ""))
        if unsure:
            click.echo(f"{len(unsure)} more caption(s) of this set may be on the way: look for their "
                       f"batch at {CONSOLE_BATCHES} and cancel it there")
        if not yes:
            click.confirm(f"Delete {what}? Only buying them again brings them back.", abort=True)
        try:
            cache.drop_set()
            for batch in batches.what_to_do():
                batches.forget(batch)
        except (RuntimeError, sqlite3.Error) as e:
            raise click.ClickException(f"nothing was deleted: {e}") from e
        click.echo(f"deleted: {what}")
        return
    cache = CaptionCache(data_dir)
    unused = cache.unused_axes()
    if axis not in unused:
        raise click.ClickException(f"{axis!r} is not an unused part of the captions; "
                                   f"unused: {', '.join(unused) or 'none'}")
    if not yes:
        click.confirm(f"Delete {axis!r} from {unused[axis]} caption(s)?", abort=True)
    cache.drop_axis(axis)
    click.echo(f"deleted: {axis!r} from {unused[axis]} caption(s); a search can still find it "
               "until the next `mm index`")


PART = "part_"


class _WithParts(click.Command):
    """Has an option for each part of a caption, those of the data folder's own
    `axes.yaml` too."""

    def get_params(self, ctx):
        from .axes import Axes

        axes = Axes(ctx.obj)
        return super().get_params(ctx) + [
            click.Option([f"--{a}", PART + a], metavar="WORDS",
                         help=f"Only moments whose caption has these words as {a!r}"
                              + (f": {', '.join(axes.values(a))}." if axes.values(a) else "."))
            for a in axes.defined]


@main.command(cls=_WithParts)
@click.argument("query", required=False)
@click.option("--example", "examples", multiple=True, metavar="PROJECT.llc",
              type=UserPath(exists=True, dir_okay=False),
              help="Instead of QUERY: find moments in the other videos like the "
                   "segments of this LosslessCut project, for example one that "
                   "`mm search` wrote and you corrected. Its video has to be indexed. "
                   "Repeatable.")
@click.option("-k", default=10, show_default=True, type=click.IntRange(min=1), help="Max results.")
@click.option("--backend", default="siglip", show_default=True)
@click.option("--json/--no-json", "as_json", is_flag=True,
              help="Print the hits as JSON; the paths of projects and clips go to stderr.")
@click.option("-o", "--output", default=None, type=UserPath(file_okay=False),
              help="Folder for the LosslessCut projects "
                   "[default: DATA_DIR/cuts/<query>_<time>/]. They name their "
                   "video relative to this folder, so open them where they are.")
@click.option("--clips/--no-clips", is_flag=True,
              help="Also write a small clip of each hit beside the projects, best hit first, "
                   "to look through in a player: 640 pixels on the longer side, not for "
                   "editing. Of 4K footage this takes two to three times as long as the clips play.")
@click.option("--pad", default=1.0, show_default=True, type=click.FloatRange(min=0),
              callback=_finite,
              help="Seconds added before and after each hit, in what is "
                   "printed and in the projects, so `mm cut` cuts what "
                   "LosslessCut shows.")
@click.option("--before", default=None, type=click.FloatRange(min=0), callback=_finite,
              help="Seconds added before each hit, instead of --pad.")
@click.option("--after", default=None, type=click.FloatRange(min=0), callback=_finite,
              help="Seconds added after each hit, instead of --pad: --after 5 also shows how the "
                   "others react to a jump.")
@click.option("--static/--moving", "static", default=None,
              help="Keep only locked-off shots, or only shots where most of "
                   "the frame changes. A filter, not a search term. Segments "
                   "with no motion value carry none and drop out.")
@click.option("--static-max", default=STATIC_MAX, show_default=True,
              help="A shot is static when fewer than this fraction of pixels "
                   "change between frames. Applied here, not at index time, "
                   "so retuning it costs nothing.")
@click.option("--rerank/--no-rerank", "reranks", default=False,
              help="Let a hosted model read the speech and captions stored for the "
                   "first 20 segments and move up those that fit; about $0.0005 a "
                   "search with the default model. When it cannot, the search's own "
                   "order stands.")
@click.option("--rerank-model", default="claude-haiku-5-5", show_default=True,
              help="Claude or GPT model id for --rerank, such as gpt-6-luna.")
@click.option("--paid-budget-usd", type=float, default=None,
              help="The most --rerank may spend, which it needs. Nothing is sent when one "
                   "answer of the model can cost more.")
@click.pass_obj
def search(data_dir, query, examples, k, backend, as_json, output, clips, pad, before, after, static, static_max,
           reranks, rerank_model, paid_budget_usd, **parts):
    """Rank the moments matching QUERY, print them, and write one LosslessCut
    project per video with the hits as segments. Cuts nothing: `mm cut`
    does, once the projects look right."""
    from .embeddings import get_backend
    from .export import NameTaken, clip_name, preview_clip, slug, write_llc_projects
    from .search import search as run_search

    if bool(query) == bool(examples):
        raise click.UsageError("say what to search for: either words or --example PROJECT.llc")
    if examples and reranks:
        raise click.UsageError("--rerank compares captions with the words of a search; "
                               "with --example use --no-rerank")
    if reranks:
        from .captions import THINKING_ROOM, get_caption_backend, model_price
        from .rerank import CLIENT
        from .rerank import rerank as run_rerank

        try:
            model = get_caption_backend(rerank_model, paid_budget_usd=paid_budget_usd, **CLIENT)
        except ValueError as e:
            raise click.BadParameter(str(e), param_hint="--rerank-model") from e
    manifest = Manifest(data_dir / "manifest.db")
    # Examples are vectors of the index already, so no model has to load.
    be = None if examples else get_backend(backend)
    store = SegmentStore(data_dir, be.name if be else backend)
    shown = []
    if examples:
        from .export import open_project

        query = f"like {Path(examples[0]).stem}"
        for project in examples:
            video, segments = open_project(project, manifest.find_video)
            # By content, because cameras use the same file names again.
            try:
                vid = manifest.id_of(video)
            except OSError as e:
                raise click.ClickException(f"{on_host(video)} cannot be read: {e}") from e
            if not store.table.count_rows(f"video_id = '{vid}'"):
                raise click.ClickException(
                    f"{on_host(project)}: its video {on_host(video)} is not indexed with the model "
                    f"{backend!r}; run `mm index --backend {backend}` on its folder first")
            # LosslessCut can hold a segment past the end of the video.
            spans = [(vid, start, end) for start, end, _ in segments if end > start]
            if not spans:
                raise click.ClickException(f"{on_host(project)}: all its segments lie after the end of its video")
            click.echo(f"{len(spans)} example(s) from {on_host(video)}, which is not searched", err=True)
            shown += spans

    def rerank(query, hits):
        try:
            model.preflight()
            _, per_output = model_price(rerank_model) or (0, 0)
            # Rounded up, so that the amount named here is enough as a limit.
            most = math.ceil(THINKING_ROOM * per_output / 100) / 1e4
            if most and most > paid_budget_usd:
                raise RuntimeError(f"one answer of {rerank_model} can cost ${most:g}, over "
                                   f"--paid-budget-usd {paid_budget_usd:g}")
            reranked = run_rerank(query, hits, model)
        except Exception as e:
            # The search itself is done, so nothing here may lose it.
            cost = f" (cost up to ${model.spent_usd:.4f})" if model.spent_usd else ""
            click.echo(f"not reranked: {e}{cost}", err=True)
            return hits
        click.echo(f"reranked by {rerank_model} for ${model.spent_usd:.4f}", err=True)
        return reranked

    parts = {p.removeprefix(PART): w for p, w in parts.items() if w is not None}
    try:
        hits = run_search(query, be, store, k=k, static=static, static_max=static_max,
                          axes=click.get_current_context().meta.get(SEARCHED_AXES, ()),
                          parts=parts, rerank=rerank if reranks else None, examples=shown)
    except ValueError as e:
        raise click.ClickException(str(e)) from e
    for part in parts:
        if n := store.lacking(part):
            click.echo(f"left out: {n} segment(s) indexed before the index held {part!r}; "
                       "`mm index` on their footage adds it from the stored captions", err=True)
    # A --pad that is typed also wins over a profile's --before or --after.
    before, after = (pad if side is None or _typed("pad") and not _typed(name) else side
                     for name, side in (("before", before), ("after", after)))
    for h in hits:
        row = manifest.video(h["path"])
        h["t0"] = max(0.0, h["t0"] - before)
        # A changed video keeps its rows until `mm index`: its length can be
        # unknown, or that of a file which now ends before the hit does.
        h["t1"] = h["t1"] + after if row is None or row["duration"] is None \
            else max(h["t1"], min(row["duration"], h["t1"] + after))
    if as_json:
        click.echo(jsonlib.dumps(
            [{**{k_: h[k_] for k_ in ("t0", "t1", "score", "captions")}, "path": on_host(h["path"])}
             for h in hits], indent=2))
    elif not hits:
        click.echo("no results")
    else:
        for h in hits:
            click.echo(f"{on_host(h['path'])}\n  {fmt_ts(h['t0'])} - {fmt_ts(math.ceil(h['t1']))}")
            for c in h["captions"]:
                click.echo(f"  {fmt_ts(c['t0'])} \"{c['text'][:120]}\"")
    if not hits:
        return
    gone, replaced = [], []
    for path, video_id in {h["path"]: h["video_id"] for h in hits}.items():
        row = manifest.video(path)
        if _is_gone(path) and _is_mounted(path):
            gone.append(on_host(path))
        elif row and (row["id"] != video_id or manifest.is_another_file(row)):
            replaced.append(on_host(path))
    if gone:
        click.echo(f"not there: {', '.join(gone)}: plug in the drive, or `mm index` the folder if "
                   "they were renamed, moved or deleted", err=True)
    if replaced:
        click.echo(f"replaced by another file since the index was made: {', '.join(replaced)}: "
                   "`mm index` the folder and search again", err=True)
    if output:
        guard.output(output)
    out_dir, failed = Path(output or _cut_dir(data_dir, slug(query))), []
    written, taken = write_llc_projects(hits, out_dir, query, manifest)
    for f in written:
        click.echo(f"project: {on_host(f)}", err=as_json)
    note = _noting(manifest, data_dir)
    for rank, h in enumerate(hits if clips else (), 1):
        name = Path(clip_name(h["path"], h["t0"], h["t1"], prefix=f"{rank:02d}_"))
        # Not the name that `mm cut` gives the clip of the same hit.
        clip = str(out_dir / f"{name.stem}-preview.mp4")
        if not os.path.exists(h["path"]):
            failed.append(f"{on_host(clip)}: its video is not there"
                          + ("" if _is_mounted(h["path"]) else ", name its footage folder with VIDEOS"))
            continue
        if on_host(h["path"]) in replaced:
            failed.append(f"{on_host(clip)}: its video was replaced by another file")
            continue
        try:
            preview_clip(h["path"], h["t0"], h["t1"], clip, manifest.rotation(h["path"]), note)
        except NameTaken:
            taken.append(clip)
        except guard.WriteRefused:
            raise
        except Exception as e:  # whatever is wrong with one video, the others get theirs
            failed.append(f"{on_host(clip)}: {e}")
        else:
            click.echo(f"clip {rank}/{len(hits)}: {on_host(clip)}", err=as_json)
    _end_run(taken=taken, failed=failed)


@main.command()
@click.argument("projects", nargs=-1, required=True,
                type=UserPath(exists=True, dir_okay=False))
@click.option("-o", "--output", default=None, type=UserPath(file_okay=False),
              help="Folder for the clips [default: DATA_DIR/cuts/<project>_<time>/].")
@click.option("--smart/--no-smart", default=True, show_default=True,
              help="Frame-accurate cuts, recoding only the frames between each "
                   "cut and its nearest keyframe. --no-smart copies without "
                   "recoding and starts at the keyframe before (up to ~1 s early).")
@click.option("--join/--no-join", is_flag=True,
              help="Write one video per project, <project>.<ext>, that holds all its "
                   "segments one after the other, instead of a clip for each. "
                   "<project>-joined.<ext> when the source itself has that name.")
@click.option("--re-encode/--no-re-encode", "re_encode", is_flag=True,
              help="Encode each whole clip again, exact at both ends. Every "
                   "setting below defaults to the source's own; timecode and "
                   "creation time are kept.")
@click.option("--size", default=None, callback=lambda c, p, v: v and _frame_size(c, p, v),
              help="With --re-encode: frame size WxH, e.g. 1920x1080.")
@click.option("--codec", default=None, type=click.Choice(["h264", "h265", "prores"]),
              help="With --re-encode: h264 for phones and the web (an .mp4), h265 smaller, "
                   "prores for editing (a .mov).")
@click.option("--crf", default=None, type=click.IntRange(0, 51),
              help="With --re-encode: ffmpeg's constant quality, lower is better "
                   "and bigger (18 looks lossless). Without it the clip aims at the "
                   "source's bitrate. Not for prores.")
@click.option("--fps", default=None, type=click.FloatRange(min=0, min_open=True), callback=_finite,
              help="With --re-encode: frame rate.")
@click.option("--no-audio/--audio", "no_audio", is_flag=True, help="With --re-encode: drop the sound.")
@click.pass_obj
def cut(data_dir, projects, output, smart, join, re_encode, size, codec, crf, fps, no_audio):
    """Cut every segment of each LosslessCut PROJECT (.llc) into a clip,
    exactly as the project says: one written by `mm search` or saved in
    LosslessCut. A segment ranked by `mm search` gets its rank in front of
    the clip's name. A taken name, a failed cut or a project that cannot be
    read does not stop the rest."""
    from .export import Encode, NameTaken, cut_project, join_project

    if join and (re_encode or not smart):
        raise click.UsageError(
            "--join cuts at the exact frames without encoding the whole video; leave out --re-encode "
            "and --no-smart. What a profile or config.yaml sets is turned off with --no-join, "
            "--no-re-encode or --smart")
    encode = None
    if re_encode:
        if not smart:
            raise click.UsageError(
                "--re-encode and --no-smart are two different cuts; pick one. What a profile or "
                "config.yaml sets is turned off with --no-re-encode or --smart")
        if codec == "prores" and crf is not None:
            if _typed("crf"):
                raise click.UsageError("prores has no --crf; leave it out")
            crf = None
        encode = Encode(size=size, codec=codec, crf=crf, fps=fps, audio=not no_audio)
    elif unused := [n for n, v in (("size", size), ("codec", codec), ("crf", crf), ("fps", fps),
                                   ("no_audio", no_audio or None)) if v is not None]:
        if any(map(_typed, unused)):
            raise click.UsageError("--size, --codec, --crf, --fps and --no-audio need --re-encode")
        if not _typed("re_encode"):
            click.echo("these clips are not encoded again, so they do not get the "
                       f"{', '.join(unused).replace('_', '-')} of the profile or config.yaml: "
                       "only --re-encode applies it", err=True)
    if output:
        guard.output(output)
    try:
        manifest = Manifest(data_dir / "manifest.db")
        guard.check_database(manifest.conn)
    except (OSError, sqlite3.Error) as e:
        raise click.ClickException(
            f"nothing was cut: the clips cannot be noted in {on_host(data_dir / 'manifest.db')} "
            f"({e}), and a later `mm index` would take them for footage") from e

    note = _noting(manifest, data_dir)

    def say_how_to_shorten(project):
        if smart and not encode and manifest.waits_for_cut(project):
            click.echo(f"{on_host(project)}: for `mm shorten`, cut it into another folder (`-o`); a "
                       "shorter version counts only when one run wrote all of it")

    def note_shorter(project, video, files):
        try:
            manifest.add_shorter_files(project, video, files)
        except OSError as e:
            failed.append(f"{on_host(project)}: it is cut, but not noted for `mm shorten`, because a "
                          f"file cannot be read: {e}; cut it again into another folder (`-o`)")

    smeared: dict[str, list[float]] = {}

    def say_smeared(out, video):
        if out in smeared:
            times = ", ".join(f"{t:.3f}" for t in smeared[out])
            click.echo(f"look at {on_host(out)}: {on_host(video)} is damaged at {times} s, and the "
                       "picture can be smeared from just before that on", err=True)

    taken, failed = [], []
    for project in projects:
        out_dir = output or _cut_dir(data_dir, Path(project).stem)
        smeared.clear()  # a clip that failed leaves its name to one of the next project
        try:
            if join:
                out, video, parts = join_project(project, out_dir, manifest.find_video, note,
                                                 manifest.rotation, smeared.__setitem__)
                manifest.add_cut(video)
                note_shorter(project, video, [(out, parts)])
                click.echo(f"{on_host(out)}  <- {on_host(video)} {len(parts)} part(s), "
                           f"{fmt_ts(sum(b - a for a, b in parts))}")
                say_smeared(out, video)
                _say_lost_sound(video)
                continue
            written, project_taken, project_failed = cut_project(
                project, out_dir, smart=smart, encode=encode, find=manifest.find_video,
                note=note, rotation=manifest.rotation, smeared=smeared.__setitem__)
        except guard.WriteRefused:
            raise
        except NameTaken as e:
            taken.append(e.path)
            say_how_to_shorten(project)
            continue
        except click.ClickException as e:
            failed.append(e.message)
            continue
        for out, video, a0, a1 in written:
            manifest.add_cut(video)
            click.echo(f"{on_host(out)}  <- {on_host(video)} {fmt_ts(a0)} - {fmt_ts(a1)}")
            say_smeared(out, video)
        if written and not no_audio:
            _say_lost_sound(written[0][1])
        if written and encode:
            _say_lost_subtitles(written[0][1])
        # Only the default cut holds the project's exact parts in full quality.
        if written and smart and not (encode or project_taken or project_failed):
            note_shorter(project, written[0][1], [(out, [(a0, a1)]) for out, _, a0, a1 in written])
        if project_taken:
            say_how_to_shorten(project)
        taken += project_taken
        failed += project_failed
    _end_run(taken=taken, failed=failed)


@main.command()
@click.argument("folder", type=UserPath(exists=True))
@click.option("-o", "--output", default=None, type=UserPath(file_okay=False),
              help="Folder for the projects and the list [default: DATA_DIR/cuts/shorten_<time>/].")
@click.option("--protect", multiple=True, metavar="PATTERN",
              help="Never list a video that matches PATTERN, written as in .gitignore: a folder "
                   "name such as `family/`, a path in FOLDER or a whole path. Repeatable; a "
                   "profile's patterns count too.")
@click.option("--labels", default=None, type=UserPath(dir_okay=False),
              help="Labels CSV: a video in it is never listed as useless, nor when its shorter "
                   "version lacks a labelled moment [default: DATA_DIR/labels.csv].")
@click.pass_context
def shorten(ctx, folder, output, protect, labels):
    """Suggest shorter versions of videos with long parts in which nothing
    is going on, as `mm mark` found them.

    Writes one LosslessCut project for each such video under FOLDER, or for one
    video, with the parts that are left: check it in LosslessCut, then `mm cut`
    writes a clip of each part, or one video of them all with --join. The other
    videos get no project.

    Also lists the videos that could go, for you to look through: those with
    nothing worth keeping, and originals with a whole shorter version. Spends
    nothing and deletes nothing.
    """
    from .evaluate import file_names, load_labels
    from .marks import MarkStore
    from .shorten import shorten as run_shorten

    data_dir = ctx.obj
    _alone(data_dir, "shorten")
    # One pattern typed must not switch off those a profile protects with.
    protect = dict.fromkeys([*protect, *((ctx.default_map or {}).get("protect") or ())])
    if labels and not Path(labels).is_file():
        raise click.ClickException(f"no labels file at {on_host(labels)}")
    labels = Path(labels or data_dir / "labels.csv")
    if output:
        guard.output(output)
        guard.output_folder(output)
    try:
        labelled, rows = {}, load_labels(str(labels), timed=False) if labels.is_file() else []
        for row in rows:
            for name in file_names(row["video"]):
                spans = labelled.setdefault(name, [])
                if row["t0"] is not None:
                    spans.append((row["t0"], row["t1"]))
        click.echo(f"labels: {on_host(labels)}, {len({r['video'] for r in rows})} video(s)" if labels.is_file()
                   else f"labels: none at {on_host(labels)}")
        manifest = Manifest(data_dir / "manifest.db")
        guard.check_database(manifest.conn)
        known = manifest.names()
        if unknown := sorted({r["video"] for r in rows if not file_names(r["video"]) & known}):
            click.echo("a label protects nothing, because no indexed video has that name: "
                       + ", ".join(unknown))
        result = run_shorten(manifest, MarkStore(data_dir), folder,
                             output or _cut_dir(data_dir, "shorten"),
                             labelled=labelled, protect=protect, log=click.echo)
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as e:
        raise click.ClickException(str(e)) from e
    if result["shortened"]:
        click.echo("next: check the projects in LosslessCut, then `mm cut` them")
    if result["protected"]:
        click.echo(f"protected: {result['protected']}")
    if result["list"]:
        click.echo("videos to look through, no permission to delete them: "
                   f"{on_host(result['list'])}")
    click.echo(f"done: {result['shortened']} shortened, {result['waiting']} with a project from "
               f"an earlier run, {result['listed']} listed, {result['whole']} kept whole, "
               f"{result['not_judged']} not judged")
    _end_run(taken=result["taken"])


@main.command()
@click.argument("video", type=UserPath(exists=True, dir_okay=False))
@click.option("-o", "--output", default=None, type=UserPath(file_okay=False),
              help="Folder for the project [default: DATA_DIR/cuts/best_<time>/].")
@click.pass_obj
def best(data_dir, video, output):
    """Keep only the best part of one VIDEO, as `mm mark` found it.

    Writes one LosslessCut project, <video>-best.llc: check it in LosslessCut,
    then `mm cut` writes the clip. For a video with a single good part; `mm
    shorten` keeps several. Spends nothing, deletes nothing, and never puts
    VIDEO on the list of videos that could go.
    """
    from .marks import MarkStore
    from .shorten import best_of

    if output:
        guard.output(output)
    try:
        manifest = Manifest(data_dir / "manifest.db")
        project = best_of(manifest, MarkStore(data_dir), video, output or _cut_dir(data_dir, "best"))
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as e:
        raise click.ClickException(str(e)) from e
    click.echo(f"project: {on_host(project)}")
    click.echo("next: check it in LosslessCut, then `mm cut` it")


@main.command()
@click.option("--labels", default=None, type=UserPath(dir_okay=False),
              help="Labels CSV (query,video,start,end) "
                   "[default: DATA_DIR/labels.csv, where `mm annotate` writes].")
@click.option("-k", default=10, show_default=True, type=click.IntRange(min=1),
              help="Hits scored per query.")
@click.option("--backend", default="siglip", show_default=True)
@click.pass_obj
def eval(data_dir, labels, k, backend):
    """Score search quality against the labels."""
    from .embeddings import get_backend
    from .evaluate import evaluate, load_labels

    labels = Path(labels) if labels else data_dir / "labels.csv"
    if not labels.is_file():
        raise click.ClickException(f"no labels file at {on_host(labels)}")
    click.echo(f"labels: {on_host(labels)}")
    try:
        rows = load_labels(labels)
    except ValueError as e:
        raise click.ClickException(str(e)) from None
    if not rows:
        raise click.ClickException("no labels to score: no row has a video, a start and an end")
    be = get_backend(backend)
    store = SegmentStore(data_dir, be.name)
    copies = defaultdict(set)
    if (index := data_dir / "manifest.db").exists():
        manifest = Manifest(index)
        for path in manifest.paths():
            copies[manifest.video(path)["id"]].add(path)
    try:
        report = evaluate(rows, be, store, k=k, copies=copies,
                          axes=click.get_current_context().meta.get(SEARCHED_AXES, ()))
    except ValueError as e:
        raise click.ClickException(str(e)) from None
    for q in report["per_query"]:
        click.echo(f"  {q['found']}/{q['total']}  {q['query']}")
    click.echo(
        f"recall@{report['k']}: {report['recall']:.2f}"
        f"   MRR: {report['mrr']:.2f}   ({report['n_labels']} labels)"
    )


def _noting(manifest: Manifest, data_dir: Path):
    """What `export_clip` takes as `note`: `mm index` then leaves the clip out."""
    @contextmanager
    def note(written, clip):
        try:
            manifest.add_own(written)
            new = manifest.add_export(clip)
        except (OSError, sqlite3.Error) as e:
            raise guard.WriteRefused(
                f"stopped: {on_host(clip)} cannot be noted in {on_host(data_dir / 'manifest.db')} "
                f"({e}), and a later `mm index` would take it for footage. The clips before it "
                "are written.") from e
        try:
            yield
        except BaseException:
            # A video that gets this name later is no clip of ours. The clip can be there
            # all the same: this run was stopped right after, or another one wrote it.
            if new and not manifest.holds_a_clip(Path(clip)):
                manifest.forget_export(clip)
            raise

    return note


def _end_run(taken: list[str] = (), failed: list[str] = ()) -> None:
    """End a run that skipped or failed some files, so they are the last
    thing printed and the exit code says it."""
    lines = ([f"not written, the name was taken: {on_host(p)}" for p in taken]
             + [f"failed: {f}" for f in failed])
    if lines:
        raise click.ClickException(
            f"{len(lines)} file(s) not written:\n  " + "\n  ".join(lines))


def _say_lost_sound(video: str) -> None:
    from .probe import unreadable_sound

    # The clips are written, so a drive that drops out now must not end the run.
    with suppress(Exception):
        if lost := len(unreadable_sound(video)):
            click.echo(f"left out of the clips: {lost} sound track(s) of {on_host(video)}, in a "
                       "format ffmpeg cannot read, such as an iPhone's spatial sound")


def _say_lost_subtitles(video: str) -> None:
    from .probe import probe

    with suppress(Exception):  # as above
        if probe(video)["subtitles"]:
            click.echo(f"left out of the clips: the subtitles of {on_host(video)}; a cut without "
                       "--re-encode keeps them")


def _new_file(folder: Path, name: str) -> Path:
    """`folder/name`, refused before anything is written if the name is taken."""
    path = guard.writable(guard.output_folder(folder) / name)
    if path.exists():
        raise click.ClickException(f"not written, the name was taken: {on_host(path)}")
    return path


def _cut_dir(data_dir: Path, name: str) -> Path:
    """`<data-dir>/cuts/<name>_<time>/`, a new folder for each run; `name`
    must already be safe in a file name."""
    from datetime import datetime

    return data_dir / "cuts" / f"{name}_{datetime.now():%Y-%m-%d_%H-%M-%S}"


def _ts_or_reprompt(value: str) -> float:
    try:
        return parse_ts(value)
    except ValueError as e:
        raise click.UsageError(str(e))


def _template_names() -> list[str]:
    tdir = pkg_files("moment_miner") / "templates"
    return sorted(p.name[len("labels_"):-len(".csv")]
                  for p in tdir.iterdir() if p.name.endswith(".csv"))


@main.command(
    epilog="Available templates: " + ", ".join(_template_names()))
@click.argument("folder", type=UserPath(exists=True, file_okay=False))
@click.option("--template", "template_name", default=None,
              help="Start labels.csv from a template if it doesn't exist yet.")
@click.option("--labels", "labels_path", default=None, type=UserPath(dir_okay=False),
              help="Labels file [default: DATA_DIR/labels.csv].")
@click.pass_obj
def annotate(data_dir, folder, template_name, labels_path):
    """Interactively append ground-truth labels for videos in FOLDER.

    Labels go to DATA_DIR/labels.csv unless --labels names another file;
    the videos are only read. Watch the video in any player, then enter the
    times here.
    """
    from .evaluate import delimiter, shortest_name
    from .manifest import videos_in

    if labels_path:
        guard.output(Path(labels_path).parent)
    labels = guard.writable(Path(labels_path) if labels_path else data_dir / "labels.csv")
    if not labels.exists() or not labels.stat().st_size:
        labels.parent.mkdir(parents=True, exist_ok=True)
        if template_name:
            src = pkg_files("moment_miner") / "templates" / f"labels_{template_name}.csv"
            if not src.is_file():
                raise click.BadParameter(
                    f"unknown template {template_name!r}; available: {_template_names()}")
            guard.write_text(labels, src.read_text(encoding="utf-8"))
            click.echo(f"created {on_host(labels)} from template {template_name!r}")
        else:
            guard.write_text(labels, "query,video,start,end\n")
            click.echo(f"created empty {on_host(labels)}"
                       f" (templates available: {_template_names()})")
    # As the index holds them, and told from its other videos too.
    found = videos_in(Path(folder).resolve())
    known = Manifest(index).paths() if (index := data_dir / "manifest.db").exists() else []
    same = defaultdict(list)
    for p in {*map(str, found), *known}:
        same[Path(p).name].append(p)
    videos = [shortest_name(v, same[v.name]) for v in found]
    if not videos:
        raise click.ClickException(f"no videos found under {on_host(folder)}")
    click.echo("videos:")
    for i, v in enumerate(videos, 1):
        click.echo(f"  [{i}] {v}")
    # Append against the file's own header, not a fixed field order: a labels file may carry
    # extra columns (the parkour template has `category`) and a positional write would shift
    # every field one place.
    with labels.open(newline="", encoding="utf-8-sig") as f:
        separator = delimiter(f)
        fieldnames = next(csv.reader(f, delimiter=separator))
    added = 0
    while True:
        query = click.prompt("query (empty to finish)", default="",
                             show_default=False).strip()
        if not query:
            break
        idx = click.prompt(f"video [1-{len(videos)}]", type=click.IntRange(1, len(videos)))
        start = click.prompt("start (M:SS or seconds)", value_proc=_ts_or_reprompt)
        end = click.prompt("end   (M:SS or seconds)", value_proc=_ts_or_reprompt)
        if end <= start:
            click.echo("end must be after start — row skipped")
            continue
        with labels.open("a", newline="", encoding="utf-8") as f:
            # Not every editor ends the last line when it saves.
            if not labels.read_bytes().endswith(b"\n"):
                f.write("\n")
            csv.DictWriter(f, fieldnames, delimiter=separator).writerow(
                {"query": query, "video": videos[idx - 1],
                 "start": start, "end": end})
        added += 1
        click.echo(f"added ({added} this session)")
    click.echo(f"done — {added} label(s) appended to {on_host(labels)}")
    if added:
        named = f" --labels {on_host(labels)}" if labels_path else ""
        click.echo(f"score the index anytime:  mm eval{named}")


@main.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=7700, show_default=True)
@click.option("--backend", default="siglip", show_default=True)
@click.pass_obj
def serve(data_dir, host, port, backend):
    """Search daemon: models stay resident, queries are sub-second warm.

    GET /health, GET /search?q=...&k=10 (JSON).
    """
    from .embeddings import get_backend
    from .serve import make_server

    be = get_backend(backend)
    store = SegmentStore(data_dir, be.name)
    be.embed_text(["warmup"])
    server = make_server(be, store, host, port,
                         axes=click.get_current_context().meta.get(SEARCHED_AXES, ()))
    click.echo(f"listening on http://{'localhost' if host == '0.0.0.0' else host}:{port}"
               f" (backend {be.name}, {store.count()} segments)")
    server.serve_forever()


@main.command()
@click.option("--errors/--no-errors", "show_errors", is_flag=True,
              help="List files that failed to index or whose speech did, with the "
                   "error, and those that break off part-way, with the time from which they "
                   "cannot be read.")
@click.pass_obj
def status(data_dir, show_errors):
    """Index statistics, the caption sets in the cache and the captions on the way."""
    from .batches import Batches
    from .captions import CAPTIONS_DB, CaptionCache

    manifest = Manifest(data_dir / "manifest.db")
    stats = manifest.stats()
    if not stats:
        click.echo("no video is indexed yet: `mm index` the folder with your videos")
    for row in stats:
        click.echo(f"{row['status']:>8}: {row['n']} videos, {row['dur'] / 3600:.1f} h")
    partly = manifest.partly_unreadable()
    damage = manifest.damaged_places()
    if partly or damage:
        click.echo(f"partly unreadable: {len({r['path'] for r in [*partly, *damage]})} of the done videos")
    speechless = manifest.not_transcribed()
    if speechless:
        click.echo(f"indexed without speech: {len(speechless)} of the done videos")
    if (data_dir / CAPTIONS_DB).exists():
        cache = CaptionCache(data_dir)
        sets = dict(cache.sets())
        for name, n in sets.items():
            by = ", ".join(CaptionCache(data_dir, name).models())
            click.echo(f"captions: {n} in set {name!r} by {by}"
                       + (", read by search" if name == cache.search_set else ""))
        if sets and cache.search_set not in sets:
            click.echo(f"captions: none in set {cache.search_set!r}, read by search")
        for name in Batches(cache).sets():
            batches = Batches(CaptionCache(data_dir, name))
            command = f"`mm caption FOLDER --batch{batches.cache.option} --paid-budget-usd USD`"
            unsure = len(batches.unconfirmed())
            if n := len(batches.on_the_way()) - unsure:
                click.echo(f"captions: {n} on the way for set {name!r}: {command} fetches them")
            if unsure:
                click.echo(f"captions: {unsure} may be on the way for set {name!r}: {command} "
                           "says what to do")
        if cache.coming_set:
            click.echo(f"`mm caption-use {cache.coming_set}` has not finished: search finds "
                       "captions of two sets. Run it again if it was stopped.")
    if show_errors:
        for row in manifest.errors():
            which = f"failed with {row['backend']}: " if row["backend"] else ""
            click.echo(f"  {on_host(row['path'])}: {which}{row['error']}")
        for row in speechless:
            if row["error"]:
                click.echo(f"  {on_host(row['path'])}: indexed without speech: {row['error']}")
        for row in partly:
            click.echo(f"  {on_host(row['path'])}: cannot be read from {row['unreadable_from']:.1f} s "
                       f"({fmt_ts(row['unreadable_from'])}) on, of {row['duration']:.1f} s")
        for row in damage:
            click.echo(f"  {on_host(row['path'])}: damaged from {row['start']:.1f} s "
                       f"({fmt_ts(row['start'])}) to {row['end']:.1f} s, so search finds nothing there")


@main.command()
@click.pass_obj
def models(data_dir):
    """Show the default model of each step, what it needs, and whether it runs here.

    Loads no model, downloads nothing and spends nothing.
    """
    from .calibrate import machine_key
    from .models import MODELS, downloaded, memory_gb, missing
    from .profiles import CONFIG

    click.echo(f"this machine: {machine_key()}, {memory_gb():.1f} GB of memory")
    if os.path.lexists(data_dir / CONFIG):
        click.echo(f"below are the built-in defaults; {on_host(data_dir / CONFIG)} can name others")
    for m in MODELS:
        runs = "yes"
        if m.key:
            needs = f"hosted and paid: needs {m.key}"
        else:
            needs = (f"local: {m.ram_gb} GB of memory recommended, {m.download[2]:g} GB download"
                     + (", which is here" if downloaded(m) else ", made at the first use"))
            if m.ram_gb > memory_gb():
                runs += ", with less memory than recommended"
        lacks = missing(m)
        click.echo(f"\n{m.step}: {m.purpose}\n"
                   f"  {m.option}\n"
                   f"  {needs}\n"
                   f"  runs here: {'no, ' + '; '.join(lacks) if lacks else runs}")


@main.command("overview")
@click.argument("folder", type=UserPath(exists=True))
@click.option("-o", "--output", default=None, type=UserPath(file_okay=False),
              help="Folder for the page [default: DATA_DIR/cuts/overview_<time>/].")
@click.option("--backend", default="siglip", show_default=True)
@click.pass_obj
def show_overview(data_dir, folder, output, backend):
    """Show on one page what the indexed videos of FOLDER hold.

    For footage that nobody has watched yet, when it is not known what to
    search for. `overview.html` has up to eight pictures for each day, with the
    caption of each, or what is said when it has none. Each video of a day has
    a picture when there are no more than eight; otherwise each picture stands
    for the segments that look like it. The pictures and the days are read from
    the videos, everything else from the index. Changes nothing.
    """
    from tqdm import tqdm

    from .captions import _encode
    from .embeddings import backend_class
    from .frames import extract_stills
    from .indexer import _why
    from .overview import PICTURE_SIDE, build, days, middle, shot

    if output:
        guard.output(output)
    manifest = Manifest(data_dir / "manifest.db")
    # A copy that was deleted is known until `mm prune`; the file that is there wins.
    videos = {v["id"]: v for v in sorted(map(manifest.video, manifest.paths(folder)),
                                         key=lambda v: os.path.exists(v["path"]))}
    if not videos:
        raise click.ClickException(f"no indexed video under {on_host(folder)}: `mm index` it first")
    rows, vectors = SegmentStore(data_dir, backend_class(backend).name).pictures()
    here = [i for i, vid in enumerate(rows["video_id"].to_pylist()) if vid in videos]
    if not here:
        raise click.ClickException(f"the index holds no picture of {on_host(folder)} for --backend {backend}")
    segments = [dict(s, path=videos[s["video_id"]]["path"]) for s in rows.take(here).to_pylist()]
    page = _new_file(Path(output), "overview.html") if output else None
    unread, failed, dated = (OSError, RuntimeError, ValueError, subprocess.CalledProcessError), {}, {}
    for vid in tqdm({s["video_id"] for s in segments}, desc="reading when each video was filmed",
                    unit="video", delay=3):
        try:
            os.stat(videos[vid]["path"])
            if manifest.is_another_file(videos[vid]):
                raise RuntimeError("changed since it was indexed, `mm index` its folder first")
            dated[vid] = dict(videos[vid], shot=shot(videos[vid]))
        except unread as e:
            failed[videos[vid]["path"]] = e

    def end():
        if left := len(videos) - len({s["video_id"] for s in segments}):
            click.echo(f"{left} video(s) left out: the index holds no picture of them for --backend "
                       f"{backend}; `mm status --errors` lists those that could not be indexed")
        if failed:
            raise click.ClickException("\n  ".join([f"{len(failed)} video(s) could not be read:",
                                                    *(f"{on_host(p)}: {_why(e, p)}" for p, e in failed.items())]))

    if not dated:
        end()
    page = page or _new_file(_cut_dir(data_dir, "overview"), "overview.html")
    kept = [i for i, s in enumerate(segments) if s["video_id"] in dated]
    found = days([segments[i] for i in kept], vectors[here][kept], dated)
    for segment in (s for day in found for s, _ in day["scenes"]):
        segment["speech"] = manifest.transcript_between(segment["video_id"], segment["t0"], segment["t1"])
    bar = tqdm(total=sum(len(day["scenes"]) for day in found), desc="reading the pictures",
               unit="picture", delay=3)

    def picture(segment):
        path = segment["path"]
        bar.update()
        try:
            stills = extract_stills(path, [middle(segment)], PICTURE_SIDE, manifest.rotation(path))
        except unread as e:
            failed[path] = e
            return None
        return _encode(stills[0]) if stills else None

    with bar:
        text = build(Path(folder).resolve().name, found, picture)
    guard.write_text(page, text, new=True)
    click.echo(f"{len(dated)} video(s) of {len(found)} day(s): wrote {on_host(page)} "
               f"({page.stat().st_size / 1e6:.1f} MB)")
    end()


@main.command("rotate-suggest")
@click.argument("folder", type=UserPath(exists=True))
@click.option("-o", "--output", default=None, type=UserPath(file_okay=False),
              help="Folder for the list and its pictures [default: DATA_DIR/cuts/rotate_<time>/].")
@click.option("--backend", default="siglip", show_default=True)
@click.pass_obj
def rotate_suggest(data_dir, folder, output, backend):
    """List the videos that seem to lie on their side.

    Looks at three stills of each indexed video under FOLDER, or of one video,
    and writes `rotate.csv` with a picture for each video in it. A model
    suggests them, and about one in three is wrong: look at the pictures, delete
    the wrong lines, then give the list to `mm rotate`. Changes nothing.
    """
    from .embeddings import get_backend
    from .probe import probe
    from .rotate import COLUMNS, save_picture, suggest

    if output:
        guard.output(output)
    manifest = Manifest(data_dir / "manifest.db")
    videos = manifest.paths(folder)
    if not videos:
        raise click.ClickException(f"no indexed video under {on_host(folder)}: `mm index` it first")
    out = Path(output) if output else _cut_dir(data_dir, "rotate")
    page = out / "rotate.csv"
    if page.exists():
        raise click.ClickException(f"not written, the name was taken: {on_host(page)}")
    be, rows, pictures, failed, begun = get_backend(backend), [], 0, [], False
    for i, path in enumerate(videos, 1):
        try:
            if manifest.rotation(path) is not None:
                continue
            by, stills = suggest(path, be)
            if not by:
                continue
            pictures += 1
            while (out / (name := f"{pictures:03d}.jpg")).exists():
                pictures += 1
            own = probe(path)["rotation"]
            picture = _new_file(out, name)
            if not begun:  # before the first picture, so that a second run into this folder replaces none
                guard.write_csv(page, COLUMNS, [], new=True)
                begun = True
                # An empty one would stand in the way of the next try.
                click.get_current_context().call_on_close(lambda: rows or page.unlink())
            save_picture(stills, by, picture)
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as e:
            failed.append(f"{on_host(path)}: {e}")
            continue
        rows.append(dict(zip(COLUMNS, (name, on_host(path), by, own))))
        guard.write_csv(page, COLUMNS, rows)  # each time, because looking at many videos takes hours
        click.echo(f"[{i}/{len(videos)}] {on_host(path)}: {by}")
    if rows:
        click.echo(f"{len(rows)} of {len(videos)} video(s) seem to lie on their side: {on_host(page)}\n"
                   "next: look at the pictures beside the list (above as the file shows it, below "
                   "as it would be turned), delete the lines that are wrong, then "
                   "`mm rotate` the list")
    else:
        click.echo(f"none of {len(videos)} video(s) seems to lie on its side")
    if failed:
        raise click.ClickException("\n  ".join([f"{len(failed)} video(s) could not be read:", *failed]))


def _typed(name: str) -> bool:
    """Whether an option was typed, and does not come from a profile or
    config.yaml, which say how to do a thing whenever it is done."""
    return (click.get_current_context().get_parameter_source(name)
            is click.core.ParameterSource.COMMANDLINE)


@main.command()
@click.argument("target", metavar="LIST|VIDEO", type=UserPath(exists=True, dir_okay=False))
@click.option("--by", type=click.Choice(["0", "90", "180", "270"]),
              help="For one VIDEO: how many degrees clockwise to turn it from how other "
                   "players show it. 0 takes back what was set.")
@click.pass_obj
def rotate(data_dir, target, by):
    """Turn videos that lie on their side, without changing their files.

    Takes the list that `mm rotate-suggest` wrote, or one video and --by. How far
    a video is turned is kept in the data folder; the index, captions, pictures
    and clips then use it upright. It is forgotten once the file itself says
    something else than it did.
    """
    from .rotate import read_list

    is_list = Path(target).suffix.lower() == ".csv"
    if is_list and by:
        raise click.UsageError("a list says itself how far each video is turned; leave out --by")
    if not is_list and not by:
        raise click.UsageError("one video needs --by")
    try:
        videos = read_list(target) if is_list else [(target, int(by), None)]
    except (OSError, ValueError) as e:
        raise click.ClickException(f"{on_host(target)}: {e}") from e
    _alone(data_dir, "index")
    manifest = Manifest(data_dir / "manifest.db")
    again, failed = 0, []
    try:
        guard.check_database(manifest.conn)
        for path, degrees, said in videos:
            try:
                again += manifest.set_rotation(path, degrees, said)
            except (OSError, RuntimeError, ValueError) as e:
                failed.append(f"{on_host(path)}: {e}")
                continue
            click.echo(f"{on_host(path)}: " + (f"turned by {degrees}" if degrees
                                               else "shown as its file says"))
    except sqlite3.Error as e:
        raise click.ClickException(str(e)) from e
    if again:
        click.echo(f"next: `mm index` reads {again} video(s) again, for search; captions are kept")
    if failed:
        raise click.ClickException("\n  ".join([f"{len(failed)} video(s) not turned:", *failed]))


@main.command()
@click.argument("folder", required=False, type=UserPath(file_okay=False))
@click.option("--yes/--no-yes", is_flag=True, help="Remove them without asking.")
@click.pass_obj
def prune(data_dir, folder, yes):
    """Remove indexed videos whose file is gone, after asking.

    For what `mm index` keeps on purpose: a folder whose videos are all
    missing at once, which is also what an unplugged drive looks like, and
    folders never indexed again. Their rows go for every model; their
    captions stay in the cache. FOLDER limits it to the videos under it.
    Indexes nothing and deletes no file.
    """
    _alone(data_dir, "index")
    manifest = Manifest(data_dir / "manifest.db")
    known = manifest.paths(folder)
    missing = [p for p in known if _is_gone(p)]
    if not missing:
        click.echo(f"nothing to prune: all {len(known)} indexed video(s) are on disk")
        return
    for path in missing:
        click.echo(f"missing: {on_host(path)}")
    if len(missing) == len(known):
        click.echo("every indexed video" + (f" under {on_host(folder)}" if folder else "")
                   + " is missing: an unplugged drive or a different mount looks the same")
    if not yes:
        click.confirm(f"Remove these {len(missing)} of {len(known)} video(s) from the index?",
                      abort=True)
    _drop_videos(manifest, data_dir, missing)
    click.echo(f"removed: {len(missing)} video(s); their captions stay in the cache")


@main.command(
    epilog="Rankers: " + ", ".join(_ranker_names()))
@click.argument("prompts", type=UserPath(exists=True, dir_okay=False))
@click.option("--captions", "caption_set", default=None,
              help="A caption set from the cache (`mm status` lists them). "
                   "Defaults to the captions of the segments in the index.")
@click.option("--axis", default="caption", show_default=True,
              help="Which axis each prompt is scored against, such as action; "
                   "caption is all of them.")
@click.option("--ranker", default="mock", show_default=True,
              help="How to score. See the list below.")
@click.option("--paid-budget-usd", type=float, default=None,
              help="Stop sending requests once this run has spent this much, in "
                   "USD; the last one can pass it. Without it nothing is bought.")
@click.option("-k", default=5, show_default=True, type=click.IntRange(min=1),
              help="Hits shown per prompt.")
@click.option("--backend", default="siglip", show_default=True,
              help="Which index to read segments and video names from.")
@_yes_option
@click.pass_obj
def probe(data_dir, prompts, caption_set, axis, ranker, paid_budget_usd, k, backend, yes):
    """Run a file of free-form prompts against a caption set.

    `mm eval` scores the label set, which has ground truth and twelve rows.
    This answers the other question — whether the words you would actually
    type find the moment — and it has no ground truth, so it prints hits to
    read rather than a number to quote.

    Spends only with `--ranker jev`: one request per prompt and segment.
    """
    from .captions import CaptionCache
    from .rankers import get_ranker

    cache = CaptionCache(data_dir, caption_set)
    if axis not in ("caption", *cache.axes.defined):
        raise click.BadParameter(f"{axis!r} is none of caption, {', '.join(cache.axes.defined)}",
                                 param_hint="--axis")
    try:
        segments = SegmentStore(data_dir, backend).segments()
    except Exception:
        if not caption_set:
            raise
        segments = []
    if caption_set:
        rows = cache.rows()
    else:
        rows = [{"id": s["id"], "t0": s["t0"], "t1": s["t1"], **axes,
                 "caption": cache.axes.joined(axes)}
                for s, axes in cache.searched(segments)]
    if not rows:
        raise click.ClickException(
            f"no captions in set {caption_set!r}; `mm status` lists the sets" if caption_set
            else f"no captions for the segments in the index — run `mm caption{cache.option}` "
                 "first, or pass --captions")
    # A segment id is a hash, which answers nothing on its own. The index
    # knows which file it came from, so a hit names a video you can open.
    names = {s["id"]: Path(s["path"]).name for s in segments}
    try:
        r = get_ranker(ranker, paid_budget_usd=paid_budget_usd)
    except ValueError as e:
        raise click.UsageError(str(e)) from e
    queries = [q.strip() for q in open(prompts, encoding="utf-8")
               if q.strip() and not q.startswith("#")]
    # Jev's answers are free and it gets no stills: a request counts as one.
    paid = _PaidRun(data_dir, r, lambda _: "jev requests", paid_budget_usd, yes,
                    lambda _: (r.PRICE, 0)) if ranker == "jev" else None
    try:
        r.preflight()
        n = len(queries) * sum(bool(row.get(axis)) for row in rows)
        if paid and n:
            paid.confirm(f"{n} requests to Jev", [1] * n)
        for q in queries:
            click.echo(f"\n{q}")
            for hit in r.top(q, rows, k=k, axis=axis):
                where = names.get(hit["id"], hit["id"].split(":")[0])
                click.echo(f"  {hit['score']:.3f}  {where} "
                           f"{fmt_ts(float(hit['t0']))} - {fmt_ts(float(hit['t1']))}  "
                           f"{hit.get(axis, '')}")
    except click.Abort:
        raise
    except (RuntimeError, OSError) as e:
        # No key, no leave to spend, a spent budget or a request that failed.
        raise click.ClickException(str(e)) from e
    finally:
        if r.spent_usd:
            # A request costs about a thousandth of a cent.
            click.echo(f"\nspent: ${r.spent_usd:.6f}")
            paid.sent = [1] * r.requests
            paid.record()


def _score_video(path: str, query_vec, backend, fps: float, rotation: int | None = None):
    import numpy as np

    from .frames import frame_batches
    from .locate import heatmap

    chunks, stamps = [], []
    for frames, ts in frame_batches(path, fps, rotation=rotation):
        chunks.append(heatmap(backend.embed_frames(frames), query_vec))
        stamps.append(ts)
    if not chunks:
        return np.array([]), np.array([])
    return np.concatenate(chunks), np.concatenate(stamps)


@main.command()
@click.option("-q", "--query", help="One query to locate.")
@click.option("-v", "--video", type=UserPath(exists=True, dir_okay=False),
              help="One video to search inside.")
@click.option("--labels", type=UserPath(exists=True, dir_okay=False),
              help="CSV of query,video,start,end — locate every row and shade the label.")
@click.option("--videos", type=UserPath(exists=True, file_okay=False),
              help="Where the videos named by --labels live.")
@click.option("--fps", default=5.0, show_default=True,
              type=click.FloatRange(min=0, min_open=True), callback=_finite,
              help="Frames scored per second. The resolution knob, set per query.")
@click.option("--locator", "locator_name", default="maxsub", show_default=True,
              type=click.Choice(sorted(LOCATORS)))
@click.option("--duration", type=click.FloatRange(min=0, min_open=True), callback=_finite,
              help="Region length in seconds. Required by --locator window, refused by maxsub.")
@click.option("-k", "top_k", default=1, show_default=True, type=click.IntRange(min=1),
              help="Regions per video.")
@click.option("--backend", default="siglip", show_default=True)
@click.option("-o", "--output", type=UserPath(file_okay=False),
              help="Also write locate.html, a page of the score curves, into this folder.")
@click.pass_obj
def locate(data_dir, query, video, labels, videos, fps, locator_name, duration, top_k, backend, output):
    """Score a video frame by frame against a query and pick the region to cut.

    The index ranks whole segments; this says where inside one the action is.
    """
    from .embeddings import get_backend
    from .evaluate import file_names, load_labels, names
    from .locate import build_locator
    from .manifest import is_hidden

    if labels:
        if not videos:
            raise click.UsageError("--labels needs --videos")
        try:
            rows = load_labels(labels, timed=False)
        except ValueError as e:
            raise click.ClickException(str(e)) from None
    elif query and video:
        rows = [{"query": query, "video": video, "t0": None, "t1": None}]
    else:
        raise click.UsageError("give --query and --video, or --labels and --videos")

    page = None
    if output:
        guard.output(output)
        page = _new_file(Path(output), "locate.html")
    be = get_backend(backend)
    loc = build_locator(locator_name, duration=duration, top_k=top_k)
    root = Path(videos).resolve() if videos else None
    known = Manifest(index) if (index := data_dir / "manifest.db").exists() else None
    panels = []
    for r in rows:
        found = [r["video"]] if root is None else sorted(
            str(p) for name in file_names(r["video"]) for p in root.rglob(glob.escape(name))
            if names(r["video"], p) and not any(map(is_hidden, p.relative_to(root).parts)))
        if len(found) != 1:
            why = (f"the name of {len(found)} videos there, name the folder too" if found
                   else f"not found under {on_host(videos)}")
            click.echo(f"  skipped {r['video']}: {why}")
            continue
        path = found[0]
        qv = be.embed_text([r["query"]])[0]
        try:
            scores, times = _score_video(path, qv, be, fps, known and known.rotation(path))
        except (ffbin.FFmpegTimeout, ffbin.FFmpegKilled) as e:
            raise click.ClickException(f"{on_host(path)}: {e}") from e
        if scores.size == 0:
            click.echo(f"  skipped {r['video']}: no frames decoded")
            continue
        regions = loc.locate(scores, times)
        click.echo(f"{r['query']}  [{Path(path).name}]")
        for g in regions:
            click.echo(f"  {fmt_ts(g.t0)} - {fmt_ts(g.t1)}"
                       f"  ({g.t1 - g.t0:.1f}s, peak {g.peak:.4f})")
        panels.append({
            "query": r["query"], "video": Path(path).name,
            "times": [round(float(t), 3) for t in times],
            "scores": [round(float(s), 5) for s in scores],
            "regions": [{"t0": g.t0, "t1": g.t1, "peak": g.peak} for g in regions],
            "label": None if r["t0"] is None else [r["t0"], r["t1"]],
        })

    if page:
        template = (pkg_files("moment_miner") / "templates" / "locate.html").read_text(encoding="utf-8")
        guard.write_text(page, template.replace(
            "__PANELS__", jsonlib.dumps(panels)).replace(
            "__META__", jsonlib.dumps({"fps": fps, "locator": locator_name,
                                       "duration": duration, "backend": be.name})), new=True)
        click.echo(f"wrote {on_host(page)} ({len(panels)} panel(s))")


# The commands that rank moments: a profile named there also adds the axes its
# caption prompt asks to what the words are matched in.
SEARCHES = ("search", "eval", "serve")
# A command that does the work of others takes their sections too, its own last.
SECTIONS = {"process": ("index", "caption")}
SEARCHED_AXES = "moment_miner.searched_axes"


def _profile(ctx, param, value):
    """Make the sections for this command, in the data folder's config.yaml and
    then in the profile, the defaults of its options.

    Eager, so it runs before the other options are read: the value written
    there then fills any option the command line leaves out.
    """
    from .axes import DEFAULT_PROMPT, Axes
    from .profiles import CONFIG, all_profile_names, load_config, load_profile

    try:
        config = load_config(ctx.obj)
        defaults = _defaults(ctx, config)
    except (ValueError, OSError) as e:
        raise click.ClickException(f"{on_host(ctx.obj / CONFIG)}: {e}") from e
    if value is None and not config:
        return None
    # Only a search needs the axes, and they are read from the profile's
    # caption prompt: a prompt file out of reach must not stop `mm status`.
    profile_axes = (Axes(ctx.obj).profile_axes if ctx.info_name in SEARCHES
                    else lambda prompt: ())
    def prompt_of(sections):
        return sections.get("caption", {}).get("caption-prompt", DEFAULT_PROMPT)

    try:
        config_axes = profile_axes(prompt_of(config))
    except (ValueError, OSError) as e:
        # Nobody named the file for this run, so the search goes on.
        click.echo(f"captions are searched without the parts that {CONFIG} adds: {e}", err=True)
        config_axes = ()
    names = (all_profile_names(ctx.obj) if value == "all"
             else [n for n in (value or "").split(",") if n])
    try:
        # Two profiles' defaults can disagree, so several profiles, or `all`,
        # add their axes to the search and set no option.
        one = value != "all" and len(names) == 1
        if value is not None and not one and ctx.info_name not in SEARCHES:
            raise ValueError(f"`mm {ctx.info_name}` takes one profile; only "
                             f"{', '.join(SEARCHES)} take several, or `all`")
        profiles = [load_profile(name, ctx.obj) for name in names]
        own = [_defaults(ctx, p) for p in profiles]
        if one:
            # A profile that protects more videos must not give the others free.
            protect = [*(defaults.get("protect") or ()), *(own[0].get("protect") or ())]
            defaults.update(own[0], **({"protect": protect} if protect else {}))
        axes = [axis for p in profiles for axis in profile_axes(prompt_of(p))]
    except (ValueError, OSError) as e:
        raise click.BadParameter(str(e), ctx, param) from e
    if ctx.info_name in SECTIONS and defaults.get("only_marked"):
        raise click.UsageError(
            f"`mm {ctx.info_name}` captions every segment, but `only-marked: true` is set in the "
            f"profile or in {CONFIG}: run `mm index`, `mm mark` and `mm caption` instead")
    ctx.default_map = defaults
    ctx.meta[SEARCHED_AXES] = tuple(dict.fromkeys([*config_axes, *axes]))
    return value


def _defaults(ctx, written: dict[str, dict]) -> dict:
    """What a profile or config.yaml sets for this command, its parameter names -> values."""
    from .profiles import ALL

    sections = {cmd: _profile_section(ctx, cmd, keys) for cmd, keys in written.items() if cmd != ALL}
    everywhere = written.get(ALL, {})
    if everywhere.keys() - {"backend"}:
        raise ValueError(f"section {ALL!r} takes only backend: another option can mean something "
                         "else in another command, so it goes under each command's own name")
    _check_filled(ALL, everywhere)
    defaults = (_profile_section(ctx, ctx.info_name, everywhere)
                if "backend" in _option_names(ctx.command.params) else {})
    # Where two of them differ, the first counts, and the model is always that of the
    # index: captions go into the one that this command makes.
    for cmd in reversed(SECTIONS.get(ctx.info_name, ())):
        # A yes to one of them is none to all that this one does.
        defaults.update({k: v for k, v in sections.get(cmd, {}).items()
                         if k != "yes" and (cmd, k) != ("caption", "backend")})
    return {**defaults, **sections.get(ctx.info_name, {})}


def _option_names(params) -> dict[str, str]:
    """A command's long option names, as a profile writes them -> parameter names.
    The examples of a search and `--static` are what one search looks for, no setting."""
    return {max(p.opts, key=len).lstrip("-"): p.name for p in params
            if isinstance(p, click.Option)
            and not {"--profile", "--help", "--example", "--static"} & set(p.opts)}


def _check_filled(section: str, keys: dict) -> None:
    """An empty `asr:` would turn speech off, and an empty `k:` end in a traceback."""
    empty = sorted(str(k) for k, v in keys.items() if v is None or isinstance(v, list) and None in v)
    if empty:
        raise ValueError(f"section {section!r}: {', '.join(empty)} has no value; write one, or "
                         "take the line out")


def _profile_section(ctx, command: str, keys: dict) -> dict:
    cmd = main.commands.get(command)
    if cmd is None or command == "help":
        raise ValueError(f"section {command!r} is not a command; sections are all, "
                         + ", ".join(n for n in sorted(main.commands) if n != "help"))
    params = cmd.get_params(ctx)
    names = _option_names(params)
    # YAML reads a bare `yes` as true.
    keys = {"yes" if k is True else str(k): v for k, v in keys.items()}
    unknown = sorted(set(keys) - set(names))
    if unknown:
        raise ValueError(f"section {command!r} has no option {', '.join(unknown)}; "
                         f"its options are {', '.join(sorted(names))}")
    options = {p.name: p for p in params}
    lists = sorted(k for k, v in keys.items() if isinstance(v, (list, dict)) and not
                   options[names[k]].multiple)
    if lists:
        # click would turn the list into its Python text.
        raise ValueError(f"section {command!r}: {', '.join(lists)} takes one value, "
                         "not a list")
    many = {p.name for p in params if p.multiple}
    # A list of which every line is commented out sets nothing.
    keys = {k: v for k, v in keys.items() if v is not None or names[k] not in many}
    _check_filled(command, keys)
    for k, v in keys.items():
        for x in v if isinstance(v, list) else [v]:
            # YAML reads 2024_05 as the number 202405, so the text is lost here.
            if (names[k] in many or k == "caption-set") and not isinstance(x, str):
                raise ValueError(f"section {command!r}: {k} holds {x!r}, which is no "
                                 "text; put the value in quotes")
            # A path can be out of reach today, and another one be typed.
            if not isinstance(kind := options[names[k]].type, click.Path):
                try:
                    kind.convert(str(x), options[names[k]], ctx)  # as if it were typed
                except click.BadParameter as e:
                    raise ValueError(f"section {command!r}: {k}: {e.message}") from e
    # One value for a repeatable option: click would take a string's letters.
    return {names[k]: [v] if names[k] in many and isinstance(v, str) else v
            for k, v in keys.items()}


for _name, _cmd in main.commands.items():
    if _name != "help":
        _cmd.params.append(click.Option(
            ["--profile"], is_eager=True, expose_value=False, callback=_profile,
            help="Take this command's defaults from a profile: a name looked up "
                 "in DATA_DIR/profiles/, then among the shipped ones, or a .yaml "
                 "path. Options typed here still win."
                 + (" The words are then also matched in the axes that profile's "
                    "caption prompt adds, such as parkour's move names; several "
                    "profiles separated by commas, or `all`, add each one's. "
                    "Without it only the axes every video has are searched."
                    if _name in SEARCHES else "")))


if __name__ == "__main__":
    main()

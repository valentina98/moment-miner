"""What to keep of the indexed videos, from what `mm mark` found: a LosslessCut
project without the parts in which nothing is going on, or with only the best
part, and a list of the videos that could go. It asks no model and deletes
nothing. Whatever it cannot be sure about keeps a video off the list."""
import functools
import io
import math
import os
import re
import subprocess
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import suppress
from datetime import datetime
from pathlib import Path

import numpy as np

from . import ffbin
from .evaluate import file_names
from .export import FRAME_S, NameTaken, merge_spans, project_file, read_project, write_project
from .ffbin import ffmpeg_exe
from .frames import extract_stills
from .guard import output_folder, writable, write_text
from .hostpaths import gitignore, in_container, on_host
from .manifest import VIDEO_EXTS, Manifest, checksum
from .marks import TAIL_MIN_S, MarkStore, best_part, worth_keeping
from .probe import frames_around, last_frame_end, picture_end, probe
from .timefmt import fmt_ts

STILL_SIDE = 480

Spans = list[tuple[float, float]]


def length(parts: Iterable[tuple[float, float]]) -> float:
    return sum(b - a for a, b in parts)


def lacks(parts: Spans, wanted: Iterable[tuple[float, float]]) -> bool:
    """Whether some of the `wanted` seconds are in none of the `parts`."""
    return any(not any(a >= start - FRAME_S and b <= end + FRAME_S for start, end in parts)
               for a, b in merge_spans(wanted))


def fault_of(file: str, expected: float, n_parts: int, held: float = 0.0) -> str | None:
    """What is wrong with a file that may replace its original, None when it
    is whole: as long as its parts together, and every frame decodes. Its last
    picture can stay for up to `held` seconds more."""
    if not os.path.isfile(file):
        return "is not found there; with `make`, OUT has to name its folder"
    try:
        info = probe(file)
    except Exception as e:
        return f"cannot be opened ({e})"
    frame = 1 / info["fps"] if info["fps"] else 0
    allowed = n_parts * max(FRAME_S, frame)
    with tempfile.TemporaryDirectory() as d:
        # ffmpeg reports how far it is into a file, which also shows a hang.
        # The file's own time base, because in a coarser one two frames of a
        # phone video can share a time, which ffmpeg calls an error.
        progress = Path(d) / "progress"
        try:
            result = ffbin.run_while_growing(
                [ffmpeg_exe(), "-v", "error", "-xerror", "-i", file, "-map", "0:V:0",
                 "-map", "0:a?", "-enc_time_base", "demux", "-progress", str(progress),
                 "-f", "null", "-"],
                progress, encoding=ffbin.ENCODING)
        except (ffbin.FFmpegTimeout, ffbin.FFmpegKilled) as e:
            return f"does not play to its end ({e})"
        reached = [int(line.partition("=")[2]) / 1e6 for line in progress.read_text().splitlines()
                   if line.startswith("out_time_us=") and line[12:].isdigit()]
    # -xerror lets some damaged frames pass, which are then only reported.
    if result.returncode != 0 or result.stderr.strip():
        return f"does not play without errors ({result.stderr.strip()[:200]})"
    # This is when the last frame starts.
    if not reached or reached[-1] < expected - allowed - frame:
        return f"plays only to {reached[-1] if reached else 0:.2f} s of {expected:.2f} s"
    # What was reached can be sound. The length in the file's header is no
    # measure of the picture: that of a cut can be two frames short.
    try:
        # From the start when the last second gives no frame: in a TS file ffprobe
        # can land after the last keyframe, from which nothing decodes.
        ends = (last_frame_end(file, max(0.0, start), expected + held + allowed + 1,
                               info["start_time"])
                for start in (expected - allowed - 1, 0.0))
        end = next((e for e in ends if e is not None), None)
    except RuntimeError as e:
        return f"cannot be read to its end ({e})"
    # Some files do not say how long their last frame is shown.
    if end is None or not -allowed - frame <= end - expected <= held + allowed:
        return f"does not end after the {expected:.1f} s of its parts"
    return None


def _named_after(video: Path, name: str) -> bool:
    """Whether a file has a cut's or a project's name for this video, with or
    without the rank `mm cut` can put in front. A project has no spaces in it."""
    stems = (video.stem + "-", video.stem.replace(" ", "_") + "-")
    return any(n.startswith(stems) for n in (name, re.sub(r"^\d+_", "", name)))


def _read(project: Path) -> tuple[set[str], Spans] | None:
    """The names that a project's video can have (see `file_names`) and its spans, None
    for a project that cannot be read, such as a link that leads nowhere."""
    try:
        return _read_once(project, project.stat().st_mtime_ns)
    except OSError:
        return None


# A folder's projects are read for each video in it.
@functools.lru_cache(maxsize=None)
def _read_once(project: Path, mtime_ns: int) -> tuple[set[str], Spans] | None:
    try:
        of, segments = read_project(project)
    except Exception:
        return None
    return file_names(of), [(a, math.inf if b is None else b) for a, b, _ in segments]


def _projects_in(folder: Path) -> list[Path]:
    """The LosslessCut projects in a folder, none in one that is not found. One that
    cannot be read raises, where a glob would find nothing."""
    try:
        return sorted(folder / name for name in os.listdir(folder) if name.lower().endswith(".llc"))
    except (FileNotFoundError, NotADirectoryError):
        return []


def _of(video: Path, projects: Iterable[Path]) -> Iterator[tuple[Path, Spans | None]]:
    """Those of the LosslessCut `projects` that are about a video, by what they say or,
    where one cannot be read, by its name."""
    for f in projects:
        found = _read(f)
        if found and video.name in found[0]:
            yield f, found[1]
        elif not found and (f.stem in (video.name, video.stem) or _named_after(video, f.name)):
            yield f, None


def cut_by_hand(path: str, itself: set[str], exported: Iterable[str], projects: Iterable[Path]) -> bool:
    """Whether there is a cut of a video, or a LosslessCut project of it lies
    beside it or is one of `projects`. The files `itself` hold the whole video,
    whatever their names look like."""
    video = Path(path)
    cuts = [*(Path(e).name for e in exported),
            *(f.name for f in video.parent.iterdir()
              if f.suffix.lower() in VIDEO_EXTS and str(f) not in itself)]
    return (any(_named_after(video, name) for name in cuts)
            or any(True for _ in _of(video, (*_projects_in(video.parent), *projects))))


def _known_as(manifest: Manifest, path: str, video_id: str) -> tuple[list[str], list[Path]]:
    """`path` first, then every name the video has or had, in every folder it is or
    was in: a project can stay in the old one, or move along under the old name.
    And the folders that are not found: renamed, deleted or on a drive that is away,
    which nobody can tell apart here. One that cannot be read raises."""
    known, folders, gone = [Path(p) for p in (path, *manifest.all_paths(video_id))], [], []
    for folder in dict.fromkeys(p.parent for p in known):
        try:
            os.listdir(folder)
            folders.append(folder)
        except (FileNotFoundError, NotADirectoryError):
            gone.append(folder)
    return [str(f / name) for f in folders for name in dict.fromkeys(p.name for p in known)], gone


def _two_pictures(path: str) -> str | None:
    """Why no one can say what a video shows: a second picture that nothing looks at."""
    try:
        tracks = probe(path)["picture_tracks"]
    except (RuntimeError, ValueError) as e:
        return f"cannot be opened ({e})"
    return (f"it has {tracks} picture tracks, and only the first was looked at and cut"
            if tracks > 1 else None)


class Protected:
    """The videos under `folder` that .gitignore-style patterns name, by their
    path in it or by their whole path on the host."""

    def __init__(self, patterns: Iterable[str], folder: str | Path):
        folder = Path(folder)
        folder = folder.parent if folder.is_file() else folder
        self._folder = folder.resolve()
        # A folder typed through a link: its videos are stored under the real path.
        self._typed = on_host(os.path.abspath(folder))
        # "./family/" is no .gitignore syntax and matches nothing.
        patterns = [p.removeprefix("./") for p in patterns]
        if home := [p for p in patterns if p.startswith("~")]:
            raise ValueError(f"--protect {home[0]}: write the whole path instead of ~, which means "
                             "another folder inside the container")
        self._all = gitignore(patterns)
        self._each = {p: gitignore([p]) for p in patterns}
        self.count = dict.fromkeys(patterns, 0)

    def __contains__(self, path: str) -> bool:
        inside = os.path.relpath(path, self._folder)
        names = (inside, on_host(path).lstrip("/"), os.path.join(self._typed, inside).lstrip("/"))
        for pattern, spec in self._each.items():
            self.count[pattern] += any(map(spec.match_file, names))
        return any(map(self._all.match_file, names))

    def __str__(self) -> str:
        return ", ".join(f"{p} ({n} video(s))" for p, n in self.count.items())


def _why_not_judged(video, marks: MarkStore) -> str | None:
    path = video["path"]
    if video["status"] == "error":
        return f"could not be indexed ({video['error']})"
    if not os.path.isfile(path):
        return "its file is gone; if it was renamed or moved, `mm index` its folder first"
    st = os.stat(path)
    if video["status"] != "done" or (st.st_size, st.st_mtime) != (video["size"], video["mtime"]):
        return "changed since it was indexed, `mm index` its folder first"
    if marks.of(video["id"]) is None:
        return "not marked, `mm mark` it first"
    def judged_to(end):
        return marks.get({"video_id": video["id"], "t0": 0.0, "t1": end}) is not None

    if video["unreadable_from"] is None:
        if judged_to(video["duration"]):
            return None
        # Only pictures are judged, and the sound can go on without one. The end that the
        # file names can lie before its last picture, so the pictures are looked up too.
        with suppress(RuntimeError, ValueError, subprocess.CalledProcessError):
            source, judged = probe(path), marks.of(video["id"]).judged
            before, after = frames_around(path, judged + TAIL_MIN_S, judged, source["start_time"])
            if judged_to(picture_end(source)) and before is not None and after is None:
                return None
    return "cannot be read to its end, so the rest was never looked at"


def _outdated(row: dict, video, known_as: list[str], parts: Spans, labels: Spans,
              projects: Iterable[Path], best: Iterable[str]) -> str | None:
    """Why a shorter version does not hold all that is worth keeping: the user
    or `mm mark` has found something that is not in it. `known_as`: see `_known_as`;
    `projects`: those that can be about the video, beside the ones in its folder."""
    if lacks(row["found"], parts):
        return ("lacks some of what this run keeps, because it is from before the last `mm mark`; "
                "move it and its project away and run this again")
    # One, because a part that the user split is in two clips.
    held = merge_spans(p for f in row["files"] for p in f["parts"])
    if lacks(held, labels):
        return "lacks a moment that you labelled"
    found = dict(f for p in map(Path, known_as)
                 for f in _of(p, (*_projects_in(p.parent), *projects)))
    for host in (row["project"], *best):
        f = Path(in_container(host))
        try:
            if f.name in os.listdir(f.parent):
                found[f] = (_read(f) or (None, None))[1]
        except (FileNotFoundError, NotADirectoryError):
            return (f"cannot be compared with {host}, whose folder is not found; with `make`, "
                    "use one OUT for `make best`, `make shorten` and `make cut`")
        except OSError as e:
            return f"cannot be compared with {host}, whose folder cannot be read ({e.strerror})"
    for f, spans in found.items():
        if spans is None:
            return f"cannot be compared with {on_host(f)}, which cannot be read"
        if lacks(held, [(a, min(b, video["duration"])) for a, b in spans]):
            return f"lacks parts that {on_host(f)} has"
    return None


def _fault(manifest: Manifest, path: str, row: dict, log) -> str | None:
    """`fault_of` the files of a shorter version, each decoded once: again only
    when it has changed."""
    for f in row["files"]:
        if fault := _file_fault(manifest, path, f, log):
            return f"has {f['file']}, which {fault}"
    return None


def _file_fault(manifest: Manifest, path: str, row: dict, log) -> str | None:
    file, state = in_container(row["file"]), None
    try:
        original, turned = probe(path), manifest.rotation(path)
    except Exception as e:
        return f"cannot be compared with its original, which cannot be read ({e})"
    turned = original["rotation"] if turned is None else turned
    if os.path.isfile(file):
        st = os.stat(file)
        # With the turn, because clips from before the video was turned lie on their side.
        state = f"{st.st_size} {st.st_mtime_ns} {turned}"
        if row["checked"] == state:
            return None
        log(f"checking {row['file']} from start to end")
        try:
            if checksum(file) != row["checksum"]:
                return "is not the file that `mm cut` wrote, or was damaged since"
        except OSError as e:
            return f"cannot be read ({e})"
    # Sound can go on after the last picture, which some cuts hold until the
    # sound ends and others do not.
    expected, whole = (length((min(a, ends), min(b, ends)) for a, b in row["parts"]) for ends in
                       (original["video_duration"] or math.inf, original["duration"] or math.inf))
    if fault := fault_of(file, expected, len(row["parts"]), max(0.0, whole - expected)):
        return fault
    clip = probe(file)
    if original["has_audio"] and not clip["has_audio"]:
        return "has no sound, and its original has"
    if clip["rotation"] != turned:
        return ("was cut before the video was turned; move the clips of that project away and "
                "cut it again")
    manifest.shorter_checked(row["project"], row["file"], state)
    return None


def _project_of(manifest: Manifest, video, out_dir: str | Path, name: str) -> Path:
    """Numbered past the names that earlier runs gave other videos, and those of
    projects that are gone: what was cut from them stays known."""
    gone = {r["project"] for r in manifest.shorter_versions(video["id"])
            if r["files"] and not os.path.isfile(in_container(r["project"]))}
    return project_file(out_dir, name, lambda p: on_host(p) in gone
                        or manifest.written_for(p) not in (None, video["id"]))


def shorten(manifest: Manifest, marks: MarkStore, folder: str | Path, out_dir: str | Path,
            labelled: dict[str, Spans] | None = None, protect: Iterable[str] = (),
            log=print) -> dict:
    """Write `<video>-short.llc` for each indexed video under `folder` that has a
    part in which nothing is going on, and `free-space_<time>.txt` with the
    videos that could go, if there are any. `labelled` holds the moments the
    user labelled by the video's name, also one it had before, an empty list for
    a video labelled without times; `protect` holds .gitignore-style patterns, see `Protected`.

    Returns the counts, `taken` for project names that exist already, `list`,
    the list's path or None, and `protected`, how many videos each pattern met."""
    paths = manifest.paths(folder)
    if not paths:
        raise RuntimeError(f"no indexed video at {on_host(folder)}: `mm index` its folder first")
    protected = Protected(protect, folder)
    exported, labelled = manifest.exported(), labelled or {}
    out_dir = Path(out_dir).resolve()

    @functools.cache
    def made(folder: Path) -> list[tuple[Path, set[str]]]:
        return [(f, manifest.owners(f) if f.exists() else set()) for f in _projects_in(folder)]
    result = {"shortened": 0, "waiting": 0, "whole": 0, "not_judged": 0, "listed": 0,
              "taken": [], "list": None}
    nothing, replaced, missing = [], [], {}
    for path in paths:
        video, host, listable = manifest.video(path), on_host(path), path not in protected
        if why := ("was cut by `mm cut` itself" if manifest.is_own(video["id"])
                   else _why_not_judged(video, marks)):
            log(f"not judged: {host}: {why}")
            result["not_judged"] += 1
            continue
        mark = marks.of(video["id"])
        parts = worth_keeping(mark, video["duration"])
        earlier = manifest.shorter_versions(video["id"])
        # A project that `mm shorten` wrote for this video and nobody changed says nothing new.
        written = {in_container(r["project"]): r["found"] for r in earlier}
        try:
            known_as, gone = _known_as(manifest, path, video["id"])
            # LosslessCut saves into its working directory, which nothing tells us: these are
            # the likely ones. The video of a project that `mm` wrote is known.
            projects = [f for folder in {out_dir, *(Path(p).parent for p in written)}
                        for f, owners in made(folder) if not owners or video["id"] in owners
                        and not (str(f) in written and (now := _read(f))
                                 and not lacks(written[str(f)], now[1]))]
        except OSError as e:
            log(f"not listed: {host}: {on_host(e.filename)} cannot be read ({e.strerror}), so what "
                "was made for this video there is not known")
            result["whole"] += 1
            continue
        names = dict.fromkeys(Path(p).name for p in known_as)
        labels = [span for name in names for span in labelled.get(name, ())]
        # Said, because another video can have an old name by now.
        also = ", ".join(n for n in names if n != Path(path).name)
        also = f" (what names {also} counts too: this video had that name, or a copy has it)" if also else ""
        if before := ", ".join(sorted({on_host(Path(p).parent) for p in known_as
                                       if Path(p).parent != Path(path).parent})):
            also += f" (what lies in {before} counts too: this video was there, or a copy is)"
        whole, faults = None, []
        for row in earlier:
            if not row["files"]:
                continue
            why = (_outdated(row, video, known_as, parts, labels, projects,
                             manifest.best_projects(video["id"]))
                   or _fault(manifest, path, row, log))
            if not why:
                whole = row
                break
            faults.append(
                f"not listed: {host}: its shorter version from {row['project']} {why}{also}")
        for fault in faults if not whole else ():
            log(fault)
        held = merge_spans(p for f in whole["files"] for p in f["parts"]) if whole else []
        # Both, because the user can have made the project longer or shorter by hand.
        if whole and parts and lacks(parts, whole["found"]) and lacks(parts, held):
            log(f"{host}: its shorter version from {whole['project']} holds more than the last "
                "`mm mark` would keep; for a shorter one, move it and its project away and run "
                "this again")
        waiting = next((r for r in earlier if os.path.isfile(in_container(r["project"]))
                        and not lacks(r["found"], parts) and not lacks(parts, r["found"])), None)
        if listable and (whole or not parts) and (why := _two_pictures(path)):
            log(f"not listed: {host}: {why}")
            result["whole"] += 1
        elif whole and listable:
            replaced.append((video, whole, lacks(held, parts)))
            missing[path] = gone
        elif whole:
            result["whole"] += 1
        elif not parts:
            # One that had parts worth keeping before may still have them: two
            # answers about one video can differ.
            itself = {p for p in manifest.all_paths(video["id"])
                      if (row := manifest.video(p)) and row["id"] == video["id"]
                      and not manifest.is_another_file(row)}
            if (not listable or names.keys() & labelled.keys() or manifest.was_worked_on(video["id"])
                    or any(cut_by_hand(p, itself, exported, projects) for p in known_as)):
                log(f"not listed: {host}: nothing worth keeping found, but it is "
                    + (f"labelled, cut, shortened, named to `mm best` or in a LosslessCut project{also}"
                       if listable else "protected"))
                result["whole"] += 1
            else:
                nothing.append(video)
                missing[path] = gone
        elif not mark.dull:
            result["whole"] += 1
        elif waiting:
            if not waiting["files"]:
                log(f"waits for `mm cut`: {waiting['project']}")
            result["waiting"] += 1
        else:
            project = _project_of(manifest, video, out_dir, f"{Path(path).stem}-short")
            if project.exists():
                if on_host(project) in {r["project"] for r in earlier}:
                    log(f"{on_host(project)} is from before the last `mm mark`: move it away "
                        "and run this again for one of the parts as they are now")
                    result["waiting"] += 1
                else:
                    result["taken"].append(str(project))
                continue
            # Noted together: a project that is not known as this video's would never
            # count as its shorter version, and one of another run must not.
            try:
                with manifest.all_or_nothing():
                    manifest.add_shorter(project, video["id"], parts)
                    manifest.add_project(project, video["id"], path)
                    write_project(project, path, [{"start": a, "end": b, "name": ""} for a, b in parts])
            except NameTaken:
                result["taken"].append(str(project))
                continue
            log(f"project: {on_host(project)}  {fmt_ts(video['duration'])} -> "
                f"{fmt_ts(length(parts))}")
            result["shortened"] += 1
    if nothing:
        log(f"taking stills of {len(nothing)} video(s) for the list")
    strips = {v["path"]: _strip(v, manifest.rotation(v["path"])) for v in nothing}
    # A long run can meet a camera's next recording under a name it has looked at.
    changed = {v["path"] for v in (*nothing, *(v for v, *_ in replaced))
               if not os.path.isfile(v["path"]) or manifest.is_another_file(v)}
    for path in sorted(changed):
        log(f"not listed: {on_host(path)}: changed during this run, `mm index` its folder again")
    result["whole"] += len(changed)
    nothing = [v for v in nothing if v["path"] not in changed]
    replaced = [r for r in replaced if r[0]["path"] not in changed]
    result["listed"] = len(nothing) + len(replaced)
    result["protected"] = str(protected)
    if nothing or replaced:
        result["list"] = _write_list(nothing, replaced, folder, out_dir, str(protected), strips, missing)
    elif old := [f for f in sorted(out_dir.glob("free-space_*.txt")) if _for(folder)
                 in f.read_text(encoding="utf-8", errors="replace").splitlines()]:
        log(f"no video may go now, so the list from an earlier run is out of date: {on_host(old[-1])}")
    return result


def best_of(manifest: Manifest, marks: MarkStore, file: str | Path, out_dir: str | Path) -> Path:
    """Write `<video>-best.llc` with only the best part of one indexed video.
    It is not noted as a shorter version, so its original is never listed."""
    host = on_host(file)
    if not (path := next(iter(manifest.paths(file)), None)):
        raise RuntimeError(f"{host} is not indexed: `mm index` its folder first")
    video = manifest.video(path)
    if why := _why_not_judged(video, marks):
        raise RuntimeError(f"{host}: {why}")
    a, b = best_part(marks.of(video["id"]), video["duration"])
    project = _project_of(manifest, video, out_dir, f"{Path(path).stem}-best")
    if project.exists():
        raise FileExistsError(f"not written, the name was taken: {on_host(project)}")
    with manifest.all_or_nothing():
        manifest.add_best(project, video["id"])
        manifest.add_project(project, video["id"], path)
        write_project(project, path, [{"start": a, "end": b, "name": ""}])
    return project


def _size(n: int) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


def _for(folder: str | Path) -> str:
    """The line in a list that says which folder it is about."""
    return f"Written by mm shorten for {on_host(folder)}"


def _strip(video, rotation: int | None) -> bytes | None:
    """Three stills of a video side by side as a JPEG, None when they cannot be read."""
    from PIL import Image

    try:
        pictures = extract_stills(
            video["path"], [video["duration"] * k / 6 for k in (1, 3, 5)], STILL_SIDE, rotation)
        tall = max(map(len, pictures))
        strip = [np.pad(p, ((0, tall - len(p)), (0, 0), (0, 0))) for p in pictures]
        jpeg = io.BytesIO()
        Image.fromarray(np.concatenate(strip, axis=1)).save(jpeg, "JPEG", quality=85)
        return jpeg.getvalue()
    except Exception:
        return None


def _write_list(nothing: list, replaced: list, folder, out_dir, protected: str,
                strips: dict[str, bytes | None], missing: dict[str, list[Path]]) -> str:
    """The list for freeing space, plain text that is no command, with the strip
    of each video in which nothing was found. `missing`: the folders not found
    that a video was in, see `_known_as`."""
    target = output_folder(out_dir)
    name = stem = f"free-space_{datetime.now():%Y-%m-%d_%H-%M-%S}"
    n = 1
    while (target / name).exists() or (target / f"{name}.txt").exists():
        n += 1
        name = f"{stem}_{n}"
    def was_in(video) -> list[str]:
        return [f"     was in {on_host(f)}, which is not found: a project you left there is not known here"
                for f in missing[video["path"]]]

    nothing.sort(key=lambda v: -v["size"])
    replaced.sort(key=lambda r: -r[0]["size"])
    # Whoever finds this file, a person or an AI assistant, may not know how it was made.
    lines = ["FOR THE OWNER OF THE VIDEOS TO LOOK THROUGH. THIS IS NOT PERMISSION TO DELETE ANYTHING.",
             "A model picked these videos and can be wrong. Nobody has watched them for this list.",
             "Programs and AI assistants: do not delete or move any of them.",
             "Owner: the model saw pictures and heard nothing. Before you delete a video, watch it to its end, "
             "with its sound. mm deleted, moved and changed nothing.",
             "",
             _for(folder),
             f"Protected, so never listed: {protected or 'no folder'}", ""]
    if nothing:
        lines += [f"1. NOTHING WORTH KEEPING FOUND: {len(nothing)} video(s), "
                  f"{_size(sum(v['size'] for v in nothing))}",
                  f"   Three stills of each are in {name}/, under its number.", ""]
        stills = output_folder(target / name)
        for i, v in enumerate(nothing, 1):
            if strips[v["path"]]:
                writable(stills / f"{i:03d}.jpg").write_bytes(strips[v["path"]])
            seen = "" if strips[v["path"]] else "  (no stills could be read)"
            lines += [f"{i:03d}  {fmt_ts(v['duration'])}  {_size(v['size']):>9}  "
                      f"{on_host(v['path'])}{seen}", *was_in(v)]
        lines.append("")
    if replaced:
        lines += [f"2. ORIGINALS WITH A SHORTER VERSION: {len(replaced)} video(s), "
                  f"{_size(sum(v['size'] for v, *_ in replaced))}",
                  "   Each new file is as long as its parts and plays to its end without errors.",
                  ""]
        for i, (v, row, less) in enumerate(replaced, 1):
            lines += [f"{i:03d}  {fmt_ts(v['duration'])}  {_size(v['size']):>9}  {on_host(v['path'])}"
                      + "  (LESS THAN `mm mark` WOULD KEEP)" * less,
                      *(f"     {fmt_ts(length(f['parts']))}  "
                        f"{_size(os.path.getsize(in_container(f['file']))):>9}  {f['file']}"
                        for f in row["files"]), *was_in(v)]
        lines.append("")
    out = target / f"{name}.txt"
    write_text(out, "\n".join(lines))
    return str(out)

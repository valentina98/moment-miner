import hashlib
import os
import sqlite3
import stat
import time
from collections import defaultdict
from collections.abc import Iterable
from contextlib import suppress
from pathlib import Path

from .guard import Lock, open_database, writable
from .hostpaths import gitignore, in_container, on_host
from .probe import picture_id, probe

VIDEO_EXTS = {
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".mts", ".m2ts",
    ".wmv", ".flv", ".ts", ".3gp", ".mpg", ".mpeg",
}
# A clip carries this prefix until it is completely written; one a crash left
# behind is never indexed.
PARTIAL = ".partial-"
# Where Windows keeps deleted files and its own on every drive, in lower case.
WINDOWS_OWN = {"$recycle.bin", "system volume information"}

# Raised with each change of a table that is there already. A new table needs no
# new number: opening the file makes it.
FORMAT = 1
_SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    path TEXT PRIMARY KEY,
    id TEXT NOT NULL,
    size INTEGER NOT NULL,
    mtime REAL NOT NULL,
    duration REAL,
    status TEXT NOT NULL DEFAULT 'pending',
    error TEXT,
    backend TEXT,
    indexed_at REAL,
    unreadable_from REAL
);
CREATE INDEX IF NOT EXISTS idx_videos_id ON videos(id);
CREATE TABLE IF NOT EXISTS transcripts (
    video_id TEXT NOT NULL,
    start REAL NOT NULL,
    end REAL NOT NULL,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_transcripts_video ON transcripts(video_id);
CREATE TABLE IF NOT EXISTS transcribed_videos (
    video_id TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS model_settings (
    path TEXT NOT NULL,
    backend TEXT NOT NULL,
    win REAL NOT NULL,
    stride REAL NOT NULL,
    frames_per_window INTEGER NOT NULL,
    frame_w INTEGER NOT NULL,
    frame_h INTEGER NOT NULL,
    indexed_at REAL NOT NULL,
    PRIMARY KEY (path, backend)
);
CREATE TABLE IF NOT EXISTS unfinished (
    path TEXT NOT NULL,
    backend TEXT NOT NULL,
    error TEXT,
    PRIMARY KEY (path, backend)
);
CREATE TABLE IF NOT EXISTS partly_read (
    path TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS damaged_places (
    path TEXT NOT NULL,
    start REAL NOT NULL,
    end REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS kept_missing (
    path TEXT PRIMARY KEY,
    since REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS exports (
    path TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS rotations (
    video_id TEXT PRIMARY KEY,
    own INTEGER NOT NULL,
    shown INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS cut_videos (
    video_id TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS shorter_versions (
    project TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    found TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS shorter_files (
    project TEXT NOT NULL,
    file TEXT NOT NULL,
    checksum TEXT NOT NULL,
    parts TEXT NOT NULL,
    checked TEXT,
    PRIMARY KEY (project, file)
);
CREATE TABLE IF NOT EXISTS best_projects (
    project TEXT PRIMARY KEY,
    video_id TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS written_projects (
    project TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    video TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS former_paths (
    video_id TEXT NOT NULL,
    path TEXT NOT NULL,
    PRIMARY KEY (video_id, path)
);
CREATE TABLE IF NOT EXISTS earlier_ids (
    video_id TEXT NOT NULL,
    earlier_id TEXT NOT NULL,
    PRIMARY KEY (video_id, earlier_id)
);
CREATE TABLE IF NOT EXISTS pictures (
    content_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    picture TEXT NOT NULL,
    length REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS exported_videos (
    video_id TEXT PRIMARY KEY
);
"""
# Starts a query about a video: `ids` are its id and those its file had before.
_WITH_EARLIER_IDS = ("WITH RECURSIVE ids(id) AS (SELECT ? UNION SELECT earlier_id"
                     " FROM earlier_ids JOIN ids ON video_id = ids.id) ")

# Every one of these feeds the segment geometry, and segment ids are
# `{video_id}:{t0}`, so changing any of them shifts every id a video would
# produce while its old rows stay in the table answering queries.
SETTINGS_COLUMNS = ("win", "stride", "frames_per_window", "frame_w", "frame_h", "backend")


def _settings_match(row: sqlite3.Row | None, settings: dict) -> bool:
    # No row: this model has not indexed the video as it is now.
    return row is not None and all(row[c] == settings[c] for c in SETTINGS_COLUMNS)


def _prefix(folder: str | Path) -> str:
    return os.path.join(Path(folder).resolve(), "")


def is_hidden(name: str) -> bool:
    return name.startswith(".") or name.lower() in WINDOWS_OWN


def videos_in(root: str | Path, onerror=None) -> list[Path]:
    """Every file under `root` with the name of a video. Not the hidden ones: a Mac
    leaves a `._` file beside each video on a card, and deleted videos lie in
    `.Trashes` or `.Trash-1000`. `onerror` gets a folder that cannot be listed,
    which Path.rglob takes for an empty one."""
    files = []
    for parent, folders, names in os.walk(root, onerror=onerror):
        folders[:] = [f for f in folders if not is_hidden(f)]
        files += [Path(parent, name) for name in names if not is_hidden(name)]
    return sorted(p for p in files if p.suffix.lower() in VIDEO_EXTS)


def fingerprint(path: str, chunk: int = 1 << 20) -> str:
    # Hash size + first/last MB instead of whole file: archives are TBs.
    st = os.stat(path)
    h = hashlib.sha1(str(st.st_size).encode())
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        if st.st_size > chunk:
            f.seek(max(chunk, st.st_size - chunk))
            h.update(f.read(chunk))
    return h.hexdigest()[:16]


def checksum(path: str) -> str:
    """Of the whole file, unlike `fingerprint`: damage anywhere changes it."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def spans_text(spans: list[tuple[float, float]]) -> str:
    return ", ".join(f"{a:.3f}-{b:.3f}" for a, b in spans)


def spans_from(text: str) -> list[tuple[float, float]]:
    return [tuple(float(t) for t in s.split("-")) for s in text.split(", ") if s]


class _MovedFolders:
    """Tells the clips that are somewhere new because a folder above them was renamed,
    moved or copied from those that were put there by themselves: with a folder, a video
    of it is here too, in the same place beside the clip."""

    def __init__(self, manifest: "Manifest"):
        self.content_id = manifest.content_id
        self.videos = [(r["path"], r["id"]) for r in manifest.conn.execute(
            "SELECT path, id FROM (SELECT path, id FROM videos UNION SELECT path, video_id FROM former_paths)"
            " WHERE id NOT IN (SELECT video_id FROM exported_videos)")]
        self.written = defaultdict(set)
        for e in manifest.exported():
            path = Path(in_container(e))
            self.written[path.name].add(path.parent)
        self.moved = {}  # Of two places, True, or how many of the videos did not show it.

    def brought(self, clip: Path) -> bool:
        for was in self.written[clip.name]:
            here = clip.parent
            while was.name and was.name == here.name:
                was, here = was.parent, here.parent
            if self._is_moved(was, here):
                return True
        return False

    def _is_moved(self, was: Path, here: Path) -> bool:
        compared = self.moved.get((was, here), 0)
        if compared is True:
            return True
        for video, vid in self.videos[compared:]:
            with suppress(OSError, ValueError):
                if self.content_id(here / Path(video).relative_to(was)) == vid:
                    self.moved[was, here] = True
                    return True
        self.moved[was, here] = len(self.videos)
        return False


class Manifest:
    def __init__(self, db_path: str | Path):
        self.projects_lock = Lock(Path(db_path).parent, "projects")
        writable(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = open_database(db_path, _SCHEMA, FORMAT)
        self.conn.row_factory = sqlite3.Row

    def add_export(self, path: str | Path) -> bool:
        """The path of a clip the tool wrote: `scan` leaves it out while a clip
        that `add_own` noted lies there. False when it was noted before."""
        with self.conn:
            return self.conn.execute("INSERT OR IGNORE INTO exports (path) VALUES (?)",
                                     (on_host(Path(path).resolve()),)).rowcount > 0

    def forget_export(self, path: str | Path) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM exports WHERE path = ?",
                              (on_host(Path(path).resolve()),))

    def add_shorter(self, project: str | Path, video_id: str,
                    found: list[tuple[float, float]]) -> None:
        """A project `mm shorten` wrote for a video, with the parts found worth
        keeping. Only what is cut from one of these is a shorter version of it:
        a search result holds what was searched for, not all that is worth
        keeping. Files cut from an earlier project of that name are no longer
        one of this project."""
        name = on_host(Path(project).resolve())
        with self.conn:
            self.conn.execute("DELETE FROM shorter_files WHERE project = ?", (name,))
            self.conn.execute(
                "INSERT OR REPLACE INTO shorter_versions (project, video_id, found)"
                " VALUES (?, ?, ?)", (name, video_id, spans_text(found)))

    def add_best(self, project: str | Path, video_id: str) -> None:
        """A project `mm best` wrote for a video. Kept apart from the shorter
        versions, because what is cut from it never stands for its original."""
        with self.conn:
            self.conn.execute("INSERT OR REPLACE INTO best_projects VALUES (?, ?)",
                              (on_host(Path(project).resolve()), video_id))

    def add_project(self, project: str | Path, video_id: str, video: str | Path) -> None:
        """Any project `mm` writes, with the video it is for and where that lies."""
        with self.conn:
            self.conn.execute("INSERT OR REPLACE INTO written_projects VALUES (?, ?, ?)",
                              (on_host(Path(project).resolve()), video_id, on_host(video)))

    def project_notes(self, project: str | Path) -> dict[str, list[tuple]]:
        """All that is noted of a project of this name, for `put_back`. One that was moved
        away counts as well: its video was worked on."""
        name = on_host(Path(project).resolve())
        return {table: [tuple(row) for row in self.conn.execute(
                    f"SELECT * FROM {table} WHERE project = ?", (name,))]
                for table in ("shorter_versions", "shorter_files", "best_projects", "written_projects")}

    def put_back(self, project: str | Path, notes: dict[str, list[tuple]]) -> None:
        name = on_host(Path(project).resolve())
        with self.conn:
            for table, rows in notes.items():
                self.conn.execute(f"DELETE FROM {table} WHERE project = ?", (name,))
                for row in rows:
                    self.conn.execute(f"INSERT INTO {table} VALUES ({', '.join('?' * len(row))})", row)

    def add_shorter_files(self, project: str | Path, video: str,
                          files: list[tuple[str, list[tuple[float, float]]]]) -> None:
        """Note the files cut from a project with the parts each one holds, if
        `mm shorten` wrote that project for the same video. Both are known by
        their content, because cameras repeat names and another file can lie at
        either path."""
        name = on_host(Path(project).resolve())
        if not self.conn.execute("SELECT 1 FROM shorter_versions WHERE project = ? AND video_id = ?",
                                 (name, self.id_of(video))).fetchone():
            return
        rows = [(name, on_host(Path(f).resolve()), checksum(str(f)), spans_text(parts))
                for f, parts in files]
        with self.conn:
            self.conn.execute("DELETE FROM shorter_files WHERE project = ?", (name,))
            self.conn.executemany("INSERT INTO shorter_files (project, file, checksum, parts)"
                                  " VALUES (?, ?, ?, ?)", rows)

    def waits_for_cut(self, project: str | Path) -> bool:
        """Whether `mm shorten` wrote a project of which no whole cut is noted."""
        name = on_host(Path(project).resolve())
        return self.conn.execute(
            "SELECT 1 FROM shorter_versions WHERE project = ? AND NOT EXISTS"
            " (SELECT 1 FROM shorter_files WHERE project = ?)", (name, name)).fetchone() is not None

    def add_own(self, file: str | Path) -> None:
        """Remember by its content a video that `mm cut` wrote."""
        with self.conn:
            self.conn.execute("INSERT OR IGNORE INTO exported_videos VALUES (?)",
                              (fingerprint(str(file)),))

    def is_own(self, video_id: str) -> bool:
        """Whether `mm cut` wrote a video, wherever it is now and also when its
        project was cut again since."""
        return self.conn.execute("SELECT 1 FROM exported_videos WHERE video_id = ?",
                                 (video_id,)).fetchone() is not None

    def holds_a_clip(self, path: Path) -> bool:
        """Whether the file at a clip's path is one that `mm cut` wrote: a
        recording can have the name of a deleted clip. Not known of one that
        cannot be read, which `scan` then reports."""
        try:
            return self.is_own(fingerprint(str(path)))
        except OSError:
            return False

    def content_id(self, path: str | Path, known_ids: set[str] | None = None) -> str:
        """The id of a file by its content, which for one into which a program wrote a title
        is the id that the video at its path has. Not where the index, or `known_ids`, holds
        the file as another video. OSError when that cannot be told."""
        return self._recognized(path, known_ids)[0]

    def _recognized(self, path: str | Path, known_ids: set[str] | None = None) -> tuple[str, str]:
        """The `content_id` of a file and its fingerprint, both of what it holds now."""
        path, own = Path(path), fingerprint(str(path))
        row = self.conn.execute("SELECT video_id FROM pictures WHERE content_id = ?", (own,)).fetchone()
        vid, video = row["video_id"] if row else own, self.video(str(path.parent.resolve() / path.name))
        if not video or vid == video["id"]:
            return vid, own
        known = vid in known_ids if known_ids is not None else self.conn.execute(
            "SELECT 1 FROM videos WHERE id = ?", (vid,)).fetchone()
        return video["id"] if not known and self._is_still_seen(video) else vid, own

    def is_another_file(self, video: sqlite3.Row) -> bool:
        """Whether the file at a video's path is not the one the index knows, by its
        content: a copy can have another time. Not known of one that cannot be read."""
        try:
            return not self._is_still(video)
        except OSError:
            return False

    def _is_still(self, row: sqlite3.Row) -> bool:
        """Whether a video's path still holds the file of its row, put right itself or
        not, and no other one that has taken the name since its folder was scanned."""
        st = os.stat(row["path"])
        return ((st.st_size, st.st_mtime) == (row["size"], row["mtime"])
                or self.content_id(row["path"]) == row["id"])

    def add_picture(self, path: str, video_id: str, length: float) -> None:
        """Remember the picture and the sound of an indexed video, so that `scan` knows them
        again when its file changes. Not of another file that has taken its name meanwhile."""
        with suppress(OSError, RuntimeError):
            picture = picture_id(path, length)
            vid, own = self._recognized(path)
            if picture and vid == video_id:
                with self.conn:
                    self.conn.execute("INSERT OR REPLACE INTO pictures VALUES (?, ?, ?, ?)",
                                      (own, video_id, picture, length))
                    # Also for its other files: another ffprobe can give another number.
                    self.conn.execute("UPDATE pictures SET picture = ?, length = ? WHERE video_id = ?",
                                      (picture, length, video_id))

    def _is_still_seen(self, video: sqlite3.Row) -> bool:
        """Whether the changed file at a video's path has its picture and its sound."""
        known = self.conn.execute("SELECT picture, length FROM pictures WHERE video_id = ?",
                                  (video["id"],)).fetchone()
        try:
            return bool(known) and picture_id(video["path"], known["length"]) == known["picture"]
        except RuntimeError as e:  # ffprobe hung or was killed: the file cannot be read now
            raise OSError(str(e)) from e

    def _ids(self, video: str) -> set[str]:
        # By host path: a container can see one folder under two mounts.
        return {r["id"] for r in self.conn.execute("SELECT id, path FROM videos")
                if on_host(r["path"]) == on_host(video)}

    def add_cut(self, video: str) -> None:
        """Remember that the user cut something out of a video."""
        with self.conn:
            self.conn.executemany("INSERT OR IGNORE INTO cut_videos VALUES (?)",
                                  [(i,) for i in self._ids(video)])

    def was_worked_on(self, video_id: str) -> bool:
        """Whether something was cut out of a video, or `mm shorten` or `mm best`
        wrote a project for it. Also when that was before its file changed: a
        new title is no reason to forget it."""
        return self.conn.execute(
            _WITH_EARLIER_IDS + "SELECT 1 FROM (SELECT video_id FROM cut_videos UNION SELECT video_id"
            " FROM shorter_versions UNION SELECT video_id FROM best_projects) WHERE video_id IN ids",
            (video_id,)).fetchone() is not None

    def id_of(self, path: str | Path) -> str:
        """The content id of a file. One with the size and time that the index knows
        has the id it had then, as in `scan`: a program can write into a file and
        keep both, and its projects, marks and captions go on under that id."""
        path = Path(path)
        row, st = self.video(str(path.parent.resolve() / path.name)), os.stat(path)
        return row["id"] if row and (st.st_size, st.st_mtime) == (row["size"], row["mtime"]) \
            else self.content_id(path)

    def find_video(self, project: str | Path, named: str) -> str:
        """The video a project is about, whose file it names; FileNotFoundError
        says what to do when there is none.

        LosslessCut exports a project with the bare name of its video, and
        cameras repeat names, so a project that `mm` wrote is known by its place
        and its video by its content. A project that names any other file is not
        the one `mm` wrote there. Any other project means the file it names, or,
        when it names one in its own folder that is not there, the only indexed
        video of that name."""
        note, name = self._written(project), os.path.basename(named)
        noted = note and in_container(note["video"])
        same = note and Path(named).resolve() == Path(noted).resolve()
        beside = os.path.dirname(on_host(named)) == os.path.dirname(on_host(project))
        if note and not same and not (beside and name == os.path.basename(noted)):
            note = None
        there = os.path.isfile(named)
        if there and (not note or self.id_of(named) == note["video_id"]):
            return named
        rows = [r for r in self.conn.execute("SELECT * FROM videos ORDER BY path")
                if (r["id"] == note["video_id"] if note else beside and Path(r["path"]).name == name)]
        # One on an unplugged drive counts too: the project can be about that one.
        several = len({r["id"] for r in rows}) > 1
        places = ([noted] if note else []) + ([] if several else [r["path"] for r in rows])
        # One written beside its video may have come here with this one, from another folder.
        if not (there and same and beside):
            for place in places:
                if os.path.isfile(place) and self.id_of(place) == (note["video_id"] if note else rows[0]["id"]):
                    return place
        # A place that is away can still hold it; the last one is the latest known.
        away = [p for p in places if not os.path.isfile(p)]
        video = named if there or not places else (away or places)[-1]
        if os.path.isfile(video):
            raise FileNotFoundError(
                f"its video {on_host(video)} is not the one it was written for"
                + (f" ({note['video']})" if there and not same else "")
                + ", or was changed since. If it is the right one, "
                + ("rename the project" if there else "export the project into its folder"))
        if several:
            raise FileNotFoundError(
                f"its video {on_host(video)} is not there. The project holds only the video's name, "
                "which several indexed videos have: export the project into the folder of its video")
        raise FileNotFoundError(
            f"its video {on_host(video)} is not there; plug in its drive"
            + (", name its footage folder with VIDEOS" if os.environ.get("MM_HOST_PATHS") else "")
            + (", or `mm index` the folder it was moved to" if note or beside else ""))

    def shorter_versions(self, video_id: str) -> list[dict]:
        """`project`, `found` as spans, and `files`, each with `file`,
        `checksum`, `checked` and `parts` as spans; none before `mm cut`."""
        def files(project):
            return [{**r, "parts": spans_from(r["parts"])} for r in self.conn.execute(
                "SELECT * FROM shorter_files WHERE project = ? ORDER BY file", (project,))]

        rows = self.conn.execute(
            "SELECT * FROM shorter_versions WHERE video_id = ? ORDER BY project", (video_id,))
        return [{"project": r["project"], "found": spans_from(r["found"]),
                 "files": files(r["project"])} for r in rows.fetchall()]

    def best_projects(self, video_id: str) -> list[str]:
        return [r["project"] for r in self.conn.execute(
            "SELECT project FROM best_projects WHERE video_id = ?", (video_id,))]

    def written_for(self, project: str | Path) -> str | None:
        """The id of the video that `mm` itself wrote `project` for."""
        row = self._written(project)
        return row and row["video_id"]

    def owners(self, project: str | Path) -> set[str]:
        """The ids of the indexed videos that `mm` wrote `project` for. The one that is in the
        place of that video now counts as well: a file that was trimmed has another id."""
        row = self._written(project)
        return {r["id"] for r in self.conn.execute(
            "SELECT id FROM videos WHERE id = ? OR path = ?",
            (row["video_id"], in_container(row["video"])))} if row else set()

    def _written(self, project: str | Path) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM written_projects WHERE project = ?",
                                 (on_host(Path(project).resolve()),)).fetchone()

    def exported(self) -> list[str]:
        return [r["path"] for r in self.conn.execute("SELECT path FROM exports")]

    def shorter_checked(self, project: str, file: str, state: str) -> None:
        """A file cut from `project` was found whole in this state of it."""
        with self.conn:
            self.conn.execute("UPDATE shorter_files SET checked = ? WHERE project = ? AND file = ?",
                              (state, project, file))

    def scan(self, folder: str | Path, skip: Iterable[str] = ()) -> dict:
        """Register new/changed videos under folder. Returns counts.

        `skip` holds .gitignore-style patterns, matched against each video's
        path relative to folder; a match is never indexed. `skipped` lists the
        matches. `excluded` lists the videos still in the index that match, and
        `hidden` those with a hidden name or folder, both for the caller to
        forget. `missing` lists the other known videos under folder that were
        not found; the caller decides whether to `forget` them. `added` lists
        the paths that hold a video they did not hold before. `unreadable` maps each video and subfolder
        that could not be read to the reason; what the index holds of them is
        not missing.
        """
        counts = {"new": 0, "changed": 0, "unchanged": 0}
        exported = set(self.exported())
        root = Path(folder).resolve()
        spec = gitignore(skip)
        seen, skipped, unreadable, added = set(), set(), {}, []
        folders = None
        # As they are before this scan: a copy can be met before the file it was made from.
        rows = self.conn.execute("SELECT path, id, size, mtime FROM videos").fetchall()
        known_paths = {r["path"] for r in rows}
        known_ids = {r["id"] for r in rows}
        by_stat = {(r["size"], r["mtime"]): r["id"] for r in rows}

        def cannot_list(e: OSError) -> None:
            if not spec.match_file(Path(e.filename).relative_to(root).as_posix() + "/"):
                unreadable[e.filename] = e.strerror

        # The videos it knows first, so that a copy of one with a new title is known as that one.
        for p in sorted(videos_in(root, cannot_list), key=lambda p: str(p) not in known_paths):
            if on_host(p) in exported and self.holds_a_clip(p):
                continue
            if spec.match_file(p.relative_to(root).as_posix()):
                skipped.add(str(p))
                continue
            # Linux takes any bytes for a name, the database and a terminal do not.
            printable = os.fsencode(p).decode(errors="backslashreplace")
            if printable != str(p):
                unreadable[printable] = "its name is not valid UTF-8: rename it"
                continue
            row = self.conn.execute(
                "SELECT id, size, mtime, unreadable_from IS NOT NULL OR"
                " path IN (SELECT path FROM partly_read) AS partly FROM videos WHERE path = ?",
                (str(p),)
            ).fetchone()
            try:
                st = os.stat(p)
                if not stat.S_ISREG(st.st_mode):
                    continue
                seen.add(str(p))
                if row and row["size"] == st.st_size and row["mtime"] == st.st_mtime:
                    counts["unchanged"] += 1
                    continue
                vid, own = self._recognized(p, known_ids)
                if not row and self.is_own(vid):
                    folders = folders or _MovedFolders(self)
                    if folders.brought(p):
                        self.add_export(p)
                        continue
            except OSError as e:
                # A file listed a moment ago and gone now is no deletion yet: a
                # drive that drops out looks the same. Only a link to nothing is.
                if not (isinstance(e, FileNotFoundError) and p.is_symlink()):
                    unreadable[str(p)] = getattr(e, "strerror", None) or str(e)
                continue
            # A new time alone, as every file of a restored backup can have, or a new
            # title. Not for a video read in part: the new file may be the whole one.
            if row and row["id"] == vid and not row["partly"]:
                with self.conn:
                    self.conn.execute("UPDATE videos SET size = ?, mtime = ? WHERE path = ?",
                                      (st.st_size, st.st_mtime, str(p)))
                    # Then the file is known as this video wherever it is.
                    self.conn.execute(
                        "INSERT OR REPLACE INTO pictures SELECT ?, video_id, picture, length FROM pictures"
                        " WHERE video_id = ? LIMIT 1", (own, vid))
                counts["unchanged"] += 1
                continue
            # A file with the size and time of a known video is that one, renamed or
            # copied after a program had changed it and kept both.
            earlier = {row["id"] if row else vid, by_stat.get((st.st_size, st.st_mtime), vid)} - {vid}
            with self.conn:
                for before in earlier:
                    self.conn.execute("INSERT OR IGNORE INTO earlier_ids VALUES (?, ?)", (vid, before))
                    # Another clip can have taken the name, so what was set for the old one
                    # is not kept: -1 is what no file says, and `drop_outdated_rotations`
                    # then reports it. A video the index knows keeps what was set for that
                    # one, or nothing.
                    if vid not in known_ids:
                        self.conn.execute(
                            "INSERT OR IGNORE INTO rotations SELECT ?, -1, shown FROM rotations"
                            " WHERE video_id = ?", (vid, before))
                if row:
                    if row["id"] != vid:
                        self._drop_content(row["id"], str(p))
                    # Every model's rows are of the file as it was.
                    for table in ("model_settings", "unfinished"):
                        self.conn.execute(f"DELETE FROM {table} WHERE path = ?", (str(p),))
                    counts["changed"] += 1
                else:
                    counts["new"] += 1
                if not row or row["id"] != vid:
                    added.append(str(p))
                self.conn.execute(
                    "INSERT OR REPLACE INTO videos (path, id, size, mtime, duration, status)"
                    " VALUES (?, ?, ?, ?, (SELECT MAX(duration) FROM videos WHERE id = ?), 'pending')",
                    (str(p), vid, st.st_size, st.st_mtime, vid),
                )
                if folders and not self.is_own(vid):
                    folders.videos.append((str(p), vid))
        prefix = _prefix(folder)
        known = [r["path"] for r in self.conn.execute("SELECT path FROM videos ORDER BY path")
                 if r["path"].startswith(prefix)]
        # Of a video that is unreadable itself, the path is in `unreadable`.
        inside = tuple(os.path.join(p, "") for p in unreadable)
        counts.update(missing=[], skipped=sorted(skipped), excluded=[], hidden=[], added=added,
                      unreadable=unreadable)
        for p in known:
            if p in seen or p in unreadable or p.startswith(inside):
                continue
            name = p[len(prefix):]
            why = ("hidden" if any(map(is_hidden, Path(name).parts))
                   else "excluded" if spec.match_file(name) else "missing")
            counts[why].append(p)
        return counts

    def all_paths(self, video_id: str) -> list[str]:
        """Where the index has known a video, now and before it was renamed or moved,
        also when its file changed since."""
        return [r["path"] for r in self.conn.execute(
            _WITH_EARLIER_IDS + "SELECT path FROM videos WHERE id IN ids UNION"
            " SELECT path FROM former_paths WHERE video_id IN ids ORDER BY path", (video_id,))]

    def names(self) -> set[str]:
        """The name of every indexed video, now and before it was renamed."""
        return {Path(r["path"]).name for r in self.conn.execute(
            "SELECT path FROM videos UNION SELECT path FROM former_paths")}

    def paths(self, folder: str | Path | None = None) -> list[str]:
        """Every indexed video's path, or those under folder, or the one video
        it names."""
        rows = [r["path"] for r in self.conn.execute("SELECT path FROM videos ORDER BY path")]
        if folder is None:
            return rows
        prefix = _prefix(folder)
        # A video is stored under its folder's real path and its own name.
        one = str(Path(folder).parent.resolve() / Path(folder).name)
        return [p for p in rows if p == one or p.startswith(prefix)]

    def start_forget(self, path: str):
        """The segments of `path` are about to be deleted. If the run is killed before
        `forget`, it counts as never indexed, and so do the copies that shared them."""
        with self.conn:
            row = self.conn.execute(
                "SELECT id FROM videos WHERE path = ?", (path,)).fetchone()
            if row is None:
                return
            self._drop_content(row["id"], path)
            self.conn.execute("DELETE FROM model_settings WHERE path = ?", (path,))
            self.conn.execute("UPDATE videos SET status = 'pending', error = NULL, backend = NULL,"
                              " indexed_at = NULL WHERE path = ?", (path,))

    def kept_missing(self) -> dict[str, float]:
        """The videos kept in the index though they were not found, each with the
        time of the run that kept it first: those of one drive have the same."""
        return dict(self.conn.execute("SELECT path, since FROM kept_missing").fetchall())

    def set_kept_missing(self, folder: str | Path, kept: dict[str, float]) -> None:
        """`kept`: all of them under folder."""
        prefix = _prefix(folder)
        with self.conn:
            self.conn.execute("DELETE FROM kept_missing WHERE substr(path, 1, ?) = ?",
                              (len(prefix), prefix))
            self.conn.executemany("INSERT OR REPLACE INTO kept_missing VALUES (?, ?)", kept.items())

    def forget(self, path: str):
        """Drop a video that is no longer on disk."""
        with self.conn:
            row = self.conn.execute(
                "SELECT id FROM videos WHERE path = ?", (path,)).fetchone()
            if row is None:
                return
            self._drop_content(row["id"], path)
            for table in ("model_settings", "unfinished", "partly_read", "damaged_places", "kept_missing", "videos"):
                self.conn.execute(f"DELETE FROM {table} WHERE path = ?", (path,))

    def identical(self, folder: str | Path) -> dict[str, list[str]]:
        """Each video under folder that no model has indexed yet, with the paths
        under which the index holds the same content, and each indexed one of which
        a copy was indexed later, with those copies. The one indexed last is at the
        end: its segments are those of all.

        Not when one of these was read in part, unless its time is the same: the
        damage can lie between the two ends that tell files apart, and this file
        may be the whole one."""
        prefix, found = _prefix(folder), {}
        for r in self.conn.execute(
                "SELECT new.path AS new, old.path AS old FROM videos new JOIN videos old"
                " ON old.id = new.id AND old.path != new.path"
                # Not by its status, which is one for all models: the segments of
                # one stay good when a run with another failed or was stopped.
                " AND old.path IN (SELECT path FROM model_settings)"
                " WHERE (new.status = 'pending' AND new.backend IS NULL"
                # Not by the time in `videos`, which `start_move` has set already.
                "  OR (SELECT MAX(indexed_at) FROM model_settings WHERE path = new.path)"
                "   < (SELECT MAX(indexed_at) FROM model_settings WHERE path = old.path)) AND NOT EXISTS"
                "  (SELECT 1 FROM videos part WHERE part.id = new.id AND part.path != new.path"
                "   AND part.mtime != new.mtime AND (part.unreadable_from IS NOT NULL"
                "    OR part.path IN (SELECT path FROM partly_read)))"
                " ORDER BY new.path, old.indexed_at"):
            if r["new"].startswith(prefix):
                found.setdefault(r["new"], []).append(r["old"])
        return found

    def was_indexed(self, path: str) -> bool:
        """Under this path, not only as another file with the same content."""
        return bool(self.conn.execute(
            "SELECT 1 FROM model_settings WHERE path = ?", (path,)).fetchone())

    def start_move(self, path: str):
        """`path` is about to get the segments of an identical file. If it leaves
        before `take_over`, `_drop_content` sees by this time that it held them."""
        with self.conn:
            self.conn.execute("UPDATE videos SET indexed_at = ? WHERE path = ?", (time.time(), path))

    def take_over(self, path: str, known: list[str], models: list[str]):
        """`path` counts as indexed like the identical `known`, by `models`, and
        as the one indexed last. A copy indexed later need not have the settings
        of every model, so each model's are the last it used for any of them."""
        now, old, columns = time.time(), known[-1], ", ".join(SETTINGS_COLUMNS)
        with self.conn:
            self.conn.execute(
                "UPDATE videos SET indexed_at = ?, (status, error, backend, duration, unreadable_from) ="
                " (SELECT status, error, backend, duration, unreadable_from FROM videos WHERE path = ?)"
                " WHERE path = ?", (now, old, path))
            self.conn.execute(
                f"INSERT OR REPLACE INTO model_settings (path, {columns}, indexed_at)"
                f" SELECT ?, {columns}, ?"
                f" FROM (SELECT {columns}, MAX(indexed_at) FROM model_settings"
                f"  WHERE path IN (?, {', '.join('?' * len(known))})"
                f"  AND backend IN ({', '.join('?' * len(models))}) GROUP BY backend)",
                (path, now, path, *known, *models))
            self.conn.execute("INSERT OR REPLACE INTO unfinished SELECT ?, backend, error"
                              " FROM unfinished WHERE path = ?", (path, old))
            # Another video can have had the name.
            self.conn.execute("DELETE FROM partly_read WHERE path = ?", (path,))
            self.conn.execute("INSERT INTO partly_read SELECT ? FROM partly_read WHERE path = ?",
                              (path, old))
            self.conn.execute("DELETE FROM damaged_places WHERE path = ?", (path,))
            self.conn.execute("INSERT INTO damaged_places SELECT ?, start, end FROM damaged_places"
                              " WHERE path = ?", (path, old))

    def _drop_content(self, vid: str, path: str):
        """Forget what is stored of the content `path` held: its speech, unless
        another file holds the same, as a moved one does. Identical files share
        one set of segments, under the path indexed last, so when that is
        `path` the others have to be indexed again. A stopped --reindex leaves
        `path` without settings, but not without the time it was indexed.

        The path itself is kept: a label or a project can still name the video by it."""
        self.conn.execute("INSERT OR IGNORE INTO former_paths VALUES (?, ?)", (vid, path))
        for table in ("transcripts", "transcribed_videos"):
            self.conn.execute(
                f"DELETE FROM {table} WHERE video_id = ? AND NOT EXISTS"
                " (SELECT 1 FROM videos WHERE id = ? AND path != ?)", (vid, vid, path))
        held_here = (
            "FROM model_settings WHERE path IN"
            " (SELECT path FROM videos WHERE id = ? AND path != ?) AND indexed_at <"
            " COALESCE((SELECT last.indexed_at FROM model_settings last"
            "  WHERE last.path = ? AND last.backend = model_settings.backend),"
            "  (SELECT indexed_at FROM videos WHERE path = ?))")
        for what in ("INSERT OR IGNORE INTO unfinished SELECT path, backend, NULL", "DELETE"):
            self.conn.execute(f"{what} {held_here}", (vid, path, path, path))
        self.conn.execute(
            "UPDATE videos SET status = 'pending' WHERE id = ? AND path != ? AND status = 'done'"
            " AND path NOT IN (SELECT path FROM model_settings)", (vid, path))

    def reset(self, folder: str | Path, backend: str):
        """`backend` has to index all videos under folder again, also when
        another model's run comes first."""
        prefix, under = _prefix(folder), "instr(path, ?) = 1"
        with self.conn:
            self._not_done(under, prefix, backend)
            self.conn.execute(f"DELETE FROM model_settings WHERE {under} AND backend = ?",
                              (prefix, backend))

    def forget_settings(self, path: str, backend: str):
        """`backend`'s segments of `path`, which are also those of identical
        files, are not to be relied on until its next `mark_done`, and a run
        that stops before it is taken up again."""
        with self.conn:
            self._not_done("path = ?", path, backend)
            self.conn.execute(
                "DELETE FROM model_settings WHERE backend = ? AND path IN"
                " (SELECT path FROM videos WHERE id = (SELECT id FROM videos WHERE path = ?))",
                (backend, path))

    def _not_done(self, which: str, value: str, backend: str, error: str | None = None):
        """`backend` still has to index these videos. One that another model has
        indexed stays done, or that model would index it again too."""
        self.conn.execute("INSERT OR REPLACE INTO unfinished"
                          f" SELECT path, ?, ? FROM videos WHERE {which}", (backend, error, value))
        self.conn.execute(
            f"UPDATE videos SET status = ?, error = COALESCE(?, error) WHERE {which}"
            " AND NOT (status = 'done' AND EXISTS (SELECT 1 FROM model_settings"
            "  WHERE path = videos.path AND backend != ?))",
            ("error" if error else "pending", error, value, backend))

    def forget_failures(self, settings: dict):
        """What a model failed on under other settings, such as another window,
        does not count where it holds an index under these."""
        with self.conn:
            self.conn.execute(
                "DELETE FROM unfinished WHERE EXISTS (SELECT 1 FROM model_settings m"
                " WHERE m.path = unfinished.path AND m.backend = unfinished.backend AND "
                + " AND ".join(f"m.{c} = ?" for c in SETTINGS_COLUMNS) + ")",
                [settings[c] for c in SETTINGS_COLUMNS])

    def unfinished(self, path: str, backend: str) -> sqlite3.Row | None:
        """What `backend` did not finish on a video: its `error`, which is None
        when the run was stopped or `reset` asked for it."""
        return self.conn.execute("SELECT error FROM unfinished WHERE path = ? AND backend = ?",
                                 (path, backend)).fetchone()

    def check_still(self, path: str, video_id: str) -> None:
        """Raise when the file at `path` is not the video `video_id`. A run over an
        archive takes hours, and a file renamed meanwhile can leave its name to
        another, which `mm index` can have noted since. Asked after reading the
        file, and before the result is used."""
        video = self.video(path)
        if video is None or video["id"] != video_id or self.is_another_file(video):
            raise RuntimeError("another file has this name since the run began: `mm index` its "
                               "folder and run this again")

    def rotation(self, path: str) -> int | None:
        """How far the picture stored in a video is turned clockwise to be
        upright, in degrees, as `mm rotate` was told; None to go by the file: when
        nothing was set, and when the file says something else now than it did
        then, as after it was put right itself. That is read each time, because
        putting it right need not change the size, the time or the content id."""
        if not self.conn.execute("SELECT 1 FROM rotations").fetchone():
            return None
        row = self._turn(path)
        return row["shown"] if row and probe(path)["rotation"] == row["own"] else None

    def _turn(self, path: str) -> sqlite3.Row | None:
        """What was set for the file as it is now, or before a program changed it and
        kept its size and time, which no scan sees."""
        for vid in dict.fromkeys((self.content_id(path), self.id_of(path))):
            if row := self.conn.execute("SELECT * FROM rotations WHERE video_id = ?", (vid,)).fetchone():
                return row
        return None

    def set_rotation(self, path: str, by: int, said: int | None = None) -> bool:
        """Show a video turned clockwise by `by` degrees from how its file says;
        0 goes by the file again. Whether it has to be indexed again for that.
        `said`: what the file said when `by` was chosen."""
        vid, says = self.content_id(path), probe(path)
        if by and says["mirrored"]:
            raise ValueError("its file says that the picture is mirrored, and such a one "
                             "cannot be turned here")
        own = says["rotation"]
        if by and said not in (None, own):
            raise ValueError("its file says another rotation than when the list was made, "
                             "so turning it now could turn it twice")
        shown = (own + by) % 360
        before = self._turn(path)
        with self.conn:
            self.conn.execute("DELETE FROM rotations WHERE video_id = ?", (vid,))
            # Also a 0, when what was set for the file as it was would count otherwise.
            if by or self._turn(path):
                self.conn.execute("INSERT INTO rotations VALUES (?, ?, ?)", (vid, own, shown))
            return shown != (before["shown"] if before else own) and self._read_again(self.id_of(path))

    def drop_outdated_rotations(self) -> list[str]:
        """Forget what was set for a video whose file has changed since, and return
        its paths; of several copies, once none is as it was. It is due again unless
        the file now says itself what was set."""
        dropped = []
        for vid, own, shown in self.conn.execute("SELECT * FROM rotations").fetchall():
            copies = self.conn.execute("SELECT * FROM videos WHERE id = ?", (vid,)).fetchall()
            try:
                now = {c["path"]: probe(c["path"])["rotation"] for c in copies if self._is_still(c)}
            except (OSError, RuntimeError, ValueError):  # the drive of one is away, for one
                continue
            if not now or own in now.values():
                continue
            with self.conn:
                self.conn.execute("DELETE FROM rotations WHERE video_id = ?", (vid,))
                if set(now.values()) != {shown}:
                    self._read_again(vid)
            dropped += now
        return dropped

    def _read_again(self, vid: str) -> bool:
        """Every model has to index the video again. Whether one had."""
        self.conn.execute("DELETE FROM model_settings WHERE path IN"
                          " (SELECT path FROM videos WHERE id = ?)", (vid,))
        return self.conn.execute("UPDATE videos SET status = 'pending' WHERE id = ?"
                                 " AND status = 'done'", (vid,)).rowcount > 0

    def pending(
        self, settings: dict | None = None, folder: str | Path | None = None
    ) -> list[sqlite3.Row]:
        """Videos needing work: new, changed, failed last time, or not yet
        indexed by this model under these settings.

        `settings` is what the caller is about to index with; a done video
        whose recorded row for that model differs or is missing comes back
        too, so a geometry change re-indexes without `--reindex`, and going
        back to an earlier model embeds nothing again. Omit it and only new,
        changed and failed videos come back, which is what a caller that is
        not about to index wants. A failed video comes back on every run, so
        retrying it never needs `--reindex`, which would redo the whole
        folder. `folder` limits the answer to videos under it, so indexing
        one folder never touches another.
        """
        prefix = None if folder is None else _prefix(folder)
        if settings is None:
            return [
                row for row in self.conn.execute(
                    "SELECT * FROM videos WHERE status IN ('pending', 'error')"
                    " ORDER BY path")
                if prefix is None or row["path"].startswith(prefix)
            ]
        recorded = {
            r["path"]: r
            for r in self.conn.execute("SELECT * FROM model_settings WHERE backend = ?",
                                       (settings["backend"],))
        }
        return [
            row
            for row in self.conn.execute(
                "SELECT * FROM videos ORDER BY path"
            )
            if (prefix is None or row["path"].startswith(prefix))
            and (row["status"] != "done"
                 or not _settings_match(recorded.get(row["path"]), settings))
        ]

    def why_pending(self, row: sqlite3.Row, settings: dict) -> str:
        """Why `pending(settings)` returned `row`, for the index log."""
        if self.settings_differ(row, settings):
            recorded = self.recorded_settings(row["path"], settings["backend"])
            return "settings differ: " + ", ".join(
                f"{c} {recorded[c]} -> {settings[c]}"
                for c in SETTINGS_COLUMNS if recorded[c] != settings[c])
        unfinished = self.unfinished(row["path"], settings["backend"])
        failed = unfinished and unfinished["error"]
        if failed or row["status"] == "error":
            return f"failed last time ({failed or row['error']})"
        if row["status"] == "pending":
            return "new, changed or turned file, or one whose copy is gone"
        return f"not indexed with {settings['backend']} yet"

    def settings_differ(self, row: sqlite3.Row, settings: dict) -> bool:
        """Whether the model of `settings` holds segments of `row` made under others."""
        recorded = self.recorded_settings(row["path"], settings["backend"])
        return recorded is not None and not _settings_match(recorded, settings)

    def recorded_settings(self, path: str, backend: str) -> sqlite3.Row | None:
        """What `backend` last indexed `path` or an identical file under, or
        None if it has not."""
        return self.conn.execute(
            "SELECT model_settings.* FROM model_settings JOIN videos USING (path)"
            " WHERE model_settings.backend=? AND id=(SELECT id FROM videos WHERE path=?)",
            (backend, path)
        ).fetchone()

    def mark_done(self, path: str, duration: float, settings: dict,
                  unreadable_from: float | None = None, whole: bool = True,
                  damage: Iterable[tuple[float, float]] = ()):
        """`unreadable_from` is the second at which the file breaks off, None
        when no such second is known. `whole` is False when segments are missing
        all the same, and `damage` the places before that which cannot be read.
        All are done: reading an unchanged file again would find the same.

        Identical files share one set of segments, so the settings count for
        each of them that is indexed."""
        now = time.time()
        with self.conn:
            self.conn.execute(
                "UPDATE videos SET status='done', duration=?, backend=?,"
                " indexed_at=?, error=NULL, unreadable_from=? WHERE path=?",
                (duration, settings["backend"], now, unreadable_from, path),
            )
            self.conn.execute(
                "DELETE FROM partly_read WHERE path=?" if whole
                else "INSERT OR IGNORE INTO partly_read VALUES (?)", (path,))
            self.conn.execute("DELETE FROM damaged_places WHERE path=?", (path,))
            self.conn.executemany("INSERT INTO damaged_places VALUES (?, ?, ?)",
                                  [(path, *place) for place in damage])
            self.conn.execute(
                "UPDATE videos SET duration=? WHERE id=(SELECT id FROM videos WHERE path=?)",
                (duration, path))
            self.conn.execute(
                "DELETE FROM unfinished WHERE backend=? AND path IN"
                " (SELECT path FROM videos WHERE id=(SELECT id FROM videos WHERE path=?))",
                (settings["backend"], path))
            self.conn.execute(
                "INSERT OR REPLACE INTO model_settings"
                f" (path, {', '.join(SETTINGS_COLUMNS)}, indexed_at)"
                f" SELECT path, {'?, ' * len(SETTINGS_COLUMNS)}indexed_at FROM videos"
                " WHERE status='done' AND id=(SELECT id FROM videos WHERE path=?)",
                (*(settings[c] for c in SETTINGS_COLUMNS), path),
            )

    def note_length(self, path: str, duration: float):
        """Of a video still to be indexed: on an external drive reading it takes
        about a second, and a run over an archive is started more than once."""
        with self.conn:
            self.conn.execute("UPDATE videos SET duration=? WHERE path=?", (duration, path))

    def mark_error(self, path: str, error: str, backend: str):
        with self.conn:
            self._not_done("path = ?", path, backend, error)

    def add_transcript(self, vid: str, segments: list[tuple[float, float, str]]):
        """Also notes that speech recognition ran: a video in which nobody
        speaks leaves no transcript to show it."""
        with self.conn:
            self.conn.execute("INSERT OR IGNORE INTO transcribed_videos VALUES (?)", (vid,))
            self.conn.execute("DELETE FROM transcripts WHERE video_id=?", (vid,))
            self.conn.executemany(
                "INSERT INTO transcripts (video_id, start, end, text) VALUES (?,?,?,?)",
                [(vid, s, e, t) for s, e, t in segments],
            )

    def speech_failed(self, vid: str, error: str):
        """Of an indexed video, which stays indexed: `not_transcribed` returns
        it, with this `error`, until its speech is stored."""
        with self.conn:
            self.conn.execute("DELETE FROM transcribed_videos WHERE video_id=?", (vid,))
            self.conn.execute("UPDATE videos SET error=? WHERE id=?", (error, vid))

    def not_transcribed(self, folder: str | Path | None = None) -> list[sqlite3.Row]:
        """The indexed videos, or those under folder, that speech recognition
        never ran on."""
        prefix = "" if folder is None else _prefix(folder)
        return [r for r in self.conn.execute(
                    "SELECT * FROM videos WHERE status='done' AND id NOT IN"
                    " (SELECT video_id FROM transcribed_videos) ORDER BY path")
                if r["path"].startswith(prefix)]

    def transcript_between(self, vid: str, t0: float, t1: float) -> str:
        rows = self.conn.execute(
            "SELECT text FROM transcripts WHERE video_id=? AND end>? AND start<?"
            " ORDER BY start",
            (vid, t0, t1),
        ).fetchall()
        return " ".join(r["text"].strip() for r in rows)

    def stats(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT status, COUNT(*) n, COALESCE(SUM(duration),0) dur"
            " FROM videos GROUP BY status"
        ).fetchall()

    def errors(self) -> list[sqlite3.Row]:
        """The videos that failed; with a `backend`, only that model did, and
        another one has indexed them."""
        return self.conn.execute(
            "SELECT path, error, NULL AS backend FROM videos WHERE status='error'"
            " UNION ALL SELECT path, unfinished.error, unfinished.backend"
            " FROM unfinished JOIN videos USING (path)"
            " WHERE status='done' AND unfinished.error IS NOT NULL ORDER BY path"
        ).fetchall()

    def partly_unreadable(self) -> list[sqlite3.Row]:
        """The indexed videos whose file breaks off part-way."""
        return self.conn.execute(
            "SELECT path, duration, unreadable_from FROM videos"
            " WHERE status='done' AND unreadable_from IS NOT NULL ORDER BY path"
        ).fetchall()

    def damaged_places(self) -> list[sqlite3.Row]:
        """The places in the middle of indexed videos that cannot be read."""
        return self.conn.execute(
            "SELECT path, start, damaged_places.end FROM damaged_places JOIN videos USING (path)"
            " WHERE status='done' ORDER BY path, start"
        ).fetchall()

    def video(self, vid: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM videos WHERE id=? OR path=?", (vid, vid)
        ).fetchone()

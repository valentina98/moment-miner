"""The one gate every file the tool writes passes through.

`writable()` allows the data folder and the output folders the user named,
footage folders included, and never lets an existing video be replaced. The
CLI arms it for each command; library code called directly, as the tests do,
runs unguarded.
"""
import csv
import errno
import io
import os
import secrets
import sqlite3
from contextlib import suppress
from pathlib import Path

import click

_data: Path | None = None
_outputs: list[Path] = []


class WriteRefused(click.ClickException):
    pass


def arm(data_dir) -> None:
    global _data
    _data = Path(data_dir).expanduser().resolve()
    _outputs.clear()


def disarm() -> None:
    global _data
    _data = None


def output(folder) -> None:
    """A folder the user named for output."""
    _outputs.append(Path(folder).expanduser().resolve())


def writable(path) -> Path:
    """`path`, unchanged, if the tool may write there; WriteRefused if not."""
    from .hostpaths import on_host
    from .manifest import VIDEO_EXTS

    path = Path(path)
    if _data is None:
        return path
    p = path.expanduser().resolve()
    if p.suffix.lower() in VIDEO_EXTS and p.is_file():
        raise WriteRefused(f"refusing to write {on_host(p)}: an existing video is never replaced.")
    if not any(p.is_relative_to(r) for r in [_data, *_outputs]):
        raise WriteRefused(
            f"refusing to write {on_host(p)}: it is outside the data folder {on_host(_data)} "
            "and every output folder named to this command.")
    return path


def output_folder(folder) -> Path:
    """`folder`, made if it is missing, once it takes a new file; WriteRefused if not."""
    from .hostpaths import on_host

    folder = writable(folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        # mkdir accepts an existing folder that refuses new files. Asked, not
        # tried: a file made and removed would change the folder's time.
        if not os.access(folder, os.W_OK | os.X_OK):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
    except OSError as e:
        raise WriteRefused(f"cannot write to {on_host(folder)}: {e.strerror}; "
                           "name a folder that can be written with -o") from e
    return folder


def write_text(path, text: str) -> None:
    """Write a small file whole: under a hidden name, renamed once complete, so
    a stopped run or a full disk never leaves half of it under its name."""
    from .hostpaths import on_host
    from .manifest import PARTIAL

    # Through a link, so that the file it names is written and the link stays.
    path = writable(path).resolve()
    # A name of its own, so two runs never share one and a long name still fits;
    # "x" refuses a link that is there already.
    part = path.with_name(PARTIAL + secrets.token_hex(4))
    try:
        with part.open("x", newline="", encoding="utf-8") as f:
            f.write(text)
        os.replace(part, path)
    except OSError as e:
        raise WriteRefused(f"cannot write {on_host(path)}: {e.strerror}") from e
    finally:
        # Gone after a rename; in a folder that cannot be written this fails too.
        with suppress(OSError):
            part.unlink()


def write_csv(path, columns: list[str], rows: list[dict]) -> None:
    text = io.StringIO()
    w = csv.DictWriter(text, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    write_text(path, text.getvalue())


def check_database(conn: sqlite3.Connection) -> None:
    """Raises sqlite3.Error when a row could not be stored through `conn`.

    Creating a table that exists writes nothing, so a read-only file opens
    without complaint. This writes the file's header back unchanged: it has to
    touch a page, because SQLite makes its journal only then, and that is what
    a read-only folder refuses.
    """
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    with conn:
        conn.execute(f"PRAGMA user_version = {version}")


class Lock:
    """Held by the one command that may do one kind of work in a data folder.

    SQLite's lock on an empty file: it goes with the process, however that
    ends, and works wherever the databases beside it do. Where the file cannot
    be made, as in a read-only folder, the command runs without the lock."""

    def __init__(self, data_dir, name: str):
        self.path = writable(Path(data_dir) / f"{name}.lock")
        self.conn = None

    def take(self) -> bool:
        """False while another command holds it."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(self.path, timeout=0, isolation_level=None)
            # A kill would leave a journal beside the file.
            self.conn.execute("PRAGMA journal_mode = OFF")
            self.conn.execute("BEGIN EXCLUSIVE")
        except (OSError, sqlite3.Error) as e:
            self.release()
            return getattr(e, "sqlite_errorcode", None) != sqlite3.SQLITE_BUSY
        return True

    def release(self) -> None:
        if self.conn:
            self.conn.close()
            self.conn = None

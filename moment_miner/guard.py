"""The one gate every file the tool writes passes through.

`writable()` allows the data folder and the output folders the user named,
footage folders included, and never lets an existing video be replaced. The
CLI arms it for each command; library code called directly, as the tests do,
runs unguarded.
"""
import errno
import os
import sqlite3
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

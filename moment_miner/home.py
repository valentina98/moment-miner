"""The folder that holds everything the tool keeps, picked by the user at the first start."""
import os
import sys
import tempfile
from pathlib import Path

import click


def _own() -> Path:
    return Path("~/.mm_data").expanduser()


def choice_file() -> Path:
    """The file with the user's pick, one line of text, which `make` reads too."""
    base = os.environ.get("APPDATA" if os.name == "nt" else "XDG_CONFIG_HOME")
    return Path(base or "~/.config").expanduser() / "moment-miner" / "data-folder"


def _picked(file: Path) -> str:
    """The folder in the file; none when the file is not there or was emptied."""
    try:
        return file.read_text(encoding="utf-8-sig").strip(" \t\r\n\"'")
    except FileNotFoundError:
        return ""
    except UnicodeDecodeError as e:
        raise click.ClickException(f"cannot read {file}: save it as text in UTF-8, "
                                   "with nothing but the folder in it") from e


def _whole(folder: str) -> Path:
    try:
        return Path(folder).expanduser()
    except RuntimeError as e:  # `~name` without such a user
        raise click.UsageError(f"{folder}: a path in your own folder begins with ~/") from e


def data_folder(asks: bool = True) -> Path:
    """The folder picked before, or the pick of somebody who sits at the terminal
    and has not been asked; `asks` False only names it, for what needs no folder."""
    file = choice_file()
    # A link was made by hand, often to another drive, so it is a pick as well.
    if picked := _picked(file) or (str(_own()) if _own().is_symlink() else ""):
        folder = _whole(picked)
        # Made anew, it would be an empty index in the place of the user's.
        if asks and not folder.is_dir():
            raise click.ClickException(
                f"the folder for the index and the clips is not there: \"{folder}\". Connect its "
                f"drive, or write another folder into {file}, or name one with `mm --data-dir`.")
        return folder
    if not asks or _own().exists() or not sys.stdin.isatty():
        return _own()
    click.echo("Moment Miner keeps its index, the captions and the clips it cuts in one folder.\n"
               "Best is one on the drive that holds your videos: it works on another computer too,\n"
               "and on Windows LosslessCut opens a project only from the drive of its video.",
               err=True)
    folder = click.prompt("Folder", default=str(_own()), value_proc=_usable, err=True)
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(f"{folder}\n", encoding="utf-8")
    except OSError as e:
        raise click.ClickException(f"cannot store the answer in {file}: {e.strerror}. Name the "
                                   f"folder with `mm --data-dir \"{folder}\"`") from e
    click.echo(f"The folder is {folder}. To change it, edit {file}.\n", err=True)
    return folder


def _usable(answer) -> Path:
    # Windows copies a path with quotation marks around it.
    folder = _whole(str(answer).strip(" \t\"'") or str(_own())).absolute()
    # Without its drive a mount point is an empty folder, which would pass for the picked one.
    if os.path.ismount(folder):
        folder /= "moment-miner"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder):
            pass
    except OSError as e:
        raise click.UsageError(f"cannot write to {folder}: {e.strerror}") from e
    return folder

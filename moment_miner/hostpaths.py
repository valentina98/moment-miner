import os
import re
from pathlib import Path

import click
import pathspec


def _pairs() -> list[tuple[str, str]]:
    return [(inside, outside) for inside, _, outside in
            (pair.partition("=") for pair in
             # Each pair starts with a container path; a folder's name may hold a `;`.
             filter(None, re.split(";(?=/)", os.environ.get("MM_HOST_PATHS", ""))))]


def on_host(path: str | Path) -> str:
    """`path` as the host sees it, from MM_HOST_PATHS (`/videos=/;/data=/host/dir`).
    `make` mounts a footage folder at /videos plus its own path, and mm.cmd at
    /videos/D for a drive D:, so one index can hold several folders.

    LosslessCut runs on the host, so a project written in a container must
    name its video relative to where both files sit there. And a folder
    mounted twice, as footage and as output, is one place only by host path.
    """
    if os.name != "nt" and re.match(r"[A-Za-z]:\\|\\\\", str(path)):  # in an index made on Windows
        return str(path)
    path = os.path.abspath(path)
    for inside, outside in _pairs():
        if Path(path).is_relative_to(inside):
            return os.path.normpath(os.path.join(outside, os.path.relpath(path, inside)))
    return path


def in_container(path: str | Path) -> str:
    """The reverse of `on_host`: a host path given to a command in a
    container, as the container sees it. Anything else is returned as is.

    The deepest mount wins, so an output folder inside the footage maps to
    its own writable mount, not into the read-only footage."""
    path = str(path)
    if re.match(r"[A-Za-z]:\\", path):  # as Windows Explorer copies it
        path = path.replace("\\", "/")
    path = os.path.normpath(os.path.expanduser(path))
    if path in dict(_pairs()):  # a mount itself, such as the /data that the image names
        return path
    matches = [(inside, outside) for inside, outside in _pairs()
               if outside and Path(path).is_relative_to(outside)]
    if not matches:
        return path
    inside, outside = max(matches, key=lambda m: len(m[1]))
    found = os.path.join(inside, os.path.relpath(path, outside))
    # Every path is under `/`, one of the container's own too, such as /data/labels.csv.
    if outside == "/" and not os.path.exists(found) and (
            os.path.exists(path) or any(Path(path).is_relative_to(place) for place, _ in _pairs())):
        return path
    # A host folder can itself be named /videos: then /videos/videos/a.mp4 is a container's path.
    if Path(path).is_relative_to(inside) and os.path.exists(path) and not os.path.exists(found):
        return path
    return found


def gitignore(patterns) -> pathspec.GitIgnoreSpec:
    """The user's `patterns` in .gitignore syntax, where a backslash is an escape:
    in a Windows path it stands for `/`."""
    return pathspec.GitIgnoreSpec.from_lines(
        p.replace("\\", "/") if os.sep == "\\" or re.match(r"[A-Za-z]:\\", p) else p
        for p in patterns)


class UserPath(click.Path):
    """A path option or argument that also takes the user's own host path in
    Docker, so a command takes the same paths it prints."""

    def convert(self, value, param, ctx):
        path = in_container(value)
        try:
            return super().convert(path, param, ctx)
        except click.BadParameter as e:
            self.fail(e.message.replace(path, str(value)), param, ctx)

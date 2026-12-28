"""Profiles: the defaults of each command's options for one kind of footage.

A profile is a YAML file with one section per command, its keys that
command's long option names as `--help` shows them, without the dashes:

    caption:
      caption-prompt: parkour
    annotate:
      template: parkour

`--profile NAME` on any command applies that command's section as the
defaults of its options: an option typed on the command line still wins, and
without `--profile` the built-in defaults apply. NAME is looked up in
`<data-dir>/profiles/NAME.yaml`, then among the shipped profiles; a path to
a `.yaml` file works too. Keys never go into a profile.

`<data-dir>/config.yaml` has the same format and applies to every command
without being named; a profile wins over it, and only the videos that
`shorten` protects add up. In both, the section `all` holds the `backend` of
every command that has one.
"""

import os
from importlib.resources import files as pkg_files
from pathlib import Path

import yaml

from .hostpaths import in_container


CONFIG = "config.yaml"
ALL = "all"


def profile_names() -> list[str]:
    tdir = pkg_files("moment_miner") / "templates"
    return sorted(f.name[len("profile_"):-len(".yaml")]
                  for f in tdir.iterdir() if f.name.startswith("profile_"))


def all_profile_names(data_dir: str | Path) -> list[str]:
    """Every profile `--profile all` stands for: the shipped ones and the user's own."""
    own = Path(data_dir) / "profiles"
    return sorted({*profile_names(), *(f.stem for f in own.glob("*.yaml"))})


def find_profile(name_or_path: str, data_dir: str | Path):
    """The file a profile name or path stands for, the user's own first."""
    if Path(name_or_path).suffix in (".yaml", ".yml"):
        path = Path(in_container(name_or_path))
        if path.is_file():
            return path
        raise ValueError(f"no profile file at {name_or_path}")
    own = Path(data_dir) / "profiles" / f"{name_or_path}.yaml"
    if own.is_file():
        return own
    shipped = pkg_files("moment_miner") / "templates" / f"profile_{name_or_path}.yaml"
    if shipped.is_file():
        return shipped
    raise ValueError(f"unknown profile {name_or_path!r}: not in {own.parent}, and the shipped "
                     f"ones are {', '.join(profile_names())}; or give a .yaml path")


def load_profile(name_or_path: str, data_dir: str | Path) -> dict[str, dict]:
    """Section per command -> {option name: value}, as written in the file."""
    return _load(find_profile(name_or_path, data_dir), f"profile {name_or_path!r}")


def load_config(data_dir: str | Path) -> dict[str, dict]:
    """The same of the data folder's own file, empty when there is none."""
    source = Path(data_dir) / CONFIG
    # Not is_file: a link that leads nowhere, as one can in a container, is a mistake too.
    return _load(source, "the file") if os.path.lexists(source) else {}


class _Once(yaml.SafeLoader):
    """YAML itself keeps the last of two sections with one name, and drops the
    first without a word."""

    def construct_mapping(self, node, deep=False):
        names = [str(key.value) for key, _ in node.value]
        if twice := sorted({n for n in names if names.count(n) > 1}):
            raise yaml.YAMLError(f"{', '.join(twice)} is there twice; put both together")
        return super().construct_mapping(node, deep)


def _load(source, what: str) -> dict[str, dict]:
    try:
        data = yaml.load(source.read_text(encoding="utf-8-sig"), _Once)
    except UnicodeDecodeError as e:
        raise ValueError(f"{what} is not in UTF-8: {e}") from e
    except yaml.YAMLError as e:
        raise ValueError(f"{what} is not valid YAML: {e}") from e
    if data is None:
        return {}
    # A section of which every line is commented out holds nothing.
    data = {k: {} if v is None else v for k, v in data.items()} if isinstance(data, dict) else data
    if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
        raise ValueError(f"{what}: expected one section per command, "
                         "each mapping option names to values")
    return data

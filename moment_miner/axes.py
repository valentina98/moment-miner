"""The axes a caption can have, its parts such as `action` and `light`, and the
prompts that ask for them.

Both are defined in `templates/axes.yaml`, and the `axes.yaml` of a data folder
adds to them or replaces them entry by entry. The prompt, the reading of the
reply, the storage and the search all follow the same definitions, so footage
that needs another axis needs an entry in that file and no code.
"""

import re
from collections import Counter
from importlib.resources import files as pkg_files
from pathlib import Path

import click
import yaml

from .hostpaths import in_container, on_host

AXES_FILE = "axes.yaml"
DEFAULT_PROMPT = "general"
UNKNOWN = "unclear"
# The share of a video's captions that has to agree on a `per-clip` value. In
# takes from one place the light flickered between two guesses at 82% and
# changed with the clouds at 64%.
# revisit: the first captioned film with several places
SETTLED = 0.8
# What a prompt has the model answer when an axis does not apply to the segment
# (no named move in it). Search stores that as an empty value: the word would be
# shown in every such hit and matched by a query that holds it.
ABSENT = "none"
# The other fields of a caption and of a segment, and the other options of
# `mm search`, which an axis stands beside.
TAKEN = {"id", "video_id", "path", "t0", "t1", "text", "vector", "motion", "caption", "model",
         "written", "example", "backend", "json", "k", "output", "pad", "static", "moving",
         "rerank", "profile", "help"}
# YAML reads these four as true or false.
QUOTES = "yes, no, on and off need quotes"
NUMBERS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


class Axes:
    """The definitions that hold in one data folder; without one, the shipped."""

    def __init__(self, data_dir: str | Path | None = None):
        self._templates = pkg_files("moment_miner") / "templates"
        self.defined: dict[str, dict] = {}
        self.prompts: dict[str, list[str]] = {}
        self._add(self._templates / AXES_FILE)
        if data_dir is not None and (own := Path(data_dir) / AXES_FILE).is_file():
            self._add(own)

    def _add(self, file) -> None:
        try:
            axes, prompts = _read(file)
            self.defined.update(axes)
            self.prompts.update(prompts)
            for asked in self.prompts.values():
                self._checked(asked)
        except (OSError, ValueError, yaml.YAMLError) as e:
            raise click.ClickException(f"{on_host(file)}: {' '.join(str(e).split())}") from e

    def _checked(self, asked) -> tuple[str, ...]:
        wrong = [a for a in asked if a not in self.defined] + [
            f"{a} twice" for a in dict.fromkeys(asked) if asked.count(a) > 1] + [
            f"{a} before the last place" for a in asked[:-1] if "list" in self.defined.get(a, {})]
        if wrong or not asked:
            raise ValueError(f"the caption prompt asks {', '.join(wrong) or 'no axis'}; it can ask "
                             f"{', '.join(self.defined)}, each once, and a list goes last, because "
                             "it takes the rest of the comma-separated reply")
        return tuple(asked)

    def asked(self, prompt: str) -> tuple[str, ...]:
        """The axes a prompt asks, in its order, from its `- axis:` lines."""
        return self._checked(re.findall(r"^- ([^\s:]+):", prompt, re.M))

    def _line(self, axis: str) -> str:
        d = self.defined[axis]
        words = d.get("text") or d.get("list") or f"one of: {', '.join(d['values'])}."
        return f"- {axis}: {' '.join(words.split())}"

    def prompt(self, name_or_path: str = DEFAULT_PROMPT) -> str:
        """A prompt of axes.yaml by its name, or any file by path."""
        # A name wins over a file of that name in the working folder, so the
        # default prompt, which fixes what every search reads, cannot change
        # with where the command runs; `./general` names such a file.
        if name_or_path in self.prompts:
            asked = self.prompts[name_or_path]
            count = NUMBERS[len(asked)] if len(asked) < len(NUMBERS) else str(len(asked))
            text = _strip_comments((self._templates / "caption.txt").read_text(encoding="utf-8"))
            text = text.replace("{count}", count).replace(
                "{axes}", "\n".join(self._line(a) for a in asked))
        else:
            path = Path(in_container(name_or_path))
            if not path.is_file():
                raise ValueError(f"unknown caption prompt: {name_or_path!r} "
                                 f"(one of {', '.join(self.prompts)}, or a file path)")
            text = _strip_comments(path.read_text(encoding="utf-8"))
        # Filled in once here, so a brace the prompt did not mean as a placeholder
        # is refused before any still is made or any caption paid for.
        try:
            text.format(n=0, span=0.0)
        except KeyError as e:
            bad = f"the placeholder {{{' '.join(str(e.args[0]).split())}}}"
        except (IndexError, AttributeError, TypeError, ValueError) as e:
            bad = f"braces that are not a placeholder ({' '.join(str(e).split())})"
        else:
            return text
        raise ValueError(f"caption prompt {name_or_path!r} holds {bad}; only {{n}} and {{span}} "
                         "are filled in, so write a literal brace as {{ or }}")

    def profile_axes(self, prompt: str | None = None) -> tuple[str, ...]:
        """The axes a prompt asks beyond the default prompt's; with no prompt,
        every axis the default prompt does not ask.

        The default prompt's axes are what every video has, whatever it was
        captioned with, so a search over them alone returns the same results
        with or without a profile. An axis only a profile's prompt asks is
        searched when that profile is named.
        """
        asked = self.defined if prompt is None else self.asked(self.prompt(prompt))
        return tuple(a for a in asked if a not in self.prompts[DEFAULT_PROMPT])

    def search_fields(self, values: dict[str, str]) -> tuple[str, dict[str, str]]:
        """A caption as search stores it: the default prompt's axes joined into
        one text, and every axis under its own name."""
        own = self.profile_axes()
        values = {a: v for a, v in values.items() if v.strip(" .").lower() != ABSENT}
        return (self.joined({a: v for a, v in values.items() if a not in own}),
                {a: values.get(a, "") for a in self.defined})

    def joined(self, values: dict[str, str]) -> str:
        """The one-line form a person reads."""
        return ", ".join(values[a] for a in self.defined if values.get(a))

    def split(self, axis: str, value: str) -> list[str]:
        """The rows a value is stored in: one per item of a list, none for an
        empty value."""
        items = value.split(",") if "list" in self.defined.get(axis, {}) else [value]
        return [i.strip() for i in items if i.strip()]

    def held(self, axis: str, value: str) -> str:
        """`value`, or the one it stands for when the axis has a closed set.
        Models drop half of `dusk/dawn` and invent neighbours like `daylight`;
        a filter cannot afford either."""
        values = self.defined.get(axis, {}).get("values")
        if not values:
            return value
        # In the last place of a prompt the value is the rest of the reply.
        v = value.split(",")[0].strip(" .").lower()
        same = [x for x in values if x.lower() == v]
        return next(iter(same + [x for x in values if v and v in x.lower()]), UNKNOWN)

    def values(self, axis: str) -> list[str]:
        """The closed set of an axis that a segment can hold in the index."""
        return [v for v in self.defined[axis].get("values", ()) if v != ABSENT]

    def holds(self, axis: str, words: str) -> str:
        """The condition, for the index, that an axis holds `words`: whole words,
        so that "man" is not found in "woman"."""
        if not words.strip():
            raise ValueError(f"{axis!r} needs a word to look for")
        phrase = r"(?i)(^|\W)" + r"\s+".join(map(re.escape, words.split())) + r"(\W|$)"
        values = self.values(axis)
        if values and not any(re.search(phrase, v) for v in values):
            raise ValueError(f"{axis!r} is one of {', '.join(values)}, not {words!r}")
        # Quoted, because an axis may have the name of an SQL word.
        return "regexp_like(`{}`, '{}')".format(axis, phrase.replace("'", "''"))

    def settled(self, rows: list[dict]) -> dict[str, str]:
        """The `per-clip` values that nearly all captions of one video agree on;
        an axis they disagree on is left out, because a film can have several
        places. `unclear` is an abstention, not another value."""
        out = {}
        for axis in (a for a, d in self.defined.items() if d.get("per-clip")):
            counts = Counter(r[axis] for r in rows if r.get(axis) and r[axis] != UNKNOWN)
            for value, n in counts.most_common(1):
                if n >= SETTLED * counts.total():
                    out[axis] = value
        return out


def _strip_comments(text: str) -> str:
    """`#` lines carry why a prompt is worded as it is; the model never sees them."""
    return "".join(l for l in text.splitlines(True) if not l.startswith("#")).lstrip()


def _read(file) -> tuple[dict[str, dict], dict[str, list[str]]]:
    """The two sections of an axes.yaml. ValueError names the entry that a
    person wrote wrongly."""
    data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict) or set(data) - {"axes", "prompts"} or not all(
            isinstance(v or {}, dict) for v in data.values()):
        raise ValueError("expected the sections `axes` and `prompts`, each mapping names to entries")
    axes, prompts = data.get("axes") or {}, data.get("prompts") or {}
    for name, axis in axes.items():
        # Also a column of the index, and what the prompt's `- axis:` line holds.
        if not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9_]*", name) or name in TAKEN:
            raise ValueError(f"axis {name!r} needs another name, of lowercase letters, digits and `_`, "
                             "that is no option of `mm search` and no other field of the index; "
                             + QUOTES)
        if not _is_axis(axis):
            raise ValueError(
                f"axis {name!r} takes one of `text: words`, `list: words` and `values: [a, b]`, "
                "each value a text without a comma, and `per-clip: true` beside `text` or `values`; "
                + QUOTES)
    for name, asked in prompts.items():
        if not isinstance(name, str) or not isinstance(asked, list) or not all(
                isinstance(a, str) for a in asked):
            raise ValueError(f"prompt {name!r} takes a list of axes: [action, who]")
    return axes, prompts


def _is_axis(axis) -> bool:
    if not isinstance(axis, dict) or not isinstance(axis.get("per-clip", False), bool):
        return False
    [kind, words], *more = [i for i in axis.items() if i[0] != "per-clip"] or [("", "")]
    if more or (kind == "list" and axis.get("per-clip")):
        return False
    if kind == "values":
        return bool(words) and isinstance(words, list) and all(
            isinstance(w, str) and w.strip() and "," not in w for w in words)
    return kind in ("text", "list") and isinstance(words, str) and bool(words.strip())

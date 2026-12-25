"""Caption backends: one sentence of searchable text per segment.

Captions are appended to the `text` column that the transcript already fills
(store.py:7), which carries the FTS index (store.py:52) that search.py fuses
with vision ranking. Most of this footage is silent, so without captions the
text half of the fusion contributes nothing.

Captions are indexed content, never ground truth: a caption written by a model
and scored against a label written by the same model measures agreement, not
accuracy. See docs/captions.md.
"""

import base64
import contextlib
import io
import json
import math
import os
import re
import sqlite3
import time
from abc import ABC, abstractmethod
from collections import Counter
from datetime import date
from importlib.resources import files as pkg_files
from pathlib import Path

import click
import numpy as np

from .guard import check_database, writable, write_csv
from .hostpaths import in_container, on_host

# Stills sit at the centres of equal slices of a segment, in time order, so the
# model can say what changes rather than describe one instant. A slice's centre
# stands for the whole slice, and the last one still falls in the final second,
# where in this footage the trick lands and recording stops. A rate rather than
# a count, so a shorter last window gets fewer stills instead of the same ones
# crowded together. One a second by default: on the 12 eval labels, 2 / 4 / 8
# stills per 8 s window gave MRR 0.51 / 0.56 / 0.62 (#64).
DEFAULT_STILLS_PER_SECOND = 1.0
# The longer side of a still as sent; a larger frame is shrunk to it.
MAX_STILL_SIDE = 640

# Every axis a prompt may ask, in the order a caption is read. Every prompt asks
# the same core (action, who, scene, light) so those mean the same on all
# footage; a profile's prompt adds its own axes. A prompt names what it asks in
# its `- axis:` lines, and the last one takes the rest of a comma-separated
# reply, so a list axis goes last.
AXES = ("action", "who", "scene", "light", "things", "move")
# Those whose value is a comma-separated list, stored as one row per item.
LIST_AXES = ("things",)
UNKNOWN = "unclear"
# What a profile's prompt has the model answer when its axis does not apply to
# the segment (no named move in it). Search stores that as an empty value: the
# word would be shown in every such hit and matched by a query that holds it.
ABSENT = "none"
# Closed set: light is a filter, and a filter with synonyms in it misses rows.
LIGHTS = ("sunny", "overcast", "golden hour", "dusk/dawn", "night", "floodlit",
          "indoors")

DEFAULT_PROMPT = "general"

# Seconds one caption request may take before it fails, the same limit as the
# ranker's call (rankers.py). A caption takes ~3 s; the SDK's own default is
# 600 s, retried twice, so a hung request stalled a pass for 30 minutes. A
# failed request fails its video, and the next pass buys only what is missing.
REQUEST_TIMEOUT_S = 60.0
# Claude 5 models think before they answer unless told not to, and the output
# limit covers that thinking as well as the reply. Thinking stays at the
# model's own default: on the same 30 segments Haiku 5.5 lost `light` in 13
# captions at effort low and in 6 with thinking off, and in none at the
# default, which spent ~430 output tokens a caption (docs/captions.md). The
# limit only caps what one reply may cost, so it is set well above that.
# revisit: a caption request still cut off at this limit
THINKING_ROOM = 8192
# A request in a Message Batch costs half, tokens in and out.
# https://platform.claude.com/docs/en/build-with-claude/batch-processing#pricing
BATCH_SHARE = 0.5
# Seconds the upload of one batch may take; a slow line needs minutes for the
# 64 MB one may hold (batches.py).
UPLOAD_TIMEOUT_S = 900.0
# How often a batch is sent when the API is too busy to take it, and the
# seconds in between.
SEND_TRIES = 10
SEND_AGAIN_S = 60.0
CONSOLE_BATCHES = "https://platform.claude.com/workspaces/default/messages/batches"
CANCELED = "canceled"  # The API's word for a request of a batch someone stopped.
# What an API error says when no request can succeed until someone pays or a
# limit resets; a 402 always means that. A spend limit set in the Console and
# used-up credits have no documented error code, so their wording is all that
# tells them from a request the API rejected. The monthly caps are 429s whose
# code tells them from a rate limit.
# https://platform.claude.com/docs/en/api/rate-limits
OUT_OF_FUNDS = ("You have reached your specified API usage limits",
                "You have reached your specified workspace API usage limits",
                "Your credit balance is too low",
                "enforced_spend_limit_reached", "contract_spend_limit_reached")
# Dollars per million input and output tokens, read 2026-12-22 from
# https://platform.claude.com/docs/en/about-claude/pricing
# A model missing here is refused: its spending could not be held to a budget.
# revisit: Anthropic changes a price or releases a model
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1, 5),
    "claude-sonnet-5-6": (2, 10),
    "claude-sonnet-5-5": (2, 10),
    "claude-sonnet-5": (2, 10),
    "claude-sonnet-4-6": (3, 15),
    "claude-opus-5-6": (4, 20),
    "claude-opus-5-5": (4, 20),
    "claude-opus-5": (5, 25),
    "claude-opus-4-8": (5, 25),
    "claude-opus-4-7": (5, 25),
    "claude-opus-4-6": (5, 25),
    "claude-opus-4-5": (5, 25),
    "claude-fable-5-2": (8, 40),
    "claude-fable-5-1": (10, 50),
    "claude-fable-5": (10, 50),
}
# What a request costs, reply included, when its prompt is over this length.
LONG_PROMPT_TOKENS = 100_000
LONG_PROMPT_PRICES = {"claude-haiku-5-5": (0.50, 2.50)}


def model_price(model: str, input_tokens: int = 0) -> tuple[float, float] | None:
    """Dollars per million input and output tokens for a request of this
    length, or None for a model whose price is not known."""
    name = re.sub(r"-\d{8}$", "", model)  # a dated id is the same model
    if input_tokens > LONG_PROMPT_TOKENS and name in LONG_PROMPT_PRICES:
        return LONG_PROMPT_PRICES[name]
    return PRICES.get(name)


def prompt_axes(prompt: str) -> tuple[str, ...]:
    """The axes a prompt asks, in its order, from its `- axis:` lines."""
    asked = tuple(re.findall(r"^- ([^\s:]+):", prompt, re.M))
    wrong = [a for a in asked if a not in AXES] + [
        f"{a} twice" for a in dict.fromkeys(asked) if asked.count(a) > 1]
    if wrong or not asked:
        raise ValueError(f"the caption prompt asks {', '.join(wrong) or 'no axis'}; "
                         f"each `- axis:` line must name one of {', '.join(AXES)}, once")
    return asked


def _fields(reply: str, asked: tuple[str, ...]) -> dict:
    """A model's reply -> the values it holds, by axis; a short reply holds fewer."""
    text = reply.strip()
    # The shipped prompts ask for the comma form, not JSON, because the format
    # changes what the model writes: with identical rules, a JSON value came
    # back as a descriptive phrase ("person vaulting over a rail") on 9 of 131
    # segments, and a comma-separated label on 0 of 131. JSON is still accepted
    # because a model that volunteers it should not be a parse failure, and
    # because models fence it in ```json blocks unprompted — so take the
    # outermost braces rather than trusting the reply to start with one.
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            got = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            got = {}
    else:
        parts = [p.strip() for p in text.split(",")]
        if len(parts) > len(asked):
            parts = parts[:len(asked) - 1] + [", ".join(parts[len(asked) - 1:])]
        got = dict(zip(asked, parts))
    return got


def fills_axes(reply: str, asked: tuple[str, ...]) -> bool:
    """Whether a reply holds a value for every asked axis -- its format, not its
    content: an "unclear" the model wrote counts as filled."""
    got = _fields(reply, asked)
    return all(str(got.get(a) or "").strip() for a in asked)


def parse_axes(reply: str, asked: tuple[str, ...]) -> dict[str, str]:
    """A model's reply -> a value for every asked axis, never empty.

    The shipped prompts ask for one comma-separated line, read positionally:
    a comma inside a value shifts everything after it, except in the last
    asked axis, which takes the rest of the line. JSON is read by key.
    """
    got = _fields(reply, asked)
    # A volunteered JSON reply gives a list axis as an array.
    got = {a: ", ".join(map(str, v)) if isinstance(v, list) else v for a, v in got.items()}
    axes = {a: str(got.get(a) or UNKNOWN).strip() or UNKNOWN for a in asked}
    if "light" in asked:
        axes["light"] = _light(axes["light"])
    return axes


def _light(value: str) -> str:
    """Hold `light` to its enum. Models drop half of `dusk/dawn` and invent
    neighbours like `daylight`; a filter cannot afford either."""
    v = value.strip().lower()
    if v in LIGHTS:
        return v
    return next((L for L in LIGHTS if v and (v in L or L.startswith(v))), UNKNOWN)


# Axes that are a property of the clip, not of the window: a take does not
# change its lighting, and it rarely changes location. Asking per window means
# re-guessing a constant, and the guesses disagreed on 3 of 15 clips.
CLIP_AXES = ("scene", "light")


def vote_clip_axes(rows: list[dict]) -> dict[str, str]:
    """The value each clip-level axis should carry, by plurality of its windows.

    `unclear` never wins: it is an abstention, so it is only the answer when a
    clip has nothing else to offer.
    """
    out = {}
    for axis in CLIP_AXES:
        counts = Counter(r[axis] for r in rows if r.get(axis) and r[axis] != UNKNOWN)
        asked = any(r.get(axis) for r in rows)
        out[axis] = counts.most_common(1)[0][0] if counts else (UNKNOWN if asked else "")
    return out


def joined(axes: dict[str, str]) -> str:
    """The one-line form a person reads."""
    return ", ".join(axes[a] for a in AXES if axes.get(a))


def profile_axes(prompt: str | None = None) -> tuple[str, ...]:
    """The axes a prompt asks beyond the default prompt's; with no prompt,
    every axis the default prompt does not ask.

    The default prompt's axes are what every video has, whatever it was
    captioned with, so a search over them alone returns the same results
    with or without a profile. An axis only a profile's prompt asks is
    searched when that profile is named.
    """
    core = prompt_axes(load_prompt(DEFAULT_PROMPT))
    asked = AXES if prompt is None else prompt_axes(load_prompt(prompt))
    return tuple(a for a in asked if a not in core)


def search_fields(axes: dict[str, str]) -> tuple[str, dict[str, str]]:
    """A caption as search stores it: the default prompt's axes joined into
    one text, and each profile axis under its own name."""
    own = profile_axes()
    return (", ".join(axes[a] for a in AXES if a not in own and axes.get(a)),
            {a: "" if axes.get(a, "").strip().lower() == ABSENT else axes.get(a, "") for a in own})


def prompt_names() -> list[str]:
    tdir = pkg_files("moment_miner") / "templates"
    return sorted(f.name[len("caption_"):-len(".txt")]
                  for f in tdir.iterdir() if f.name.startswith("caption_"))


def _strip_comments(text: str) -> str:
    """`#` lines carry why a prompt is worded as it is; the model never sees them."""
    return "".join(l for l in text.splitlines(True) if not l.startswith("#")).lstrip()


def load_prompt(name_or_path: str = DEFAULT_PROMPT) -> str:
    """A shipped prompt by name, or any file by path.

    The prompt is a template, not a constant: what a caption names decides
    what can be searched, and that differs per corpus. `general` is the one
    to copy when writing your own.
    """
    # A shipped name wins over a file of that name in the working folder, so
    # the default prompt, which fixes the index's columns, cannot change with
    # where the command runs; `./general` names such a file.
    if name_or_path in prompt_names():
        path = pkg_files("moment_miner") / "templates" / f"caption_{name_or_path}.txt"
    else:
        path = Path(in_container(name_or_path))
        if not path.is_file():
            raise ValueError(f"unknown caption prompt: {name_or_path!r} "
                             f"(shipped: {', '.join(prompt_names())}, or give a file path)")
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



class MissingCaptionCredentials(RuntimeError):
    """No request can be paid for: no key is set, spending was not allowed, the
    model's price is not known, the budget is spent, the API refused the key,
    or its credits or a spend limit ran out."""


class BatchNotFound(RuntimeError):
    """The key in use cannot see the batch."""


class CaptionBackend(ABC):
    """Turns one segment's frames into one line of searchable text."""

    name: str
    # Replies that still missed an axis after a retry, over the backend's life.
    unfilled: int = 0
    # What the replies cost, over the backend's life, and the tokens this model used.
    spent_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0

    @abstractmethod
    def caption(self, frames: np.ndarray, span: float) -> dict[str, str]:
        """(k, h, w, 3) uint8 stills of one segment -> one value per axis."""

    def ask(self, images: list[np.ndarray], text: str, max_tokens: int) -> str:
        """Any images and a question -> the reply's text, for a pass that is
        not one caption per segment (`mm mark`). It does not look at the budget:
        the pass calls `preflight` where stopping loses no answer paid for."""
        raise NotImplementedError(f"{self.name} cannot answer a question about images")

    def preflight(self) -> None:
        """Raise MissingCaptionCredentials when the next request could not be
        paid for, so a pass can ask before it decodes any still."""


class MockCaptionBackend(CaptionBackend):
    """Deterministic, no network. The backend tests and `make test` use this."""

    name = "mock"

    def caption(self, frames: np.ndarray, span: float) -> dict[str, str]:
        return {"action": f"mock caption of {len(frames)} frames",
                "who": "one person", "scene": f"over {span:.1f}s", "light": "daylight",
                "things": "mock things"}

    def ask(self, images: list[np.ndarray], text: str, max_tokens: int) -> str:
        # Keeps every odd-numbered still the question counts, so tests can
        # tell which segments a reply marks.
        n = int(re.search(r"(\d+) stills", text).group(1))
        return ", ".join(str(k) for k in range(1, n + 1, 2))


def still_times(t0: float, t1: float,
                rate: float = DEFAULT_STILLS_PER_SECOND) -> list[float]:
    """When to take a segment's stills: `rate` a second and at least one, each
    at the centre of an equal slice of [t0, t1]."""
    n = max(1, int((t1 - t0) * rate + 0.5))  # half up: round() halves to even
    return [t0 + (i + 0.5) * (t1 - t0) / n for i in range(n)]


def _encode(frame: np.ndarray) -> str:
    from PIL import Image

    img = Image.fromarray(frame)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.standard_b64encode(buf.getvalue()).decode()


def _message(images, text: str) -> list[dict]:
    return [*({"type": "image",
               "source": {"type": "base64", "media_type": "image/jpeg", "data": _encode(im)}}
              for im in images),
            {"type": "text", "text": text}]


def reply_text(response) -> str:
    return " ".join(b.text.strip() for b in response.content if b.type == "text").strip()


def caption_values(text: str, axes: tuple[str, ...]) -> dict[str, str]:
    # A label is not a sentence, so each value's first character is
    # lowercased here rather than asked for in the prompt: normalising in
    # code is the same for every backend and cannot drift between runs.
    return {a: v[:1].lower() + v[1:] for a, v in parse_axes(text, axes).items()}


def spending_allowed(allow_paid: bool, paid_budget_usd: float | None) -> bool:
    return allow_paid and paid_budget_usd is not None and 0 < paid_budget_usd < math.inf


def resolve_api_key(env=None, *, allow_paid: bool = False,
                    paid_budget_usd: float | None = None) -> str:
    """ANTHROPIC_API_KEY, once the caller has allowed spending and capped it.

    A key alone is not consent: it may be exported for another tool, and the
    Makefile passes it into the container.

    This only checks that a budget was given; ClaudeCaptionBackend counts what
    the replies cost and stops at it.
    """
    key = (os.environ if env is None else env).get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        raise MissingCaptionCredentials(
            "no ANTHROPIC_API_KEY: export it, or put it in .env for `make`. Only the paid "
            "commands need it; indexing and a plain search do not.")
    if not spending_allowed(allow_paid, paid_budget_usd):
        raise MissingCaptionCredentials(
            "a Claude model spends money on ANTHROPIC_API_KEY, so it needs --allow-paid "
            "AND a --paid-budget-usd above 0 (got "
            f"allow_paid={allow_paid!r}, paid_budget_usd={paid_budget_usd!r}).")
    return key


class ClaudeCaptionBackend(CaptionBackend):
    """Hosted Claude. One request per segment, with the stills it is given,
    sent once more when the reply misses an asked axis."""

    def __init__(self, model: str, max_tokens: int = 200 + THINKING_ROOM, client=None, env=None,
                 allow_paid: bool = False, paid_budget_usd: float | None = None,
                 prompt: str = DEFAULT_PROMPT, timeout: float = REQUEST_TIMEOUT_S,
                 retries: int = 2):
        self.name = model
        self.model = model
        self.prompt = load_prompt(prompt)
        self.axes = prompt_axes(self.prompt)
        self.max_tokens = max_tokens
        self._client = client
        self._env = env
        self._allow_paid = allow_paid
        self._paid_budget_usd = paid_budget_usd
        self._timeout = timeout
        self._retries = retries

    @property
    def client(self):
        if self._client is None:
            import anthropic

            key = resolve_api_key(self._env, allow_paid=self._allow_paid,
                                  paid_budget_usd=self._paid_budget_usd)
            self._client = anthropic.Anthropic(api_key=key, timeout=self._timeout,
                                               max_retries=self._retries)
        return self._client

    def preflight(self) -> None:
        if model_price(self.model) is None:
            raise MissingCaptionCredentials(
                f"the price of {self.model!r} is not known, so its spending cannot be held "
                f"to --paid-budget-usd. Models with a known price: {', '.join(PRICES)}.")
        self.client
        if self._paid_budget_usd is not None and self.spent_usd >= self._paid_budget_usd:
            raise MissingCaptionCredentials(
                f"--paid-budget-usd {self._paid_budget_usd:g} is reached: this run spent "
                f"${self.spent_usd:.4f}. Run the command again to buy what is missing; what "
                "was bought so far is kept, and --force would buy it again.")

    @contextlib.contextmanager
    def _refusals(self):
        """Turns an API error that every later request would meet too into
        MissingCaptionCredentials."""
        import anthropic

        try:
            yield
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise MissingCaptionCredentials(
                f"the API refused ANTHROPIC_API_KEY ({e}). Fix the key and run the "
                "command again; captions and marks bought so far are kept, and --force "
                "would buy them again.") from e
        except anthropic.APIStatusError as e:
            # The body holds both the message and, on a monthly cap, the code.
            if e.status_code != 402 and not any(s in str(e.body) for s in OUT_OF_FUNDS):
                raise
            raise MissingCaptionCredentials(
                f"the API credits or a spend limit ran out ({e}). Run the command again "
                "once the account can spend; captions and marks bought so far are kept, and "
                "--force would buy them again.") from e

    def _create(self, messages: list, max_tokens: int):
        import anthropic

        try:
            with self._refusals():
                response = self.client.messages.create(
                    model=self.model, max_tokens=max_tokens, messages=messages)
        except anthropic.APITimeoutError:
            # No reply, so no token count, and Anthropic's docs do not say that
            # an abandoned request is free. Each try of the SDK counts as a
            # reply of full length, so a run of timeouts still ends at the budget.
            self._spend(0, max_tokens * (1 + self.client.max_retries), self.model)
            raise
        self._count(response.usage, self.model)
        return response

    def _count(self, usage, model: str, share: float = 1.0) -> None:
        self._spend(usage.input_tokens, usage.output_tokens, model, share)
        if model == self.model:
            self.input_tokens += usage.input_tokens
            self.output_tokens += usage.output_tokens

    def _spend(self, input_tokens: int, output_tokens: int, model: str,
               share: float = 1.0) -> None:
        per_input, per_output = model_price(model, input_tokens)
        cost = share * (input_tokens * per_input + output_tokens * per_output) / 1e6
        # Rounded because float sums fall short: ten times 0.1 is under 1.0,
        # which would let one more request through at the budget.
        self.spent_usd = round(self.spent_usd + cost, 10)

    def _content(self, frames: np.ndarray, span: float) -> list[dict]:
        return _message(frames, self.prompt.format(n=len(frames), span=span))

    def caption(self, frames: np.ndarray, span: float) -> dict[str, str]:
        content = self._content(frames, span)
        self.preflight()
        text = self._ask(content)
        # A reply missing a field is a format slip, and would be stored with
        # every later axis "unclear". Replies vary between identical requests,
        # so one more ask is worth its call; a second miss is counted, so a
        # model or prompt that changes the format shows in the run's totals.
        if not fills_axes(text, self.axes):
            self.preflight()
            text = self._ask(content)
            if not fills_axes(text, self.axes):
                self.unfilled += 1
        return caption_values(text, self.axes)

    def left_usd(self) -> float:
        return self._paid_budget_usd - self.spent_usd

    def batch_request(self, frames: np.ndarray, span: float) -> tuple[dict, float]:
        """One caption as a request of a batch, and the most it can cost."""
        content = self._content(frames, span)
        # A model counts an image in tiles of 28 px, a part-filled one as a
        # whole; a token of text is a character or more.
        h, w = frames.shape[1:3]
        tokens = len(frames) * (w + 28) * (h + 28) / 750 + len(content[-1]["text"])
        per_input, per_output = model_price(self.model, tokens)
        return ({"params": {"model": self.model, "max_tokens": self.max_tokens,
                            "messages": [{"role": "user", "content": content}]}},
                BATCH_SHARE * (tokens * per_input + self.max_tokens * per_output) / 1e6)

    def send_batch(self, requests: list[dict]) -> str:
        """The id of the batch made. Without a reply it is not sent again: the
        batch may have been made, and would be paid for a second time."""
        import anthropic

        client = self.client.with_options(max_retries=0, timeout=UPLOAD_TIMEOUT_S)
        for tries_left in reversed(range(SEND_TRIES)):
            try:
                with self._refusals():
                    return client.messages.batches.create(requests=requests).id
            except (anthropic.APIConnectionError, anthropic.APIStatusError,
                    KeyboardInterrupt) as e:
                status = getattr(e, "status_code", None)
                if status in (429, 529) and tries_left:
                    time.sleep(SEND_AGAIN_S)
                    continue
                if status and (status < 500 or status == 529):
                    raise RuntimeError(f"the API refused a batch of captions ({e})") from e
                raise RuntimeError(
                    f"no answer after sending a batch of {len(requests)} captions "
                    f"({str(e) or 'interrupted'}). It may have been made all the same: look at "
                    f"{CONSOLE_BATCHES} and cancel it there before running the command again, or "
                    "its captions are paid for twice.") from e

    def batch_ended(self, batch_id: str) -> bool:
        import anthropic

        try:
            with self._refusals():
                batch = self.client.messages.batches.retrieve(batch_id)
        except anthropic.NotFoundError as e:
            raise BatchNotFound("this API key cannot see it") from e
        except (anthropic.APIConnectionError, anthropic.RateLimitError,
                anthropic.InternalServerError):
            return False  # A lost connection now says nothing about the batch.
        except anthropic.APIStatusError as e:
            raise RuntimeError(f"cannot ask for the state of {batch_id} ({e})") from e
        if batch.processing_status == "ended" and not batch.results_url:
            raise BatchNotFound("its captions are no longer kept")
        return batch.processing_status == "ended"

    def batch_replies(self, batch_id: str, model: str):
        """(custom_id, message, why it is no caption) for each request of an
        ended batch, which `model` answered; no message, no cost."""
        try:
            lines = list(self.client.messages.batches.results(batch_id))
        except Exception as e:
            raise RuntimeError(f"the captions of {batch_id} cannot be fetched now ({e})") from e
        for line in lines:
            result = line.result
            if result.type != "succeeded":
                why = result.error.error.message if result.type == "errored" else result.type
                yield line.custom_id, None, why
                continue
            self._count(result.message.usage, model, BATCH_SHARE)
            yield line.custom_id, result.message, (
                "the reply was cut off at the token limit"
                if result.message.stop_reason == "max_tokens" else None)

    def delete_batch(self, batch_id: str) -> None:
        """Anthropic keeps a batch, its stills included, for 29 days otherwise."""
        self.client.messages.batches.delete(batch_id)

    def ask(self, images: list[np.ndarray], text: str, max_tokens: int) -> str:
        return self._ask(_message(images, text), max_tokens)

    def _ask(self, content: list[dict], max_tokens: int | None = None) -> str:
        limit = max_tokens or self.max_tokens
        response = self._create([{"role": "user", "content": content}], limit)
        if getattr(response, "stop_reason", None) == "max_tokens":
            raise RuntimeError(f"the reply was cut off at {limit} tokens")
        return reply_text(response)


def get_caption_backend(name: str, **kwargs) -> CaptionBackend:
    if name == "mock":
        # The mock captions without a prompt; checking it still refuses one
        # that a real model would refuse, so a mistake fails in tests too.
        prompt_axes(load_prompt(kwargs.get("prompt", DEFAULT_PROMPT)))
        return MockCaptionBackend()
    if name.startswith("claude-"):
        return ClaudeCaptionBackend(name, **kwargs)
    raise ValueError(
        f"unknown caption backend: {name!r} (use a Claude model id such as "
        "claude-haiku-5-5, or 'mock')"
    )


CAPTIONS_DB = "captions.db"
DEFAULT_SET = "default"
EXPORT_COLUMNS = ["id", "video_id", "t0", "t1", *AXES, "caption", "model", "written"]

# One row per axis a caption has a value for, and per item of a list axis, so
# the axes can differ between captions and change without changing the table.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS captions (
    caption_set TEXT NOT NULL,
    id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    t0 REAL NOT NULL,
    t1 REAL NOT NULL,
    axis TEXT NOT NULL,
    item INTEGER NOT NULL,
    value TEXT NOT NULL,
    model TEXT NOT NULL,
    written TEXT NOT NULL,
    PRIMARY KEY (caption_set, id, axis, item)
);
CREATE INDEX IF NOT EXISTS idx_captions_video ON captions(caption_set, video_id);
"""
# How far a segment's end may move and its caption still be its own: another
# version of ffprobe can read a video's length a little differently, and the last
# segment ends with the video.
SAME_END_S = 0.25


def _items(axis: str, value: str) -> list[str]:
    """The rows a value is stored in; none for an empty one."""
    items = value.split(",") if axis in LIST_AXES else [value]
    return [i.strip() for i in items if i.strip()]


def _by_axis(rows) -> dict[str, str]:
    """One caption's rows, the items of a list axis in order -> a value per axis."""
    axes = {}
    for r in rows:
        axes.setdefault(r["axis"], []).append(r["value"])
    return {a: ", ".join(items) for a, items in axes.items()}


class CaptionCache:
    """Every caption bought, in `<data-dir>/captions.db`, read back so a
    segment is never bought twice.

    A caption spends money, so the cache
    is kept apart from the index: re-indexing, a model change, prune or a
    deleted index never touches it. Each caption is committed the moment it is
    bought, so a pass that stops midway, however it stops, keeps all it paid
    for. Captions are keyed by segment id, whose video part is a content
    fingerprint, so the same file reached through another mount or after a
    rename finds its captions. A caption set is a name: `default`, or another
    one holding a prompt or model to compare against it.
    """

    def __init__(self, data_dir: str | Path, caption_set: str = DEFAULT_SET):
        self.path = Path(data_dir) / CAPTIONS_DB
        self.caption_set = caption_set
        try:
            writable(self.path).parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.path))
            self.conn.executescript(_SCHEMA)
            columns = {c[1] for c in self.conn.execute("PRAGMA table_info(captions)")}
        except (OSError, sqlite3.Error) as e:
            raise RuntimeError(f"cannot write captions to {self.path}: {e}") from e
        # Here, before a pass can buy a caption that the table cannot store.
        if "axis" not in columns:
            raise click.ClickException(
                f"{on_host(self.path)}: its table has no column `axis`, so this version cannot read "
                "it. The captions in it are unchanged; the file has to be converted once.")
        self.conn.row_factory = sqlite3.Row

    def check_writable(self) -> None:
        """Raises when a caption could not be stored. A pass that buys
        captions asks here first, and one that only reads them does not."""
        try:
            check_database(self.conn)
        except sqlite3.Error as e:
            raise RuntimeError(f"cannot write captions to {self.path}: {e}") from e

    def get(self, segment: dict) -> dict[str, str] | None:
        """The caption made for this segment's time span, by its `id` and `t1`:
        a value for each axis it has, those no longer in use included."""
        return _by_axis(self.conn.execute(
            "SELECT axis, value FROM captions WHERE caption_set = ? AND id = ? "
            "AND abs(t1 - ?) < ? ORDER BY item",
            (self.caption_set, segment["id"], segment["t1"], SAME_END_S))) or None

    def holds_other_window(self, segment: dict, video_end: float) -> bool:
        """Whether this segment's place holds a caption of another --window,
        which `put` would replace."""
        row = self.conn.execute(
            "SELECT t1 FROM captions WHERE caption_set = ? AND id = ?",
            (self.caption_set, segment["id"])).fetchone()
        if row is None or abs(row["t1"] - segment["t1"]) < SAME_END_S:
            return False
        shorter, longer = sorted((row["t1"], segment["t1"]))
        # A video's last segment is stretched to its end by up to half a stride
        # (indexer.windows), so --stride alone moves that one's end as well.
        # shortcut: a clip under 1.5 times the new --window looks the same, and
        # its one caption is replaced; store the window when that costs more.
        return not (longer > video_end - SAME_END_S
                    and longer - segment["t0"] < 1.5 * (shorter - segment["t0"]))

    def forget(self, segments: list[dict]) -> None:
        with self.conn:
            self.conn.executemany("DELETE FROM captions WHERE caption_set = ? AND id = ?",
                                  [(self.caption_set, s["id"]) for s in segments])

    def put(self, seg_id: str, t0: float, t1: float, axes: dict[str, str],
            model: str) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM captions WHERE caption_set = ? AND id = ?",
                              (self.caption_set, seg_id))
            self.conn.executemany(
                "INSERT INTO captions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(self.caption_set, seg_id, seg_id.split(":")[0], t0, t1, axis, i, item, model,
                  date.today().isoformat())
                 for axis, value in axes.items() for i, item in enumerate(_items(axis, value))])

    def rows(self, video_ids: list[str] | None = None) -> list[dict]:
        """This set's captions, every one or those of these videos, in time order."""
        query = "SELECT * FROM captions WHERE caption_set = ?"
        args: list = [self.caption_set]
        if video_ids is not None:
            query += f" AND video_id IN ({', '.join('?' * len(video_ids))})"
            args += video_ids
        captions = {}
        for r in self.conn.execute(query + " ORDER BY video_id, t0, item", args):
            captions.setdefault(r["id"], []).append(r)
        return [{**{k: rows[0][k] for k in ("id", "video_id", "t0", "t1", "model", "written")},
                 **(axes := _by_axis(rows)), "caption": joined(axes)}
                for rows in captions.values()]

    def vote(self, video_id: str) -> None:
        """Collapse the clip-level axes of one video's captions in this set."""
        rows = self.rows([video_id])
        won = vote_clip_axes(rows)
        try:
            with self.conn:
                for axis, value in won.items():
                    # Written only when it changes something: a pass that buys
                    # nothing votes too, and may have a cache it cannot write.
                    if value and any(r.get(axis) != value for r in rows):
                        self.conn.execute(
                            "INSERT OR REPLACE INTO captions SELECT DISTINCT caption_set, id, "
                            "video_id, t0, t1, ?, 0, ?, model, written FROM captions "
                            "WHERE caption_set = ? AND video_id = ?",
                            (axis, value, self.caption_set, video_id))
        except sqlite3.Error as e:
            raise RuntimeError(f"cannot write captions to {self.path}: {e}") from e

    def sets(self) -> list[tuple[str, int]]:
        """Every caption set in the cache, with its number of captions."""
        return [(r[0], r[1]) for r in self.conn.execute(
            "SELECT caption_set, count(DISTINCT id) FROM captions GROUP BY caption_set "
            "ORDER BY caption_set")]

    def unused_axes(self) -> dict[str, int]:
        """The axes no longer in use that captions still hold, over every set,
        with the number of captions: they were paid for, so they stay until
        `drop_axis`, but no search reads them."""
        return {r[0]: r[1] for r in self.conn.execute(
            "SELECT axis, count(DISTINCT caption_set || ' ' || id) FROM captions "
            "GROUP BY axis ORDER BY axis") if r[0] not in AXES}

    def drop_axis(self, axis: str) -> None:
        """Delete an axis's values from every set."""
        with self.conn:
            self.conn.execute("DELETE FROM captions WHERE axis = ?", (axis,))

    def export(self, path: str | Path) -> int:
        """This set as CSV, for use outside the tool. Returns the row count."""
        rows = self.rows()
        unused = sorted({k for r in rows for k in r} - set(EXPORT_COLUMNS))
        write_csv(path, [*EXPORT_COLUMNS, *unused], rows)
        return len(rows)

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
from collections import defaultdict
from datetime import date
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import click
import numpy as np

from .axes import DEFAULT_PROMPT, UNKNOWN, Axes
from .guard import check_database, writable, write_csv
from .hostpaths import on_host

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

# Seconds one caption request may take before it fails, the same limit as the
# ranker's call (rankers.py). A caption takes ~3 s; the SDK's own default is
# 600 s, retried twice, so a hung request stalled a pass for 30 minutes. A
# failed request costs its segment the caption, and the next pass buys only
# what is missing.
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
# After this many failures in a row the rest of a video is left out of the run:
# when the API or the drive is down, each segment would wait for its own error.
GIVE_UP_AFTER = 3
# After this many failed requests in a row, over all videos, the run ends: with
# the API down, each further one would wait for up to a minute and count against
# the budget.
STOP_AFTER = 10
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
# The same for OpenAI, all of them 429s.
# https://developers.openai.com/api/docs/guides/error-codes
OPENAI_OUT_OF_FUNDS = ("credit_balance_exhausted", "insufficient_quota",
                       "organization_spend_limit_exceeded", "project_spend_limit_exceeded",
                       "api_key_spend_limit_exceeded", "organization_usage_limit_exceeded")
# Dollars per million input and output tokens, read 2026-12-22 from
# https://platform.claude.com/docs/en/about-claude/pricing and 2026-12-25 from
# https://developers.openai.com/api/docs/pricing and
# https://ai.google.dev/gemini-api/docs/pricing
# A model missing here is refused: its spending could not be held to a budget.
# revisit: Anthropic, OpenAI or Google changes a price or releases a model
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
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6.1-terra": (1, 5),
    "gpt-6.2-sol": (2, 10),
    "gpt-6.3-astra": (8, 40),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (1.50, 7.50),  # from 2027-01-01, until then half
    # 1.25 times the input price: what writing to the cache costs from 2027-01-12.
    "gemini-helium": (1.875, 7.50),
    "gemini-4-carbon": (5, 20),
}
# What a request costs, reply included, when its prompt is over a length:
# that length in tokens, then the two prices.
LONG_PROMPT_PRICES = {
    "claude-haiku-5-5": (100_000, 0.50, 2.50),
    "gpt-6-luna": (272_000, 0.20, 0.75),
    "gpt-6.1-terra": (272_000, 2, 7.50),
    "gpt-6.2-sol": (272_000, 4, 15),
    "gpt-6.3-astra": (272_000, 16, 60),
}


def model_price(model: str, input_tokens: int = 0) -> tuple[float, float] | None:
    """Dollars per million input and output tokens for a request of this
    length, or None for a model whose price is not known."""
    # A dated id is the same model: -20251001 at Anthropic, -2026-09-22 at OpenAI.
    name = re.sub(r"-(\d{8}|\d{4}-\d\d-\d\d)$", "", model)
    length, *prices = LONG_PROMPT_PRICES.get(name, (math.inf,))
    return tuple(prices) if input_tokens > length else PRICES.get(name)


def _fields(reply: str, asked: tuple[str, ...], axes: Axes) -> dict:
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
        def complete(got):
            return len(got) == len(asked) and all(got.values()) and all(
                v.strip(" .").lower() == UNKNOWN or axes.held(a, v) != UNKNOWN
                for a, v in got.items() if axes.defined.get(a, {}).get("values"))

        # Claude Haiku 5.5 sometimes adds a remark below its line, that it breaks
        # the format, and a second line. The remark can have as many commas as a
        # caption, so what stands first counts. A line that ends in a colon
        # announces the next one.
        text = re.sub(r"(?m)^[ \t]*```.*$", "", text)
        paragraphs = [_line_fields(" ".join(p.split()), asked)
                      for p in re.split(r"\n\s*\n|(?<=:)\s*\n", text)
                      if p.strip() and not p.rstrip().endswith(":")]
        got = (next(filter(complete, paragraphs), None)
               or max(paragraphs, key=lambda p: sum(map(bool, p.values())), default={}))
    return got


def _line_fields(line: str, asked: tuple[str, ...]) -> dict[str, str]:
    parts = [p.strip() for p in line.split(",")]
    if len(parts) > len(asked):
        parts = parts[:len(asked) - 1] + [", ".join(parts[len(asked) - 1:])]
    # The prompt names each part, "who: ...", and some answers repeat the name.
    return {a: re.sub(rf"^{re.escape(a)}\s*:\s*", "", p, flags=re.I) for a, p in zip(asked, parts)}


SAYS_I = re.compile(r"\bI\b|^\W*(?i:sorry|apologies|unfortunately)\W*$")
SAYS_NO = re.compile(r"\b(not|cannot|\w+n['’]t|unable|sorry|apolog\w+|unfortunately|declin\w+"
                     r"|refus\w+)\b", re.I)


class ModelRefused(RuntimeError):
    """The API answered, about this request only: unlike another error it does
    not say that the next request will fail."""


def refuses(reply: str, asked: tuple[str, ...], axes: Axes) -> bool:
    """Whether a model says in words that it will not answer: a caption is a
    label and never says "I"."""
    values = [str(v) for v in _fields(reply, asked, axes).values()]
    if fills_axes(reply, asked, axes):
        # The last part takes the rest of the line, a remark below it too.
        values = values[:-1] or values
    return bool(SAYS_NO.search(reply)) and any(map(SAYS_I.search, values))


def fills_axes(reply: str, asked: tuple[str, ...], axes: Axes) -> bool:
    """Whether a reply holds a value for every asked axis -- its format, not its
    content: an "unclear" the model wrote counts as filled."""
    got = _fields(reply, asked, axes)
    return all(str(got.get(a) or "").strip() for a in asked)


def parse_axes(reply: str, asked: tuple[str, ...], axes: Axes) -> dict[str, str]:
    """A model's reply -> a value for every asked axis, never empty.

    The shipped prompts ask for one comma-separated line, read positionally:
    a comma inside a value shifts everything after it, except in the last
    asked axis, which takes the rest of the line. JSON is read by key.
    """
    got = _fields(reply, asked, axes)
    # A volunteered JSON reply gives a list axis as an array.
    got = {a: ", ".join(map(str, v)) if isinstance(v, list) else v for a, v in got.items()}
    return {a: str(got.get(a) or UNKNOWN).strip() or UNKNOWN for a in asked}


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
    axes: tuple[str, ...] = ("action", "who", "scene", "light", "things")

    def caption(self, frames: np.ndarray, span: float) -> dict[str, str]:
        known = {"action": f"mock caption of {len(frames)} frames",
                 "who": "one person", "scene": f"over {span:.1f}s", "light": "daylight"}
        return {a: known.get(a, f"mock {a}") for a in self.axes}

    def ask(self, images: list[np.ndarray], text: str, max_tokens: int) -> str:
        # Nothing to cut, so that every segment of a video is marked important.
        n = re.search(r"(\d+) stills", text).group(1)
        return f"best 1-{n}"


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


def reply_text(response) -> str:
    return " ".join(b.text.strip() for b in response.content if b.type == "text").strip()


def caption_values(text: str, asked: tuple[str, ...], axes: Axes) -> dict[str, str]:
    # A label is not a sentence, so each value's first character is
    # lowercased here rather than asked for in the prompt: normalising in
    # code is the same for every backend and cannot drift between runs.
    return {a: axes.held(a, v[:1].lower() + v[1:]) for a, v in parse_axes(text, asked, axes).items()}


def spending_allowed(allow_paid: bool, paid_budget_usd: float | None) -> bool:
    return allow_paid and paid_budget_usd is not None and 0 < paid_budget_usd < math.inf


def check_characters(name: str, key: str) -> None:
    """The errors such a key ends in do not name it, and one of them shows it."""
    if re.search(r"[^!-~]|[\"'`]", key):
        raise MissingCaptionCredentials(
            f"{name} holds a space, a line break, a quotation mark or another character that no "
            "key has. Copy the key again, without anything around it.")


def resolve_api_key(env=None, *, allow_paid: bool = False,
                    paid_budget_usd: float | None = None,
                    name: str = "ANTHROPIC_API_KEY") -> str:
    """The key in the variable `name`, once the caller has allowed spending and capped it.

    A key alone is not consent: it may be exported for another tool, and the
    Makefile passes it into the container.

    This only checks that a budget was given; HostedCaptionBackend counts what
    the replies cost and stops at it.
    """
    key = (os.environ if env is None else env).get(name, "").strip()
    if not key:
        raise MissingCaptionCredentials(
            f"no {name}: put it in .env for `make` and `mm.cmd`, otherwise export it. Only the paid "
            "commands need it; indexing and a plain search do not. A Claude model needs "
            "ANTHROPIC_API_KEY, a GPT model OPENAI_API_KEY, a Gemini model GEMINI_API_KEY; "
            "--model (--rerank-model for a search) picks the model, such as gpt-6-luna.")
    if not spending_allowed(allow_paid, paid_budget_usd):
        raise MissingCaptionCredentials(
            f"this model spends money on {name}, so it needs --allow-paid "
            "AND a --paid-budget-usd above 0 (got "
            f"allow_paid={allow_paid!r}, paid_budget_usd={paid_budget_usd!r}).")
    check_characters(name, key)
    return key


class HostedCaptionBackend(CaptionBackend):
    """A model behind a paid API. One request per segment, with the stills it is
    given, sent once more when the reply misses an asked axis or refuses in words.

    A subclass says how its API is asked. The error classes and the client's
    options have the same names in both companies' Python packages."""

    key_name: str
    package: str
    client_class: str
    base_url: str | None = None  # None: the package's own
    out_of_funds: tuple[str, ...] = ()
    bad_key: tuple[str, ...] = ()  # what an error says when its status does not

    @abstractmethod
    def _message(self, images, text: str) -> list[dict]:
        """The images and the text as the content of one message."""

    @abstractmethod
    def _send(self, content: list[dict], max_tokens: int):
        """One request -> the API's response."""

    @abstractmethod
    def _reply(self, response) -> str | None:
        """The text of a response; None when it was cut off at the token limit.
        Raises ModelRefused when the API says that the model refused."""

    def __init__(self, model: str, max_tokens: int = 200 + THINKING_ROOM, client=None, env=None,
                 allow_paid: bool = False, paid_budget_usd: float | None = None,
                 prompt: str = DEFAULT_PROMPT, timeout: float = REQUEST_TIMEOUT_S,
                 retries: int = 2, data_dir: str | Path | None = None):
        self.name = model
        self.model = model
        self._defined = Axes(data_dir)
        self.prompt = self._defined.prompt(prompt)
        self.axes = self._defined.asked(self.prompt)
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
            key = resolve_api_key(self._env, allow_paid=self._allow_paid,
                                  paid_budget_usd=self._paid_budget_usd, name=self.key_name)
            self._client = getattr(import_module(self.package), self.client_class)(
                api_key=key, base_url=self.base_url, timeout=self._timeout,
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
        api = import_module(self.package)
        try:
            yield
        except api.APIStatusError as e:
            # The body holds both the message and, on a monthly cap, the code.
            said = str(e.body)
            if (isinstance(e, (api.AuthenticationError, api.PermissionDeniedError))
                    or any(s in said for s in self.bad_key)):
                raise MissingCaptionCredentials(
                    f"the API refused {self.key_name} ({e}). Fix the key and run the "
                    "command again; captions and marks bought so far are kept, and --force "
                    "would buy them again.") from e
            if e.status_code != 402 and not any(s in said for s in self.out_of_funds):
                raise
            raise MissingCaptionCredentials(
                f"the API credits or a spend limit ran out ({e}). Run the command again "
                "once the account can spend; captions and marks bought so far are kept, and "
                "--force would buy them again.") from e

    def _create(self, content: list[dict], max_tokens: int):
        try:
            with self._refusals():
                response = self._send(content, max_tokens)
        except import_module(self.package).APITimeoutError:
            # No reply, so no token count, and neither company's docs say that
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
        return self._message(frames, self.prompt.format(n=len(frames), span=span))

    def caption(self, frames: np.ndarray, span: float) -> dict[str, str]:
        content = self._content(frames, span)
        self.preflight()
        text = self._ask(content)
        # A reply missing a field is a format slip, and would be stored with
        # every later axis "unclear". Replies vary between identical requests,
        # so one more ask is worth its call; a second miss is counted, so a
        # model or prompt that changes the format shows in the run's totals.
        if (refuses(text, self.axes, self._defined)
                or not fills_axes(text, self.axes, self._defined)):
            self.preflight()
            text = self._ask(content)
            if refuses(text, self.axes, self._defined):
                raise ModelRefused(f"the model refused: {' '.join(text.split())[:200]}")
            if not fills_axes(text, self.axes, self._defined):
                self.unfilled += 1
        return caption_values(text, self.axes, self._defined)

    def ask(self, images: list[np.ndarray], text: str, max_tokens: int) -> str:
        return self._ask(self._message(images, text), max_tokens)

    def _ask(self, content: list[dict], max_tokens: int | None = None) -> str:
        limit = max_tokens or self.max_tokens
        text = self._reply(self._create(content, limit))
        if text is None:
            raise RuntimeError(f"the reply was cut off at {limit} tokens")
        return text


class GptCaptionBackend(HostedCaptionBackend):
    """Hosted GPT, through OpenAI's Responses API."""

    key_name = "OPENAI_API_KEY"
    package = "openai"
    client_class = "OpenAI"
    out_of_funds = OPENAI_OUT_OF_FUNDS

    def _message(self, images, text: str) -> list[dict]:
        # Not "high", which shrinks a full grid of `mm mark`.
        return [*({"type": "input_image", "detail": "auto",
                   "image_url": f"data:image/jpeg;base64,{_encode(im)}"} for im in images),
                {"type": "input_text", "text": text}]

    def _send(self, content: list[dict], max_tokens: int):
        # store: otherwise OpenAI keeps the request, stills included, for its dashboard.
        # explicit: otherwise the prompt is written to a cache for a quarter more,
        # and no later request starts with the same stills.
        # default: otherwise a project set to Fast mode pays twice what PRICES says.
        return self.client.responses.create(
            model=self.model, max_output_tokens=max_tokens, store=False,
            prompt_cache_options={"mode": "explicit"}, service_tier="default",
            input=[{"role": "user", "content": content}])

    def _reply(self, response) -> str | None:
        why = response.incomplete_details.reason if response.incomplete_details else response.status
        if why == "max_output_tokens":
            return None
        if why == "completed":
            if text := response.output_text.strip():
                return text
            why = "a refusal, or no text"
        elif response.error:
            why = response.error.message
        refused = response.status == "completed" or why == "content_filter"
        raise (ModelRefused if refused else RuntimeError)(f"the model gave no answer ({why})")

    def _count(self, usage, model: str, share: float = 1.0) -> None:
        if usage is not None:  # None: the answer failed
            super()._count(usage, model, share)


class GeminiCaptionBackend(HostedCaptionBackend):
    """Hosted Gemini, through the address Google keeps for OpenAI's package.

    shortcut: it has no setting for how many tokens a still counts as, 1,120 by
    default where the least is 280; Google's own package, google-genai, has one."""

    key_name = "GEMINI_API_KEY"
    package = "openai"
    client_class = "OpenAI"
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    # A 400, as for a wrong request.
    bad_key = ("valid API key", "API key expired", "API_KEY_INVALID")

    @property
    def client(self):
        # The package puts these into its headers, whatever the address.
        for name in ("OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_CUSTOM_HEADERS"):
            os.environ.pop(name, None)
        return super().client

    def _message(self, images, text: str) -> list[dict]:
        return [*({"type": "image_url",
                   "image_url": {"url": f"data:image/jpeg;base64,{_encode(im)}"}} for im in images),
                {"type": "text", "text": text}]

    def _send(self, content: list[dict], max_tokens: int):
        try:
            response = self.client.chat.completions.create(
                model=self.model, max_completion_tokens=max_tokens,
                messages=[{"role": "user", "content": content}])
        except import_module(self.package).APIStatusError as e:
            # The package takes the reason from an object, and Google sends a list.
            match e.body:
                case [{"error": {"message": str(reason)}}, *_]:
                    raise type(e)(f"{e} - {' '.join(reason.split())}",
                                  response=e.response, body=e.body) from e
            raise
        usage = response.usage
        if not (usage and usage.prompt_tokens and (usage.total_tokens or 0) >= usage.prompt_tokens):
            # About the most it can have cost, so that a run without counts still ends at the
            # budget: 1,120 tokens a still, and a reply of full length.
            sent = (usage and usage.prompt_tokens) or 1120 * len(content)
            response.usage = SimpleNamespace(prompt_tokens=sent, total_tokens=sent + max_tokens)
        return response

    def _reply(self, response) -> str | None:
        if not response.choices:
            raise ModelRefused("the model gave no answer (refused)")
        [choice] = response.choices
        if choice.finish_reason == "length":
            return None
        if choice.finish_reason == "stop" and (text := (choice.message.content or "").strip()):
            return text
        refused = choice.finish_reason in ("stop", "content_filter")
        raise (ModelRefused if refused else RuntimeError)(
            f"the model gave no answer ({choice.finish_reason})")

    def _count(self, usage, model: str, share: float = 1.0) -> None:
        # From the total, because thinking is billed as output and Google does not
        # say whether completion_tokens holds it.
        super()._count(SimpleNamespace(
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.total_tokens - usage.prompt_tokens), model, share)


class ClaudeCaptionBackend(HostedCaptionBackend):
    """Hosted Claude, one request at a time or many in a Message Batch."""

    key_name = "ANTHROPIC_API_KEY"
    package = "anthropic"
    client_class = "Anthropic"
    out_of_funds = OUT_OF_FUNDS

    def _message(self, images, text: str) -> list[dict]:
        return [*({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                               "data": _encode(im)}} for im in images),
                {"type": "text", "text": text}]

    def _send(self, content: list[dict], max_tokens: int):
        return self.client.messages.create(
            model=self.model, max_tokens=max_tokens,
            messages=[{"role": "user", "content": content}])

    def _reply(self, response) -> str | None:
        why = getattr(response, "stop_reason", None)
        if why == "refusal":
            raise ModelRefused("the model refused")
        return None if why == "max_tokens" else reply_text(response)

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
            yield line.custom_id, result.message, {
                "max_tokens": "the reply was cut off at the token limit",
                "refusal": "the model refused"}.get(result.message.stop_reason)

    def delete_batch(self, batch_id: str) -> None:
        """Anthropic keeps a batch, its stills included, for 29 days otherwise."""
        self.client.messages.batches.delete(batch_id)


def get_caption_backend(name: str, **kwargs) -> CaptionBackend:
    if name == "mock":
        defined, mock = Axes(kwargs.get("data_dir")), MockCaptionBackend()
        mock.axes = defined.asked(defined.prompt(kwargs.get("prompt", DEFAULT_PROMPT)))
        return mock
    if name.startswith("claude-"):
        return ClaudeCaptionBackend(name, **kwargs)
    if name.startswith("gpt-"):
        return GptCaptionBackend(name, **kwargs)
    if name.startswith("gemini-"):
        return GeminiCaptionBackend(name, **kwargs)
    raise ValueError(
        f"unknown caption backend: {name!r} (use a Claude model id such as "
        "claude-haiku-5-5, a GPT one such as gpt-6-luna, a Gemini one such as "
        "gemini-3.5-flash-lite, or 'mock')"
    )


CAPTIONS_DB = "captions.db"
DEFAULT_SET = "default"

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
    one holding the captions of another prompt or model. Search reads one of
    them, `search_set`, and so does this without a `caption_set`.
    """

    def __init__(self, data_dir: str | Path, caption_set: str | None = None):
        self.path = Path(data_dir) / CAPTIONS_DB
        self.axes = Axes(data_dir)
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
        self.caption_set = caption_set or self.search_set

    @property
    def search_set(self) -> str:
        """The set that search reads."""
        return self.search_sets[0]

    @property
    def coming_set(self) -> str | None:
        """The set that a `mm caption-use` which has not finished puts into the
        index: until it has, search finds captions of both."""
        return self.search_sets[1]

    @property
    def search_sets(self) -> tuple[str, str | None]:
        """`search_set` and `coming_set`, both of the same moment."""
        # The table is made by the first change: a command that only reads may
        # have a captions.db it cannot write.
        if not self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'search_set'").fetchone():
            return DEFAULT_SET, None
        return tuple(self.conn.execute("SELECT name, coming FROM search_set").fetchone())

    @property
    def option(self) -> str:
        """What `mm caption` needs to write into this set, for a message."""
        return "" if self.caption_set == DEFAULT_SET else f" --caption-set {self.caption_set}"

    def announce(self) -> None:
        """Note that `indexer.use_captions` starts to put this set into the index."""
        self._set_search_sets(self.search_set, self.caption_set)

    def let_search_read(self) -> None:
        """Make this set the one that search reads, once it is in the index."""
        self._set_search_sets(self.caption_set, None)

    def _set_search_sets(self, name: str, coming: str | None) -> None:
        self.check_writable()
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS search_set (name TEXT NOT NULL, coming TEXT)")
            self.conn.execute("DELETE FROM search_set")
            self.conn.execute("INSERT INTO search_set VALUES (?, ?)", (name, coming))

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
                 for axis, value in axes.items()
                 for i, item in enumerate(self.axes.split(axis, value))])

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
                 **(axes := _by_axis(rows)), "caption": self.axes.joined(axes)}
                for rows in captions.values()]

    def searched(self, segments: list[dict]) -> list[tuple[dict, dict[str, str]]]:
        """The segments that have a caption, each with it as search reads it: a
        value that the segments of a video agree on holds for all of them
        (`Axes.settled`). Worked out on each reading, so that the captions stay
        as they were bought."""
        by_video = defaultdict(list)
        for s in segments:
            if axes := self.get(s):
                by_video[s["video_id"]].append((s, axes))
        out = []
        for captioned in by_video.values():
            settled = self.axes.settled([axes for _, axes in captioned])
            out += [(s, {**axes, **settled}) for s, axes in captioned]
        return out

    def sets(self) -> list[tuple[str, int]]:
        """Every caption set in the cache, with its number of captions."""
        return [(r[0], r[1]) for r in self.conn.execute(
            "SELECT caption_set, count(DISTINCT id) FROM captions GROUP BY caption_set "
            "ORDER BY caption_set")]

    def in_other_sets(self) -> set[str]:
        """The segments with a caption in another set."""
        return {r[0] for r in self.conn.execute(
            "SELECT DISTINCT id FROM captions WHERE caption_set != ?", (self.caption_set,))}

    def models(self) -> list[str]:
        """The models that wrote this set's captions."""
        return [r[0] for r in self.conn.execute(
            "SELECT DISTINCT model FROM captions WHERE caption_set = ? ORDER BY model",
            (self.caption_set,))]

    def drop_set(self) -> None:
        self.check_writable()
        with self.conn:
            self.conn.execute("DELETE FROM captions WHERE caption_set = ?", (self.caption_set,))

    def unused_axes(self) -> dict[str, int]:
        """The axes no longer in use that captions still hold, over every set,
        with the number of captions: they were paid for, so they stay until
        `drop_axis`, but no search reads them."""
        return {r[0]: r[1] for r in self.conn.execute(
            "SELECT axis, count(DISTINCT caption_set || ' ' || id) FROM captions "
            "GROUP BY axis ORDER BY axis") if r[0] not in self.axes.defined}

    def drop_axis(self, axis: str) -> None:
        """Delete an axis's values from every set."""
        with self.conn:
            self.conn.execute("DELETE FROM captions WHERE axis = ?", (axis,))

    def export(self, path: str | Path) -> int:
        """This set as CSV, for use outside the tool. Returns the row count."""
        rows = self.rows()
        columns = ["id", "video_id", "t0", "t1", *self.axes.defined, "caption", "model", "written"]
        unused = sorted({k for r in rows for k in r} - set(columns))
        write_csv(path, [*columns, *unused], rows)
        return len(rows)

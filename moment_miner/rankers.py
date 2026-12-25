"""Rank segments for a query by reading their text, not their pixels.

The index already ranks two ways — vector similarity over frame embeddings and
BM25 over the caption and transcript text. A classifier is a third: it reads
one segment's text and answers how well it matches the query, which is a
judgement neither of the others makes. Whether that judgement is worth its cost
is what `mm probe` exists to measure, so these stay behind an interface and
nothing in `search` depends on them.
"""

import http.client
import json
import os
import re
import urllib.request
from abc import ABC, abstractmethod

from .captions import check_characters, spending_allowed


class Ranker(ABC):
    """Scores one query against many texts. Higher is a better match."""

    name: str
    # What the requests cost so far.
    spent_usd: float = 0.0
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def preflight(self) -> None:
        """Raises RuntimeError when the next request may not be sent."""

    @abstractmethod
    def score(self, query: str, texts: list[str]) -> list[float]:
        """One score per text, in the order given."""

    def top(self, query: str, rows: list[dict], k: int = 5,
            axis: str = "caption") -> list[dict]:
        """Rank `rows` for `query`, reading one axis of each row.

        The axis is the whole point: a query constrains what it names, and the
        clip-level axes repeat across every window of a clip, so scoring the
        joined caption drowns the one part that varies. A row without that axis
        has nothing to match, so no request is spent on it.
        """
        rows = [r for r in rows if r.get(axis)]
        scores = self.score(query, [r[axis] for r in rows])
        ranked = sorted(zip(rows, scores), key=lambda p: p[1], reverse=True)
        return [dict(r, score=s) for r, s in ranked[:k]]


class MockRanker(Ranker):
    """Word overlap. Deterministic, dependency-free, and the tests' baseline."""

    name = "mock"

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(re.findall(r"\w+", query.lower()))
        out = []
        for t in texts:
            words = set(re.findall(r"\w+", t.lower()))
            out.append(len(q & words) / len(q) if q else 0.0)
        return out


class LayaRanker(Ranker):
    """Laya, a 421M non-autoregressive decision model, run locally on CPU.

    It answers a typed question about one text with a calibrated probability,
    which is the same shape a hosted classifier returns — so the comparison
    `mm probe` draws is between judgements, not between architectures.
    """

    name = "laya"
    QUESTION = ("The text describes what happens in a video segment. "
                "It shows {query}.")

    def __init__(self, model: str = "convaiinnovations/laya", router=None):
        self.model = model
        self._router = router

    @property
    def router(self):
        if self._router is None:
            from laya import Router

            self._router = Router(preload=True)
        return self._router

    def score(self, query: str, texts: list[str]) -> list[float]:
        return self.score_many([query], texts)[query]

    def score_many(self, queries: list[str], texts: list[str]
                   ) -> dict[str, list[float]]:
        """Every query against every text, one forward pass per text.

        Laya resolves all of a request's questions in a single pass, so asking
        ten prompts at once costs about what one costs — a full corpus sweep is
        minutes rather than an hour.
        """
        keys = {f"q{i}": q for i, q in enumerate(queries)}
        questions = {k: {"type": "noul",
                         "instructions": self.QUESTION.format(query=q)}
                     for k, q in keys.items()}
        out: dict[str, list[float]] = {q: [] for q in queries}
        for text in texts:
            answers = self.router.predict({"description": text}, questions)["answers"]
            for k, q in keys.items():
                out[q].append(float(answers[k]["noul"]))
        return out


class JevRanker(Ranker):
    """Jev, a hosted decision model, over the same typed questions Laya takes.

    Hosted and metered, so it is offered as an instrument and never wired into
    `search`: a paid dependency in the product is a separate decision from a
    paid dependency in a measurement.
    """

    name = "jev"
    URL = "https://api.typesafe.ai/v1/systemone"
    MODEL = "jev-latest"
    # Dollars per million input tokens; the answers are free (typesafe.ai/pricing,
    # 2026-12-23).
    PRICE = 0.042
    QUESTION = LayaRanker.QUESTION

    def __init__(self, api_key: str | None = None, allow_paid: bool = False,
                 paid_budget_usd: float | None = None):
        self._key = (api_key or os.environ.get("TYPESAFE_API_KEY", "")).strip()
        self._allow_paid = allow_paid
        self._paid_budget_usd = paid_budget_usd

    def preflight(self) -> None:
        if not self._key:
            raise RuntimeError(
                "TYPESAFE_API_KEY is not set, and the jev ranker is metered: "
                "export it, or use --ranker laya, which runs locally.")
        if not spending_allowed(self._allow_paid, self._paid_budget_usd):
            raise RuntimeError(
                "the jev ranker spends money on TYPESAFE_API_KEY, so it needs --allow-paid "
                "AND a --paid-budget-usd above 0; --ranker laya runs locally and is free.")
        check_characters("TYPESAFE_API_KEY", self._key)
        if self.spent_usd >= self._paid_budget_usd:
            raise RuntimeError(
                f"--paid-budget-usd {self._paid_budget_usd:g} is reached: this run spent "
                f"${self.spent_usd:.6f}. The last prompt above has no hits, because not all "
                "of its requests were sent; the ones before it are complete.")

    def score(self, query: str, texts: list[str]) -> list[float]:
        return self.score_many([query], texts)[query]

    def score_many(self, queries: list[str], texts: list[str]
                   ) -> dict[str, list[float]]:
        keys = {f"q{i}": q for i, q in enumerate(queries)}
        questions = {k: {"type": "noul",
                         "instructions": self.QUESTION.format(query=q)}
                     for k, q in keys.items()}
        out: dict[str, list[float]] = {q: [] for q in queries}
        for text in texts:
            self.preflight()
            answers = self._ask(text, questions)
            for k, q in keys.items():
                try:
                    out[q].append(float(answers[k]["noul"]))
                except (KeyError, TypeError) as e:
                    # Not 0.0, which would read as a segment that does not match.
                    raise RuntimeError(f"Jev's reply has no score for {q!r}") from e
        return out

    def _ask(self, state: str, questions: dict) -> dict | None:
        body = json.dumps({"state": state, "model": self.MODEL,
                           "questions": questions}).encode()
        req = urllib.request.Request(
            self.URL, data=body,
            headers={"Authorization": f"Bearer {self._key}",
                     "Content-Type": "application/json"})
        reply, unreadable = {}, None
        with urllib.request.urlopen(req, timeout=60) as r:
            try:
                reply = json.load(r)
            except (ValueError, http.client.HTTPException) as e:
                unreadable = e
        tokens = (reply.get("usage") or {}).get("input_tokens")
        if tokens is None:
            tokens = len(body)  # the API may leave it out; a token is a byte or more
        cost = tokens * self.PRICE / 1e6
        # Rounded as in ClaudeCaptionBackend: float sums fall short.
        self.spent_usd = round(self.spent_usd + cost, 10)
        self.requests += 1
        self.input_tokens += tokens
        if unreadable:
            raise RuntimeError(f"Jev's reply cannot be read ({unreadable})")
        return reply.get("answers")


def ranker_names() -> list[str]:
    return sorted(RANKERS)


RANKERS = {"mock": MockRanker, "laya": LayaRanker, "jev": JevRanker}


def get_ranker(name: str, **spending) -> Ranker:
    """`spending` is `allow_paid` and `paid_budget_usd`, for the one that spends."""
    if name not in RANKERS:
        raise ValueError(
            f"unknown ranker: {name!r} (available: {', '.join(ranker_names())})")
    return JevRanker(**spending) if name == "jev" else RANKERS[name]()

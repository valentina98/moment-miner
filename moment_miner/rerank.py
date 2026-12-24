"""A second look at the first hits of a search: a hosted model reads the
speech and the captions stored for them and names those that fit the query."""
import random
import re

from .captions import THINKING_ROOM, CaptionBackend

MODEL = "claude-haiku-5-5"
# The search's own hits wait for the answer, which takes about 3 s, and are
# good enough without it: one try, not the three that a caption gets.
CLIENT = {"timeout": 15.0, "retries": 0}
FIRST = 20
# The constant of the reciprocal-rank fusion in `store.py`, so a hit's score
# stays on the same scale.
K = 60

PROMPT = """\
Below are {n} clips of about 8 seconds from somebody's own videos, each with a description of what it shows.

{clips}

Somebody searches these videos for: "{query}". Which clips show it? Several clips can come from one video, so look at what happens in each and not only at the place. Answer with the clip numbers only, comma-separated, the best match first, or "none"."""


def rerank(query: str, hits: list[dict], backend: CaptionBackend) -> list[dict]:
    """`hits` in a new order: the rank the model gives a hit is added to the
    one it has, by reciprocal rank. Adding, not replacing: where the stored
    words say little about the query, the model's own order is the worse one."""
    first = hits[:FIRST]
    if not any(h["text"] for h in first):
        raise RuntimeError("no captions or speech are stored for these hits")
    # In the search's order the model could just repeat it.
    random.Random(query).shuffle(first)
    clips = "\n".join(f"Clip {n}: {h['text']}" for n, h in enumerate(first, 1))
    backend.preflight()
    reply = backend.ask([], PROMPT.format(n=len(first), clips=clips, query=query), THINKING_ROOM)
    # Only a bare list counts: a sentence can hold other numbers, and an
    # explanation below the list can name clips it rejects.
    answer = reply.strip().partition("\n")[0]
    numbers = re.findall(r"\d+", answer) if re.fullmatch(r"[\d\s,]+", answer) else []
    named = [n for n in dict.fromkeys(map(int, numbers)) if 0 < n <= len(first)]
    if not named:
        raise RuntimeError(f"the model named none of the first {len(first)} segments, "
                           f"it answered {answer[:80]!r}")
    rank = {first[n - 1]["id"]: r for r, n in enumerate(named)}
    scored = [dict(h, score=1 / (K + i) + (1 / (K + rank[h["id"]]) if h["id"] in rank else 0))
              for i, h in enumerate(hits)]
    return sorted(scored, key=lambda h: -h["score"])

import contextlib
import csv
import json
import sqlite3
import types
from pathlib import Path

import numpy as np
import pytest

from moment_miner.axes import Axes
from moment_miner.captions import (
    PRICES,
    CaptionCache,
    ClaudeCaptionBackend,
    MissingCaptionCredentials,
    MockCaptionBackend,
    ModelRefused,
    SecondRequestFailed,
    get_caption_backend,
    resolve_api_key,
    still_times,
    caption_values,
    fills_axes,
    model_price,
    parse_axes,
    refuses,
)


from .conftest import requires_ffmpeg, requires_permissions, requires_unix

SHIPPED = Axes()
GENERAL = SHIPPED.asked(SHIPPED.prompt("general"))


def frames(n=8, h=48, w=64):
    return np.zeros((n, h, w, 3), dtype=np.uint8)


def usage(input_tokens=1000, output_tokens=100):
    return types.SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)


class FakeMessages:
    """Stands in for client.messages — records the request, returns one block."""

    def __init__(self, text="a person vaults a rail in a concrete plaza"):
        self.text = text
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        block = types.SimpleNamespace(type="text", text=self.text)
        return types.SimpleNamespace(content=[block], usage=usage())


def fake_client(text="a person vaults a rail in a concrete plaza"):
    return types.SimpleNamespace(messages=FakeMessages(text))


# --- the API key -----------------------------------------------------------

KEY = {"ANTHROPIC_API_KEY": "sk-test"}
PAID = {"paid_budget_usd": 1.0}


@pytest.mark.parametrize("given", [
    {}, {"paid_budget_usd": 0}, {"paid_budget_usd": -1}, {"paid_budget_usd": float("inf")},
    {"paid_budget_usd": float("nan")},
])
def test_a_key_is_refused_without_a_limit_on_the_spending(given):
    with pytest.raises(MissingCaptionCredentials, match="needs a limit: --paid-budget-usd"):
        resolve_api_key(KEY, **given)


def test_a_key_is_used_with_a_budget():
    assert resolve_api_key(KEY, **PAID) == "sk-test"


@pytest.mark.parametrize("env", [{}, {"ANTHROPIC_API_KEY": ""}, {"ANTHROPIC_API_KEY": "  "}])
def test_no_key_is_an_error_naming_it(env):
    with pytest.raises(MissingCaptionCredentials, match="no ANTHROPIC_API_KEY"):
        resolve_api_key(env, **PAID)


def test_the_client_gets_the_key_and_a_timeout(monkeypatch):
    captured = {}

    class FakeAnthropic:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(
        __import__("sys").modules, "anthropic",
        types.SimpleNamespace(Anthropic=FakeAnthropic),
    )
    ClaudeCaptionBackend("claude-haiku-5-5", env=KEY, **PAID).client
    assert captured == {"api_key": "sk-test", "timeout": 60.0, "max_retries": 2}


# --- captioning -----------------------------------------------------------

def test_caption_sends_every_still_it_is_given_and_returns_text():
    client = fake_client()
    be = ClaudeCaptionBackend("claude-haiku-4-5", client=client)
    out = be.caption(frames(2), span=8.0)
    assert SHIPPED.joined(out) == "a person vaults a rail in a concrete plaza, unclear, unclear, unclear, unclear"
    assert out["action"] == "a person vaults a rail in a concrete plaza"
    content = client.messages.calls[0]["messages"][0]["content"]
    assert sum(1 for b in content if b["type"] == "image") == 2
    assert content[-1]["type"] == "text"
    assert client.messages.calls[0]["model"] == "claude-haiku-4-5"


def test_stills_sit_at_slice_centres_one_a_second():
    assert still_times(10.0, 18.0) == [10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 16.5, 17.5]
    assert still_times(0.0, 8.0, 0.25) == [2.0, 6.0]


def test_a_half_still_rounds_up():
    assert len(still_times(0.0, 10.0, 0.25)) == 3
    assert len(still_times(0.0, 14.0, 0.25)) == 4


def test_a_shorter_window_gets_fewer_stills_and_never_none():
    assert len(still_times(0.0, 4.0)) == 4
    assert still_times(0.0, 0.4) == [0.2]


def test_the_last_still_falls_in_the_final_second():
    """In this footage the trick lands and recording stops at a window's end."""
    for t1 in (3.0, 8.0, 9.92, 12.0):
        assert t1 - still_times(0.0, t1)[-1] < 1.0


def test_preflight_raises_before_any_video_is_touched():
    be = ClaudeCaptionBackend("claude-haiku-5-5", env={})
    with pytest.raises(MissingCaptionCredentials):
        be.preflight()


def test_backend_selection():
    assert isinstance(get_caption_backend("mock"), MockCaptionBackend)
    assert get_caption_backend("claude-haiku-4-5").name == "claude-haiku-4-5"
    with pytest.raises(ValueError, match="unknown caption backend"):
        get_caption_backend("gemini-2.5-flash")


# --- the caption cache in the data folder ----------------------------------

def test_cache_is_one_db_in_the_data_folder(tmp_path):
    sc = CaptionCache(tmp_path / "data")
    sc.put("a:0.0", 0.0, 8.0, parse_axes("a caption", GENERAL, SHIPPED), "claude-haiku-4-5")
    assert (tmp_path / "data" / "captions.db").is_file()
    [row] = sc.rows()
    assert row["id"] == "a:0.0" and row["video_id"] == "a"
    assert row["action"] == "a caption"
    assert row["caption"] == "a caption, unclear, unclear, unclear, unclear"
    assert row["model"] == "claude-haiku-4-5"


def test_a_caption_is_kept_the_moment_it_is_bought(tmp_path):
    """No flush, no close: a pass killed right after `put` still has it."""
    CaptionCache(tmp_path / "data").put("a:0.0", 0.0, 8.0, parse_axes("cached", GENERAL, SHIPPED), "m")
    import sqlite3
    other = sqlite3.connect(str(tmp_path / "data" / "captions.db"))
    assert ("action", "cached") in other.execute("SELECT axis, value FROM captions").fetchall()
    assert CaptionCache(tmp_path / "data").get({"id": "a:0.0", "t1": 8.0})["action"] == "cached"
    assert CaptionCache(tmp_path / "data").get({"id": "a:4.0", "t1": 12.0}) is None


def test_a_caption_belongs_to_its_time_span(tmp_path):
    cache = CaptionCache(tmp_path)
    cache.put("a:0.0", 0.0, 8.0, parse_axes("long", GENERAL, SHIPPED), "m")
    short = {"id": "a:0.0", "t0": 0.0, "t1": 4.0}
    assert cache.get(short) is None and cache.holds_other_window(short, 60.0)
    # The same window, on a video whose length is read a little differently.
    same = {"id": "a:0.0", "t0": 0.0, "t1": 8.02}
    assert cache.get(same)["action"] == "long" and not cache.holds_other_window(same, 60.0)
    assert not cache.holds_other_window({"id": "a:4.0", "t0": 4.0, "t1": 8.0}, 60.0)


def test_another_stride_is_not_another_window(tmp_path):
    from moment_miner.indexer import windows

    def conflicts(duration, before, after):
        cache = CaptionCache(tmp_path, f"{duration} {before}")
        for t0, t1 in windows(duration, *before):
            cache.put(f"a:{t0}", t0, t1, parse_axes("x", GENERAL, SHIPPED), "m")
        return any(cache.holds_other_window({"id": f"a:{t0}", "t0": t0, "t1": t1}, duration)
                   for t0, t1 in windows(duration, *after))

    for duration in (7.0, 13.0, 14.5, 20.0, 33.3, 61.7):
        assert not conflicts(duration, (8, 4), (8, 2)) and not conflicts(duration, (8, 2), (8, 4))
        assert conflicts(duration, (8, 4), (4, 4)) and conflicts(duration, (4, 4), (8, 4))


def test_caption_sets_are_kept_apart(tmp_path):
    CaptionCache(tmp_path / "data").put("a:0.0", 0.0, 8.0, parse_axes("one", GENERAL, SHIPPED), "m")
    trial = CaptionCache(tmp_path / "data", "trial")
    assert trial.get({"id": "a:0.0", "t1": 8.0}) is None
    trial.put("a:0.0", 0.0, 8.0, parse_axes("two", GENERAL, SHIPPED), "m")
    assert CaptionCache(tmp_path / "data").get({"id": "a:0.0", "t1": 8.0})["action"] == "one"
    assert trial.sets() == [("default", 1), ("trial", 1)]


def test_a_caption_is_a_row_per_axis_and_per_thing_and_a_new_one_replaces_them_all(tmp_path):
    cache = CaptionCache(tmp_path)

    def rows():
        return cache.conn.execute("SELECT axis, item, value FROM captions ORDER BY rowid").fetchall()

    cache.put("a:0.0", 0.0, 8.0, parse_axes("climbing, a man, old fort, sunny, tower,rope, tower",
                                            GENERAL, SHIPPED), "m")
    assert [tuple(r) for r in rows()] == [
        ("action", 0, "climbing"), ("who", 0, "a man"), ("scene", 0, "old fort"),
        ("light", 0, "sunny"), ("things", 0, "tower"), ("things", 1, "rope"), ("things", 2, "tower")]
    assert cache.get({"id": "a:0.0", "t1": 8.0})["things"] == "tower, rope, tower"
    cache.put("a:0.0", 0.0, 8.0, parse_axes("vault, a man, park, night, a kong, clean",
                                            SHIPPED.asked(SHIPPED.prompt("parkour")), SHIPPED), "m")
    assert [tuple(r) for r in rows()] == [
        ("action", 0, "vault"), ("who", 0, "a man"), ("scene", 0, "park"),
        ("light", 0, "night"), ("move", 0, "a kong, clean")]


@pytest.mark.parametrize("name", ["captions.db", "manifest.db"])
@pytest.mark.parametrize("number, says", [
    (0, "by an older version of mm, and has to be converted once"),
    (99, "by a newer version of mm: update this one"),
])
def test_a_database_of_another_format_is_refused_in_one_line(tmp_path, name, number, says):
    from click.testing import CliRunner

    from moment_miner.cli import main

    with contextlib.closing(sqlite3.connect(tmp_path / name)) as db, db:
        db.execute("CREATE TABLE captions (caption_set TEXT, id TEXT, video_id TEXT, action TEXT)")
        db.execute(f"PRAGMA user_version = {number}")
    before = (tmp_path / name).read_bytes()
    for command in (["status"], ["index", str(tmp_path), "--backend", "mock"]):
        result = CliRunner().invoke(main, ["--data-dir", str(tmp_path), *command])
        assert result.exit_code == 1 and f"{name} was written {says}" in result.output
        assert "Error: " in result.output and isinstance(result.exception, SystemExit)
    assert (tmp_path / name).read_bytes() == before


def test_a_changed_table_has_a_new_format_number():
    """Fails when a table is changed or added. Raise FORMAT if a table that data
    folders have already was changed, then put the new pair here."""
    import zlib

    from moment_miner import batches, captions, manifest, marks

    def tables(*schemas):
        with contextlib.closing(sqlite3.connect(":memory:")) as db:
            db.executescript("".join(schemas))
            return zlib.crc32(repr([(t, db.execute(f"PRAGMA table_info({t})").fetchall()) for (t,) in db.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name").fetchall()]).encode())

    assert (manifest.FORMAT, tables(manifest._SCHEMA)) == (1, 160984503)
    assert (captions.FORMAT, tables(
        captions._SCHEMA, captions._SEARCH_SET, marks._SCHEMA, batches._SCHEMA)) == (1, 4196701002)


def test_an_axis_no_longer_in_use_stays_out_of_search_until_it_is_deleted(tmp_path):
    from click.testing import CliRunner

    from moment_miner.cli import main

    cache, segment = CaptionCache(tmp_path), {"id": "a:0.0", "t1": 8.0}
    axes = {**parse_axes("toast, a man, hall, indoors, table", GENERAL, SHIPPED), "mood": "cheerful"}
    for name in ("default", "trial"):
        CaptionCache(tmp_path, name).put("a:0.0", 0.0, 8.0, axes, "m")
    assert cache.get(segment) == axes
    text, fields = SHIPPED.search_fields(axes)
    assert text == "toast, a man, hall, indoors, table" and "mood" not in fields
    cache.export(tmp_path / "all.csv")
    [row] = csv.DictReader((tmp_path / "all.csv").open())
    assert row["mood"] == "cheerful" and "cheerful" not in row["caption"]

    def drop(*args, answer=None):
        return CliRunner().invoke(main, ["--data-dir", str(tmp_path), "caption-drop", *args],
                                  input=answer)

    in_use = drop("light", "--yes")
    assert in_use.exit_code == 1 and "unused: mood" in in_use.output
    assert drop("mood", answer="n\n").exit_code == 1 and "mood" in cache.get(segment)
    assert "deleted: 'mood' from 2 caption(s)" in drop("mood", answer="y\n").output
    del axes["mood"]
    assert cache.get(segment) == CaptionCache(tmp_path, "trial").get(segment) == axes


def test_an_exported_set_has_every_column_but_the_set(tmp_path):
    sc = CaptionCache(tmp_path / "data", "trial")
    for t0 in (4.0, 0.0):
        sc.put(f"a:{t0}", t0, t0 + 8, parse_axes(f"at {t0}", GENERAL, SHIPPED), "m")
    assert sc.export(tmp_path / "trial.csv") == 2
    rows = list(csv.DictReader((tmp_path / "trial.csv").open()))
    assert [r["id"] for r in rows] == ["a:0.0", "a:4.0"]
    assert list(rows[0]) == ["id", "video_id", "t0", "t1", "action", "who", "scene",
                             "light", "things", "move", "caption", "model", "written"]


def test_an_unwritable_cache_fails_before_spending(tmp_path, monkeypatch):
    """Tests run as root in the container, where a 0o500 dir is no barrier —
    so raise the OSError a read-only mount would raise."""
    def read_only(*a, **k):
        raise OSError("Read-only file system")

    monkeypatch.setattr(Path, "mkdir", read_only)
    with pytest.raises(RuntimeError, match="cannot write captions"):
        CaptionCache(tmp_path / "data")


# --- the indexer path -----------------------------------------------------

def test_indexing_never_captions(tmp_path, monkeypatch):
    from moment_miner import indexer
    from moment_miner.embeddings.mock import MockBackend

    monkeypatch.setattr(indexer, "probe", lambda p: {
        "duration": 8.0, "video_duration": 0.0, "has_audio": True, "container": "mov,mp4"})
    monkeypatch.setattr(indexer, "extract_windows",
                        lambda path, spans, **k: ((t0, t1, frames(8) + np.arange(8, dtype=np.uint8)[:, None, None, None])
                                                  for t0, t1 in spans))

    video = tmp_path / "a.mp4"
    video.write_bytes(b"x")
    row = {"id": "a", "path": str(video), "size": 1, "mtime": video.stat().st_mtime}

    class M:
        def pending(self, settings=None, folder=None): return [row]
        def why_pending(self, row, settings): return "new or changed file"
        def transcript_between(self, *a): return "spoken words"
        def forget_settings(self, *a): pass
        def rotation(self, path): return None
        def mark_done(self, *a, **k): pass
        def add_picture(self, *a): pass
        def mark_error(self, *a): raise AssertionError("indexing failed")

    class S:
        def __init__(self): self.rows = []
        def delete_path(self, p): pass
        def delete_copies(self, *a): pass
        def add(self, rows): self.rows += rows
        def merge_small_files(self): pass
        def rebuild_fts(self): pass

    class E(MockBackend):
        def embed_segment(self, f): return np.zeros(4, dtype=np.float32)

    store = S()
    counts = indexer.index_pending(M(), store, E(), use_asr=False, log=lambda *a: None)
    assert "captioned" not in counts
    assert all(r["text"] == "spoken words" for r in store.rows)
    assert not (tmp_path / "captions.db").exists()


def test_the_price_of_a_batched_caption_counts_each_picture_in_its_own_shape():
    be = ClaudeCaptionBackend("claude-haiku-5-5", env=KEY, **PAID)
    small, large = np.zeros((90, 160, 3), np.uint8), np.zeros((640, 360, 3), np.uint8)
    usd = lambda *stills: be.batch_request(list(stills), 8.0)[1]
    assert usd(small, large) == pytest.approx((usd(small, small) + usd(large, large)) / 2)


# --- the standalone pass over an existing index ---------------------------

class Recording(MockCaptionBackend):
    name = "recording"

    def __init__(self, text="kong vault over a rail"):
        self.text, self.shapes = text, []

    def caption(self, frames, span):
        self.shapes.append((len(frames), *frames[0].shape))
        return parse_axes(self.text, GENERAL, SHIPPED)


class Refuses(MockCaptionBackend):
    def caption(self, *a, **k):
        raise AssertionError("bought a caption the cache already had")


def _indexed(tmp_path, synthetic_video):
    from moment_miner.embeddings.mock import MockBackend
    from moment_miner.indexer import index_pending
    from moment_miner.manifest import Manifest
    from moment_miner.store import SegmentStore

    manifest = Manifest(tmp_path / "data" / "manifest.db")
    manifest.scan(synthetic_video.parent)
    store = SegmentStore(tmp_path / "data", "mock")
    index_pending(manifest, store, MockBackend(), use_asr=False, log=lambda *a: None)
    return manifest, store


def _fts(store, query):
    return store.table.search(query, query_type="fts").limit(100).to_list()


def _read_only(monkeypatch):
    """Every SQLite file opens read-only, which holds for root too."""
    import sqlite3

    connect = sqlite3.connect
    monkeypatch.setattr("moment_miner.captions.sqlite3.connect",
                        lambda path, **kwargs: connect(f"file:{path}?mode=ro", uri=True, **kwargs))


@requires_ffmpeg
def test_a_stopped_change_to_another_window_goes_on_without_force(tmp_path, synthetic_video):
    from moment_miner.indexer import caption_indexed

    class Refused(MockCaptionBackend):
        def caption(self, frames, span):
            raise MissingCaptionCredentials("the key is refused")

    class StopsAfterOne(MockCaptionBackend):
        def caption(self, frames, span):
            if self.name == "stopped":
                raise MissingCaptionCredentials("the budget is reached")
            self.name = "stopped"
            return super().caption(frames, span)

    manifest, store = _indexed(tmp_path, synthetic_video)

    def run(backend, **kwargs):
        return caption_indexed(manifest, store, backend, synthetic_video.parent,
                               data_dir=tmp_path / "data", log=lambda *a: None, **kwargs)

    run(MockCaptionBackend())
    with contextlib.closing(sqlite3.connect(tmp_path / "data" / "captions.db")) as db, db:
        db.execute("UPDATE captions SET t1 = t1 - 4")  # as if of another --window
    with pytest.raises(RuntimeError, match="holds captions of another --window for 2 of these"):
        run(MockCaptionBackend())

    def no(stills, needed):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(MockCaptionBackend(), force=True, confirm=no)
    assert len(CaptionCache(tmp_path / "data").rows()) == 2
    with pytest.raises(MissingCaptionCredentials):
        run(Refused(), force=True)
    assert len(CaptionCache(tmp_path / "data").rows()) == 2
    with pytest.raises(MissingCaptionCredentials):
        run(StopsAfterOne(), force=True)
    rest = run(MockCaptionBackend())
    assert (rest["captioned"], rest["reused"]) == (1, 1)


class Counting(MockCaptionBackend):
    def __init__(self):
        super().__init__()
        self.asked = 0

    def caption(self, frames, span):
        self.asked += 1
        return super().caption(frames, span)


@requires_ffmpeg
def test_a_caption_cache_that_cannot_be_written_stops_before_any_request(tmp_path, synthetic_video,
                                                                          monkeypatch):
    from moment_miner.indexer import caption_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    CaptionCache(tmp_path / "data")
    _read_only(monkeypatch)
    backend = Counting()
    with pytest.raises(RuntimeError, match="cannot write captions to .*captions.db"):
        caption_indexed(manifest, store, backend, synthetic_video.parent,
                        data_dir=tmp_path / "data", log=lambda *a: None)
    assert backend.asked == 0


@requires_ffmpeg
def test_a_read_only_cache_that_holds_every_caption_still_fills_the_index(tmp_path, synthetic_video,
                                                                           monkeypatch):
    from moment_miner.indexer import caption_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    data = tmp_path / "data"
    caption_indexed(manifest, store, Counting(), synthetic_video.parent, data_dir=data,
                    log=lambda *a: None)
    _read_only(monkeypatch)
    backend = Counting()
    counts = caption_indexed(manifest, store, backend, synthetic_video.parent, data_dir=data,
                             log=lambda *a: None)
    assert backend.asked == 0 and counts["reused"] == 2 and counts["errors"] == 0
    with pytest.raises(RuntimeError, match="cannot write captions"):
        caption_indexed(manifest, store, backend, synthetic_video.parent, data_dir=data,
                        force=True, log=lambda *a: None)


@requires_ffmpeg
@requires_permissions
def test_a_read_only_data_folder_is_one_error_line(tmp_path, synthetic_video):
    from click.testing import CliRunner

    from moment_miner.cli import main
    from moment_miner.indexer import caption_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    data = tmp_path / "data"
    caption_indexed(manifest, store, Counting(), synthetic_video.parent, data_dir=data,
                    log=lambda *a: None)
    folders = [data, *(p for p in data.rglob("*") if p.is_dir())]
    for folder in folders:
        folder.chmod(0o555)
    try:
        result = CliRunner().invoke(main, [
            "--data-dir", str(data), "caption", str(synthetic_video.parent),
            "--backend", "mock", "--model", "mock"])
    finally:
        for folder in folders:
            folder.chmod(0o755)
    assert isinstance(result.exception, SystemExit) and result.exit_code == 1, result.exception
    [line] = [l for l in result.output.splitlines() if "error:" in l.lower()]
    assert "Permission denied" in line


@requires_ffmpeg
def test_credentials_are_needed_only_by_a_pass_that_buys(tmp_path, synthetic_video):
    """With every caption in the cache a fresh index is filled without them;
    with one missing, the pass stops before it touches any video."""
    from moment_miner.indexer import caption_indexed

    class NoCredentials(MockCaptionBackend):
        def preflight(self):
            raise MissingCaptionCredentials("no credentials")

    manifest, store = _indexed(tmp_path, synthetic_video)
    said = []
    with pytest.raises(MissingCaptionCredentials):
        caption_indexed(manifest, store, NoCredentials(), synthetic_video.parent,
                        data_dir=tmp_path / "data", log=said.append)
    assert said == []
    caption_indexed(manifest, store, MockCaptionBackend(), synthetic_video.parent,
                    data_dir=tmp_path / "data", log=lambda *a: None)
    counts = caption_indexed(manifest, store, NoCredentials(), synthetic_video.parent,
                             data_dir=tmp_path / "data", log=lambda *a: None)
    assert counts["reused"] == 2 and counts["captioned"] == 0
    with pytest.raises(MissingCaptionCredentials):
        caption_indexed(manifest, store, NoCredentials(), synthetic_video.parent,
                        data_dir=tmp_path / "data", force=True, log=lambda *a: None)


@requires_permissions
def test_a_cache_in_a_folder_that_cannot_be_written_fails_the_write_check(tmp_path):
    CaptionCache(tmp_path)
    tmp_path.chmod(0o555)
    try:
        with pytest.raises(RuntimeError, match="cannot write captions"):
            CaptionCache(tmp_path).check_writable()
    finally:
        tmp_path.chmod(0o755)


@requires_ffmpeg
def test_caption_pass_over_an_existing_index(tmp_path, synthetic_video):
    from moment_miner.indexer import caption_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    before = {r["id"]: list(map(float, r["vector"]))
              for r in store.table.search().limit(100).to_list()}
    assert _fts(store, "kong") == []

    be = Recording()
    counts = caption_indexed(manifest, store, be, synthetic_video.parent,
                             data_dir=tmp_path / "data", log=lambda *a: None)

    assert counts["captioned"] == len(before) == 2 and counts["unfilled"] == 0
    rows = store.table.search().limit(100).to_list()
    assert all(r["text"] == "kong vault over a rail, unclear, unclear, unclear, unclear"
               for r in rows)
    assert {r["id"]: list(map(float, r["vector"])) for r in rows} == before
    assert {h["id"] for h in _fts(store, "kong")} == set(before)
    vid = next(iter(before)).split(":")[0]
    cache = CaptionCache(tmp_path / "data")
    assert all(cache.get(r)["action"] == "kong vault over a rail" for r in rows)


@requires_ffmpeg
def test_a_caption_request_that_never_answers_fails_its_video_not_the_pass(
        tmp_path, synthetic_video, monkeypatch):
    import socket
    import threading

    from moment_miner.indexer import caption_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    held = []
    stop = threading.Event()

    def accept_and_say_nothing():
        server.settimeout(0.2)
        while not stop.is_set():
            try:
                held.append(server.accept()[0])
            except socket.timeout:
                pass

    thread = threading.Thread(target=accept_and_say_nothing, daemon=True)
    thread.start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.getsockname()[1]}")
    be = ClaudeCaptionBackend("claude-haiku-5-5", env=KEY, timeout=0.5, **PAID)
    try:
        counts = caption_indexed(manifest, store, be, synthetic_video.parent,
                                 data_dir=tmp_path / "data",
                                 log=lambda *a: None)
    finally:
        stop.set()
        thread.join()
        for c in held:
            c.close()
        server.close()
    assert counts["errors"] == 2 and counts["captioned"] == 0
    assert held, "the request never reached the server"
    # Each try is counted as a reply of full length, at $0.50 per million tokens.
    assert be.spent_usd == round(len(held) * be.max_tokens * 0.50 / 1e6, 10)


@contextlib.contextmanager
def _api(monkeypatch, *replies):
    """A local stand-in for the API: gives each (status, body) in turn, the last
    one to every later request, and yields the keys it was sent."""
    import http.server
    import threading

    seen = []

    class Reply(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            status, body = replies[min(len(seen), len(replies) - 1)]
            seen.append(self.headers.get("x-api-key")
                        or self.headers.get("Authorization", "").removeprefix("Bearer "))
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("x-should-retry", "false")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Reply)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_address[1]}")
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_address[1]}")
    try:
        yield seen
    finally:
        server.shutdown()


def _error(status, kind, message, code=None):
    error = {"type": kind, "message": message}
    if code:
        error["details"] = {"error_code": code}
    return status, {"type": "error", "error": error}


SPEND_LIMIT = _error(400, "invalid_request_error", "You have reached your specified API usage "
                     "limits. You will regain access on 2027-01-01 at 00:00 UTC.")
NO_CREDITS = _error(400, "invalid_request_error", "Your credit balance is too low to access the "
                    "Anthropic API. Please go to Plans & Billing to upgrade or purchase credits.")
BAD_IMAGE = _error(400, "invalid_request_error", "Could not process image")
CAPTION = "kong vault, one person, plaza, sunny, rail"


def _bought(text, output_tokens=1):
    """A reply; a million output tokens cost $0.50 on the default model."""
    return 200, {"id": "msg_1", "type": "message", "role": "assistant",
                 "model": "claude-haiku-5-5", "stop_reason": "end_turn", "stop_sequence": None,
                 "usage": {"input_tokens": 0, "output_tokens": output_tokens},
                 "content": [{"type": "text", "text": text}]}


@requires_ffmpeg
@pytest.mark.parametrize("status, kind", [(401, "authentication_error"), (403, "permission_error")])
def test_a_refused_key_stops_the_caption_run_at_its_first_request(
        tmp_path, synthetic_video, monkeypatch, status, kind):
    from moment_miner.indexer import caption_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    be = ClaudeCaptionBackend("claude-haiku-5-5", env=KEY, **PAID)
    with _api(monkeypatch, _error(status, kind, "refused")) as seen:
        with pytest.raises(MissingCaptionCredentials, match="refused ANTHROPIC_API_KEY"):
            caption_indexed(manifest, store, be, synthetic_video.parent,
                            data_dir=tmp_path / "data", log=lambda *a: None)
    assert seen == ["sk-test"]


@pytest.mark.parametrize("reply, stops", [
    (SPEND_LIMIT, True),
    (_error(400, "invalid_request_error", "You have reached your specified workspace API usage "
            "limits. You will regain access on 2027-01-01 at 00:00 UTC."), True),
    (NO_CREDITS, True),
    (_error(402, "billing_error", "There is an issue with your billing"), True),
    (_error(429, "rate_limit_error", "You have reached your API usage limits",
            "enforced_spend_limit_reached"), True),
    (_error(429, "rate_limit_error", "Contract limit", "contract_spend_limit_reached"), True),
    (BAD_IMAGE, False),
    (_error(429, "rate_limit_error", "This request would exceed your rate limit"), False),
])
def test_only_an_error_every_request_would_get_stops_a_run(monkeypatch, reply, stops):
    import anthropic

    be = ClaudeCaptionBackend("claude-haiku-5-5", env=KEY, **PAID)
    with _api(monkeypatch, reply):
        with pytest.raises(MissingCaptionCredentials if stops else anthropic.APIStatusError) as e:
            be.caption(frames(1), 1.0)
    assert reply[1]["error"]["message"] in str(e.value)


def _add_first_video(synthetic_video):
    """A one-segment video that a pass reaches before the fixture's two-segment one."""
    import subprocess

    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(synthetic_video), "-c", "copy",
                    "-t", "7", str(synthetic_video.with_name("first.mp4"))],
                   check=True, capture_output=True)


def _mm(monkeypatch, tmp_path, command, folder, *args, answer=None):
    from click.testing import CliRunner

    from moment_miner.cli import main

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    return CliRunner().invoke(main, [
        "--data-dir", str(tmp_path / "data"), command, str(folder), "--backend", "mock",
        "--paid-budget-usd", "1", *([] if answer else ["--yes"]), *args], input=answer)


@requires_ffmpeg
@pytest.mark.parametrize("command, reply, what", [
    ("caption", CAPTION, "2 captions by claude-haiku-5-5 from 16 stills"),
    ("mark", "best 1-2", "marks for 1 video(s) by claude-haiku-5-5 from 10 stills")])
def test_a_paid_run_asks_first_and_the_next_one_knows_what_it_costs(
        tmp_path, synthetic_video, monkeypatch, command, reply, what):
    _indexed(tmp_path, synthetic_video)
    folder = synthetic_video.parent
    with _api(monkeypatch, _bought(reply)) as seen:
        no = _mm(monkeypatch, tmp_path, command, folder, answer="n\n")
        assert no.exit_code == 1 and seen == []
        assert f"estimate: {what}: cost not known" in no.output
        assert "Spend up to $1? [y/N]: n\nAborted!" in no.output

        yes = _mm(monkeypatch, tmp_path, command, folder, answer="y\n")
        assert yes.exit_code == 0 and seen, yes.output
        again = _mm(monkeypatch, tmp_path, command, folder)
        assert "estimate" not in again.output, "nothing is left to buy"
        known = _mm(monkeypatch, tmp_path, command, folder, "--force")
    assert f"estimate: {what}: under $0.01 and 1 min, by what earlier runs here used" in known.output
    assert "Spend up to" not in known.output


def _paid_run(tmp_path, budget=5.0, **kwargs):
    from moment_miner.captions import model_price
    from moment_miner.cli import _PaidRun

    return _PaidRun(tmp_path, MockCaptionBackend(), lambda _: "m marks", budget, True,
                    lambda n: model_price("claude-haiku-5-5", n), **kwargs)


def test_the_estimate_counts_the_stills_and_the_replies_at_the_price_of_their_length(
        tmp_path, capsys):
    from moment_miner.calibrate import add_paid

    # Two runs: 60 tokens a still, 1,000 a reply, half a second a still.
    add_paid(tmp_path, "m marks", requests=1, stills=100, input_tokens=6000,
             output_tokens=1000, timed_stills=100, seconds=50)
    add_paid(tmp_path, "m marks", requests=3, stills=300, input_tokens=18000,
             output_tokens=3000, timed_stills=300, seconds=150)

    def estimate(stills, **kwargs):
        _paid_run(tmp_path, **kwargs).confirm("X", stills)
        return capsys.readouterr().out

    # 1,000 short clips: 10 stills at $0.10 and a reply at $0.50 a million tokens.
    assert estimate([10] * 1000).startswith("estimate: X: about $0.56 and 83 min, by what")
    # A prompt over 100,000 tokens costs five times as much for each token.
    assert estimate([2000] * 10) == (
        "estimate: X: about $0.62 and 167 min, by what earlier runs here used\n")
    assert estimate([2000] * 10, budget=0.25).endswith(
        "that is over --paid-budget-usd 0.25: buying stops there, about 40% of the way\n")
    assert estimate([10] * 1000, share=0.5, takes="mostly within an hour") == (
        "estimate: X: about $0.28, mostly within an hour, by what earlier runs here used\n")


def test_a_batch_says_nothing_about_how_long_single_requests_take(tmp_path, capsys):
    paid = _paid_run(tmp_path, takes="mostly within an hour")
    paid.backend.input_tokens, paid.backend.output_tokens = 600, 1000
    paid.answered(10)
    paid.record()
    _paid_run(tmp_path).confirm("X", [10])
    assert capsys.readouterr().out == (
        "estimate: X: under $0.01, time not known, by what earlier runs here used\n")


def test_a_run_whose_use_cannot_be_kept_still_ends_as_it_did(tmp_path, monkeypatch, capsys):
    from moment_miner import calibrate, guard

    def refuse(*_, **__):
        raise guard.WriteRefused("cannot write calibration.json: No space left on device")

    paid = _paid_run(tmp_path)
    paid.confirm("X", [8])
    paid.backend.output_tokens = 5
    paid.answered(8)
    monkeypatch.setattr(calibrate, "add_paid", refuse)
    paid.record()
    assert capsys.readouterr().err == (
        "warning: cannot write calibration.json: No space left on device\n")


def test_a_request_without_a_reply_does_not_make_the_next_estimate_lower(tmp_path):
    from moment_miner.calibrate import load_rate

    paid = _paid_run(tmp_path)
    paid.confirm("X", [8, 8, 8])
    paid.answered(8)
    paid.backend.input_tokens, paid.backend.output_tokens = 500, 100
    paid.answered(8)
    paid.answered(8)
    paid.record()
    rate = load_rate(tmp_path, "m marks")
    assert (rate["requests"], rate["stills"], rate["input_tokens"]) == (1, 8, 500)


@requires_ffmpeg
@pytest.mark.parametrize("command", ["caption", "mark"])
def test_running_out_of_credits_ends_the_command_in_one_error_line(
        tmp_path, synthetic_video, monkeypatch, command):
    _add_first_video(synthetic_video)
    _indexed(tmp_path, synthetic_video)
    with _api(monkeypatch, NO_CREDITS) as seen:
        result = _mm(monkeypatch, tmp_path, command, synthetic_video.parent)
    assert result.exit_code == 1 and len(seen) == 1, result.output
    [line] = [l for l in result.output.splitlines() if "error:" in l.lower()]
    assert line.startswith("Error: ") and "Your credit balance is too low" in line
    assert "bought so far are kept" in line


@requires_ffmpeg
@pytest.mark.parametrize("command", ["caption", "mark"])
def test_a_request_the_api_rejects_fails_its_video_and_the_command_goes_on(
        tmp_path, synthetic_video, monkeypatch, command):
    _add_first_video(synthetic_video)
    _indexed(tmp_path, synthetic_video)
    with _api(monkeypatch, BAD_IMAGE) as seen:
        result = _mm(monkeypatch, tmp_path, command, synthetic_video.parent)
    # Two videos, of three segments together.
    requests = 3 if command == "caption" else 2
    assert result.exit_code == 1 and len(seen) == requests, result.output
    assert result.output.count("ERROR: ") == requests
    assert f"'errors': {requests}" in result.output
    assert ("3 segment(s) got no caption" in result.output) == (command == "caption")


@requires_ffmpeg
def test_captions_bought_before_the_credits_ran_out_are_kept_and_indexed(
        tmp_path, synthetic_video, monkeypatch):
    _add_first_video(synthetic_video)
    _, store = _indexed(tmp_path, synthetic_video)
    with _api(monkeypatch, _bought(CAPTION, 5000), SPEND_LIMIT) as seen:
        result = _mm(monkeypatch, tmp_path, "caption", synthetic_video.parent)
    assert result.exit_code == 1 and len(seen) == 2, result.output
    assert "test_video.mp4 (2 segments, 16 stills to send, $0.0025 spent so far)" in result.output
    assert [r["action"] for r in CaptionCache(tmp_path / "data").rows()] == ["kong vault"]
    assert [Path(r["path"]).name for r in _fts(store, "kong")] == ["first.mp4"]
    assert store.table.index_stats("text_idx").num_unindexed_rows == 0


@requires_ffmpeg
@pytest.mark.parametrize("command, reply, requests, spent, spent_after", [
    # Three segments at $0.60: the second request passes the $1 budget.
    ("caption", _bought(CAPTION, 1_200_000), 2, "$1.2000", "$0.6000"),
    # Two videos at $1.00: the first reaches it exactly. So does the second
    # run's only request, which leaves nothing to buy, so that run ends normally.
    ("mark", _bought("best 1", 2_000_000), 1, "$1.0000", "$1.0000"),
])
def test_a_spent_budget_ends_the_command_and_the_next_run_buys_the_rest(
        tmp_path, synthetic_video, monkeypatch, command, reply, requests, spent, spent_after):
    _add_first_video(synthetic_video)
    _indexed(tmp_path, synthetic_video)
    with _api(monkeypatch, reply) as seen:
        result = _mm(monkeypatch, tmp_path, command, synthetic_video.parent)
        assert result.exit_code == 1 and len(seen) == requests, result.output
        [line] = [l for l in result.output.splitlines() if "error:" in l.lower()]
        assert line.startswith("Error: ") and f"spent {spent}" in line
        assert "what was bought so far is kept" in line

        result = _mm(monkeypatch, tmp_path, command, synthetic_video.parent)
        assert result.exit_code == 0 and len(seen) == requests + 1, result.output
        assert f"spent: {spent_after}" in result.output

        result = _mm(monkeypatch, tmp_path, command, synthetic_video.parent)
        assert result.exit_code == 0 and len(seen) == requests + 1, result.output
        assert "spent: $0.0000" in result.output


@requires_ffmpeg
@pytest.mark.parametrize("command", ["caption", "mark"])
def test_a_model_without_a_known_price_is_refused_before_any_request(
        tmp_path, synthetic_video, monkeypatch, command):
    _indexed(tmp_path, synthetic_video)
    with _api(monkeypatch, _bought(CAPTION)) as seen:
        result = _mm(monkeypatch, tmp_path, command, synthetic_video.parent,
                     "--model", "claude-haiku-9")
    assert result.exit_code == 1 and seen == [], result.output
    [line] = [l for l in result.output.splitlines() if "error:" in l.lower()]
    assert line.startswith("Error: ") and "'claude-haiku-9'" in line
    assert all(model in line for model in PRICES)


@requires_ffmpeg
def test_caption_pass_decodes_at_its_own_raster(tmp_path, synthetic_video):
    from moment_miner.indexer import caption_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    be = Recording()
    caption_indexed(manifest, store, be, synthetic_video.parent,
                    data_dir=tmp_path / "data", log=lambda *a: None)
    # A still a second: the two 8 s windows take eight each, at the video's
    # own 320x240 rather than the embedding's 456x256.
    assert be.shapes == [(8, 240, 320, 3)] * 2


@requires_ffmpeg
def test_a_portrait_video_is_captioned_from_upright_stills(tmp_path, portrait_video):
    from moment_miner.indexer import caption_indexed

    manifest, store = _indexed(tmp_path, portrait_video)
    be = Recording()
    caption_indexed(manifest, store, be, portrait_video.parent,
                    data_dir=tmp_path / "data", log=lambda *a: None)
    assert be.shapes == [(8, 320, 240, 3)] * 2


@requires_ffmpeg
def test_caption_pass_skips_segments_the_cache_has(tmp_path, synthetic_video):
    from moment_miner.indexer import caption_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    caption_indexed(manifest, store, Recording(), synthetic_video.parent,
                    data_dir=tmp_path / "data", log=lambda *a: None)
    counts = caption_indexed(manifest, store, Refuses(), synthetic_video.parent,
                             data_dir=tmp_path / "data", log=lambda *a: None)
    assert counts["captioned"] == 0 and counts["reused"] == 2

    forced = Recording("backflip off a wall")
    counts = caption_indexed(manifest, store, forced, synthetic_video.parent,
                             force=True, data_dir=tmp_path / "data", log=lambda *a: None)
    assert counts["captioned"] == 2 and len(forced.shapes) == 2
    assert len(_fts(store, "backflip")) == 2
    assert _fts(store, "kong") == []


@requires_ffmpeg
def test_mm_caption_takes_one_video(tmp_path, synthetic_video, portrait_video):
    """Two videos are indexed; naming one captions only its segments."""
    from click.testing import CliRunner

    from moment_miner.cli import main
    from moment_miner.embeddings.mock import MockBackend
    from moment_miner.indexer import index_pending
    from moment_miner.manifest import Manifest
    from moment_miner.store import SegmentStore

    manifest = Manifest(tmp_path / "data" / "manifest.db")
    for video in (synthetic_video, portrait_video):
        manifest.scan(video.parent)
    store = SegmentStore(tmp_path / "data", "mock")
    index_pending(manifest, store, MockBackend(), use_asr=False, log=lambda *a: None)
    assert {Path(r["path"]).name for r in store.segments()} == {"test_video.mp4", "portrait.mp4"}

    def caption(path, *args):
        return CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "caption",
                                         str(path), "--model", "mock", "--backend", "mock", *args])

    result = caption(portrait_video)
    assert result.exit_code == 0, result.output
    assert "'videos': 1, 'captioned': 2" in result.output
    captioned = {Path(r["path"]).name for r in SegmentStore(tmp_path / "data", "mock").segments()
                 if r["text"]}
    assert captioned == {"portrait.mp4"}

    # The folder pass then buys the other video; --force on one video buys
    # that one again and no other.
    assert "'videos': 2, 'captioned': 2, 'reused': 2" in caption(tmp_path).output
    assert "'videos': 1, 'captioned': 2, 'reused': 0" in caption(portrait_video, "--force").output


@pytest.mark.parametrize("case, found", [
    ("the copy here waits", {"here/a.mp4"}),
    ("the copy here is gone", set()),
    ("the holder waits", set()),
    ("the file here changed into the copy", {"here/a.mp4"}),
    ("the file here is another one", set()),
    ("both named, the holder is gone", {"here/a.mp4"}),
    ("both named, the holder is another file", {"here/a.mp4"}),
])
def test_the_segments_of_a_copy_elsewhere_are_read_from_a_file_that_fits_them(tmp_path, case, found):
    from moment_miner.indexer import _indexed_videos, index_settings
    from moment_miner.manifest import Manifest

    manifest, settings = Manifest(tmp_path / "data" / "manifest.db"), index_settings("mock", 8, 4)
    here, holder = tmp_path / "here" / "a.mp4", tmp_path / "other" / "x.mp4"

    def write(path, content):
        path.parent.mkdir(exist_ok=True)
        path.write_text(content)
        manifest.scan(path.parent)

    def rows(path):
        return {"path": str(path), "video_id": manifest.video(str(path))["id"], "t0": 0.0, "t1": 8.0}

    stored = []
    if case == "the file here changed into the copy":
        write(here, "old")
        manifest.mark_done(str(here), 8.0, settings)
        stored.append(rows(here))
    for path in (here, holder):
        write(path, "same")
        manifest.mark_done(str(path), 8.0, settings)
    stored.append(rows(holder))
    if case == "the copy here waits":
        write(here.with_name("b.mp4"), "same")
    if case == "the copy here is gone":
        here.unlink()
    if case == "the holder waits":
        manifest.forget_settings(str(holder), "mock")
    if case == "the file here is another one":
        here.write_text("another")
    if case == "both named, the holder is gone":
        holder.unlink()
    if case == "both named, the holder is another file":
        holder.write_text("another")

    store = types.SimpleNamespace(table_name="segments_mock", segments=lambda: [dict(r) for r in stored])
    folder = tmp_path if case.startswith("both named") else here.parent
    logged = []
    videos = _indexed_videos(manifest, store, folder, logged.append, may_be_empty=True)
    assert {Path(p).relative_to(tmp_path).as_posix() for p in videos} == found
    assert all(r["video_id"] == manifest.video(str(holder))["id"] for v in videos.values() for r in v)
    if "another" in case:
        named = holder if case.startswith("both named") else here
        assert logged == [f"{named}: waits for `mm index`, left out"]


@requires_ffmpeg
def test_mm_caption_refuses_a_file_the_index_does_not_hold(tmp_path, synthetic_video):
    from click.testing import CliRunner

    from moment_miner.cli import main

    _indexed(tmp_path, synthetic_video)
    other = tmp_path / "notes.txt"
    other.write_text("x")
    result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "caption",
                                       str(other), "--model", "mock", "--backend", "mock"])
    assert result.exit_code == 1 and f"no indexed video at {other}" in result.output
    # Refused before anything is written or any credential is looked at.
    assert not (tmp_path / "data" / "captions.db").exists()


@requires_unix
@requires_ffmpeg
def test_mm_caption_takes_a_video_that_is_a_link(tmp_path, synthetic_video):
    """The index holds a linked video under the link's own path."""
    from moment_miner.indexer import caption_indexed

    links = tmp_path / "links"
    links.mkdir()
    (links / "linked.mp4").symlink_to(synthetic_video)
    manifest, store = _indexed(tmp_path, links / "linked.mp4")
    counts = caption_indexed(manifest, store, Recording(), links / "linked.mp4",
                             data_dir=tmp_path / "data", log=lambda *a: None)
    assert counts["videos"] == 1 and counts["captioned"] == 2


@requires_ffmpeg
def test_mm_caption_cli(tmp_path, synthetic_video):
    from click.testing import CliRunner

    from moment_miner.cli import main

    _indexed(tmp_path, synthetic_video)
    result = CliRunner().invoke(main, [
        "--data-dir", str(tmp_path / "data"), "caption", str(synthetic_video.parent),
        "--model", "mock", "--backend", "mock",
        "--caption-set", "trial", "--stills-per-second", "0.375",
    ])
    assert result.exit_code == 0, result.output
    assert "(2 segments, 6 stills to send)" in result.output
    assert "'captioned': 2" in result.output
    rows = CaptionCache(tmp_path / "data", "trial").rows()
    assert CaptionCache(tmp_path / "data").rows() == []
    assert [r["caption"] for r in rows] == [
        "mock caption of 3 frames, one person, over 8.0s, daylight, mock things"] * 2

    unsafe = CliRunner().invoke(main, [
        "--data-dir", str(tmp_path / "data"), "caption", str(synthetic_video.parent),
        "--model", "mock", "--backend", "mock", "--caption-set", "../x"])
    assert unsafe.exit_code != 0 and "letters, digits" in unsafe.output


def test_shipped_prompts_load_and_differ():
    general = SHIPPED.prompt("general")
    parkour = SHIPPED.prompt("parkour")
    assert "{n}" in general and "{span:.0f}" in general
    assert "parkour" in parkour.lower() and "parkour" not in general.lower()


def test_prompt_can_come_from_a_file(tmp_path):
    p = tmp_path / "mine.txt"
    p.write_text("{n} frames, {span:.0f}s")
    assert SHIPPED.prompt(str(p)) == "{n} frames, {span:.0f}s"


def test_prompt_file_needs_no_extension(tmp_path):
    p = tmp_path / "mine"
    p.write_text("{n} frames, {span:.0f}s")
    assert SHIPPED.prompt(str(p)) == "{n} frames, {span:.0f}s"


def test_a_folder_or_empty_name_is_not_read_as_a_prompt_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "parkour").mkdir()
    assert SHIPPED.asked(SHIPPED.prompt("parkour"))[-1] == "move"
    with pytest.raises(ValueError, match="unknown caption prompt: ''"):
        SHIPPED.prompt("")


def test_a_shipped_name_is_not_replaced_by_a_file_of_that_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "general").write_text("{n} frames")
    assert SHIPPED.asked(SHIPPED.prompt("general")) == GENERAL
    assert SHIPPED.prompt("./general") == "{n} frames"


def test_a_prompt_file_is_found_by_its_host_path(tmp_path, monkeypatch):
    inside = tmp_path / "data"
    inside.mkdir()
    (inside / "mine").write_text("{n} frames")
    monkeypatch.setenv("MM_HOST_PATHS", f"{inside}=/home/me/.mm_data")
    assert SHIPPED.prompt("/home/me/.mm_data/mine") == "{n} frames"


def test_every_backend_refuses_an_unknown_prompt():
    for model in ("mock", "claude-haiku-4-5"):
        with pytest.raises(ValueError, match="unknown caption prompt: 'nope'"):
            get_caption_backend(model, prompt="nope")


def test_every_backend_refuses_a_prompt_that_asks_no_axis(tmp_path):
    p = tmp_path / "noaxes"
    p.write_text("{n} frames, {span:.0f}s")
    for model in ("mock", "claude-haiku-4-5"):
        with pytest.raises(ValueError, match="asks no axis"):
            get_caption_backend(model, prompt=str(p))


def test_unknown_prompt_names_the_shipped_ones():
    with pytest.raises(ValueError, match="general"):
        SHIPPED.prompt("nope")


def test_light_is_held_to_its_enum():
    def light(reply):
        return caption_values('{"light": "%s"}' % reply, GENERAL, SHIPPED)["light"]

    assert light("dusk") == "dusk/dawn" and light("Sunny") == "sunny" and light("daylight") == "unclear"
    assert all(light(v) == v for v in SHIPPED.defined["light"]["values"])


def test_things_takes_the_rest_of_the_line_and_a_short_reply_leaves_it_unclear():
    full = parse_axes("swimming, a woman, pink salt lake, sunny, pink water; pier, boat", GENERAL, SHIPPED)
    assert full["light"] == "sunny"
    assert full["things"] == "pink water; pier, boat"
    assert parse_axes("vault over a rail, one person, park, sunny", GENERAL, SHIPPED)["things"] == "unclear"
    assert parse_axes('{"action": "climbing", "things": "stone tower"}', GENERAL, SHIPPED)["things"] == "stone tower"
    listed = '{"action": "climbing", "things": ["stone tower", "ladder"]}'
    assert parse_axes(listed, GENERAL, SHIPPED)["things"] == "stone tower, ladder"


def _read(reply, asked=GENERAL, axes=SHIPPED):
    return list(parse_axes(reply, asked, axes).values())


def test_an_answer_the_model_corrects_is_its_first_complete_caption():
    """Two answers of Claude Haiku 5.5, shortened."""
    assert _read("""action: cycling on rural road, who: a group, rural road with bare hills, sunny, \
things: road bike, yellow bike

Wait, I must follow the format: one line, five parts comma-separated. Let me rewrite.

cycling on country road, two people, paved road past bare hills, sunny, road bike, yellow bike""") == [
        "cycling on rural road", "a group", "rural road with bare hills", "sunny", "road bike, yellow bike"]
    assert _read("""cycle race on a park road, group of cyclists, park road, overcast, wooden bench

Wait, that breaks the format. Correct line:

racing cyclists riding a park road, group of cyclists, overcast, green jersey, wooden bench, trees""") == [
        "cycle race on a park road", "group of cyclists", "park road", "overcast", "wooden bench"]


LINE = "climbing, a man, park, sunny, stone tower"


@pytest.mark.parametrize("reply", [
    f"{LINE}\n\nNote: the light is one of: sunny, overcast, golden hour, dusk/dawn, night, indoors.",
    f"```\n{LINE}\n```", f"\r\n {LINE} \r\n\r\nWait, that is wrong, sorry, it is, sunny, there.",
    f"Here is the caption, as asked:\n{LINE}", f"Here is the caption, as asked:\n\n{LINE}",
    f"climbing, a man, two friends, park, sunny, rope\n\nCorrected:\n\n{LINE}",
    f"climbing, , park, sunny, rope\n\n{LINE}"])
def test_what_stands_around_a_caption_is_left_out(reply):
    assert _read(reply) == LINE.split(", ")


@pytest.mark.parametrize("light", ["unclear", "Unclear.", "shade of a tree"])
def test_a_note_below_a_light_that_is_not_listed_is_not_the_answer(light):
    got = parse_axes(f"climbing, a man, park, {light}, tower\n\nThe stills are dark, blurry, grainy, "
                     "tilted, and cropped.", GENERAL, SHIPPED)
    assert [got[a] for a in ("action", "who", "scene", "things")] == ["climbing", "a man", "park", "tower"]


def test_a_light_that_is_unclear_makes_no_caption_incomplete():
    assert _read(f"running, a man, park, unclear, tower\n\n{LINE}")[0] == "running"


def test_a_note_does_not_replace_parts_without_a_list():
    assert _read("climbing, a man\n\nNote: the face is not visible, so I guessed.", ("action", "who")) == [
        "climbing", "a man"]
    assert _read("chair, table\n\nWait, one more.", ("things",)) == ["chair, table"]


@pytest.mark.parametrize("reply, parts", [
    ("climbing a wall, a man in red, stone fort,\nsunny, stone tower, rope",
     ["climbing a wall", "a man in red", "stone fort", "sunny", "stone tower, rope"]),
    ("climbing, a man, park, sunny, stone tower,\nrope, bench",
     ["climbing", "a man", "park", "sunny", "stone tower, rope, bench"]),
    ("climbing, a man, park,\ncloudy, rope", ["climbing", "a man", "park", "cloudy", "rope"])])
def test_a_caption_that_runs_over_lines_is_read_whole(reply, parts):
    assert fills_axes(reply, GENERAL, SHIPPED)
    assert _read(reply) == parts


def test_a_part_loses_its_label_but_no_other_colon():
    got = parse_axes("Action: score 2:1, who: a man, scene: park, light: sunny, things: sign: exit",
                     GENERAL, SHIPPED)
    assert list(got.values()) == ["score 2:1", "a man", "park", "sunny", "sign: exit"]


def test_an_answer_without_a_complete_line_is_asked_again():
    slip = "climbing, a man, park\n\nWait, that breaks the format:\n\nclimbing, a man, park, sunny"
    client = replies(slip, "climbing, a man, park, sunny, stone tower")
    be = ClaudeCaptionBackend("claude-haiku-4-5", client=client)
    assert be.caption(frames(8), span=8.0)["things"] == "stone tower"
    assert len(client.messages.calls) == 2 and be.unfilled == 0


def test_a_clip_axis_the_prompt_never_asked_is_not_settled():
    asked = ("action", "things")
    rows = [parse_axes("climbing, stone tower", asked, SHIPPED), parse_axes("climbing, ladder", asked, SHIPPED)]
    assert SHIPPED.settled(rows) == {}


def replies(*texts):
    """A client whose successive requests get successive replies."""
    client = fake_client()
    queue = list(texts)

    def create(**kwargs):
        client.messages.calls.append(kwargs)
        block = types.SimpleNamespace(type="text", text=queue.pop(0))
        return types.SimpleNamespace(content=[block], usage=usage())

    client.messages.create = create
    return client


SEMICOLONS = "cliff diving;a man;rocky cliffs;sunny;ocean waves"


def test_a_reply_missing_an_axis_is_asked_again():
    client = replies(SEMICOLONS, "cliff diving, a man, rocky cliffs, sunny, ocean waves")
    be = ClaudeCaptionBackend("claude-haiku-4-5", client=client)
    assert be.caption(frames(8), span=8.0)["who"] == "a man"
    assert len(client.messages.calls) == 2 and be.unfilled == 0


def test_a_request_is_priced_by_its_model_and_its_own_prompt_length():
    assert model_price("claude-haiku-5-5", 100_000) == (0.10, 0.50)
    assert model_price("claude-haiku-5-5", 100_001) == (0.50, 2.50)
    assert model_price("claude-opus-5-6", 100_001) == (4, 20)
    assert model_price("claude-haiku-4-5-20251001") == (1, 5)
    assert model_price("claude-haiku-9") is None


# The fake usage, 1,000 tokens in and 100 out, costs $0.0015 on Haiku 4.5.

def test_the_second_ask_is_counted():
    be = ClaudeCaptionBackend("claude-haiku-4-5", client=replies(SEMICOLONS, SEMICOLONS))
    be.caption(frames(1), span=1.0)
    assert be.spent_usd == 0.003


def test_a_reply_cut_off_at_the_limit_is_counted():
    reply = types.SimpleNamespace(stop_reason="max_tokens", content=[], usage=usage())
    client = types.SimpleNamespace(messages=types.SimpleNamespace(create=lambda **k: reply))
    be = ClaudeCaptionBackend("claude-haiku-4-5", client=client)
    with pytest.raises(RuntimeError, match="cut off"):
        be.caption(frames(1), span=1.0)
    assert be.spent_usd == 0.0015


def test_a_budget_the_first_ask_reached_stops_the_second():
    client = replies(SEMICOLONS, SEMICOLONS)
    be = ClaudeCaptionBackend("claude-haiku-4-5", client=client, paid_budget_usd=0.0015)
    with pytest.raises(SecondRequestFailed) as failed:
        be.caption(frames(1), span=1.0)
    assert isinstance(failed.value.cause, MissingCaptionCredentials) and failed.value.again
    assert "spent $0.0015" in str(failed.value)
    assert failed.value.axes["action"] == SEMICOLONS and len(client.messages.calls) == 1


REFUSAL = "I'm sorry, but I can't describe people."


@requires_ffmpeg
def test_a_refusal_after_an_incomplete_answer_leaves_that_one_for_good(
        tmp_path, synthetic_video, monkeypatch):
    _indexed(tmp_path, synthetic_video)
    folder = synthetic_video.parent
    with _api(monkeypatch, _bought("wall flip"), _bought(REFUSAL), _bought(CAPTION)) as seen:
        result = _mm(monkeypatch, tmp_path, "caption", folder)
    assert result.exit_code == 0 and len(seen) == 3, result.output
    assert "stored with a part missing: the second request failed: the model" in result.output
    assert "'captioned': 2, 'reused': 0, 'errors': 0, 'unfilled': 1" in result.output
    with _api(monkeypatch, _bought(CAPTION)) as seen:
        assert _mm(monkeypatch, tmp_path, "caption", folder).exit_code == 0 and not seen
    assert {r["action"] for r in CaptionCache(tmp_path / "data").rows()} == {"wall flip", "kong vault"}


@requires_ffmpeg
@pytest.mark.parametrize("failure, stops", [(BAD_IMAGE, False), (NO_CREDITS, True)])
def test_a_first_answer_is_kept_when_the_second_request_fails(
        tmp_path, synthetic_video, monkeypatch, failure, stops):
    _indexed(tmp_path, synthetic_video)
    folder = synthetic_video.parent
    with _api(monkeypatch, _bought("wall flip"), failure, *[_bought(CAPTION)] * (not stops)) as seen:
        result = _mm(monkeypatch, tmp_path, "caption", folder)
    assert result.exit_code == stops and len(seen) == 3 - stops, result.output
    assert "stored with a part missing, to be asked for once more: the second" in result.output
    cache = CaptionCache(tmp_path / "data")
    first, *others = sorted(cache.rows(), key=lambda r: r["t0"])
    assert first["action"] == "wall flip" and first["light"] == "unclear" and len(others) == (not stops)
    with _api(monkeypatch, _bought(CAPTION)) as seen:
        again = _mm(monkeypatch, tmp_path, "caption", folder)
    assert again.exit_code == 0 and len(seen) == 1 + stops, again.output
    assert {r["light"] for r in cache.rows()} == {"sunny"}


@requires_ffmpeg
@pytest.mark.parametrize("second", [BAD_IMAGE, None])
def test_a_first_answer_does_not_replace_an_older_caption(
        tmp_path, synthetic_video, monkeypatch, second):
    second = second or _bought(REFUSAL)
    _indexed(tmp_path, synthetic_video)
    folder = synthetic_video.parent
    with _api(monkeypatch, _bought(CAPTION)):
        assert _mm(monkeypatch, tmp_path, "caption", folder).exit_code == 0
    with _api(monkeypatch, _bought("wall flip"), second, _bought("wall flip"), second):
        result = _mm(monkeypatch, tmp_path, "caption", folder, "--force")
    assert result.exit_code == 1 and "2 segment(s) keep an older caption" in result.output
    assert {r["action"] for r in CaptionCache(tmp_path / "data").rows()} == {"kong vault"}


def test_ten_replies_of_ten_cents_reach_a_budget_of_a_dollar():
    """A plain float sum of ten times 0.1 is 0.9999999999999999."""
    reply = types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=CAPTION)],
                                  usage=usage(100_000, 0))
    client = types.SimpleNamespace(messages=types.SimpleNamespace(create=lambda **k: reply))
    be = ClaudeCaptionBackend("claude-haiku-4-5", client=client, paid_budget_usd=1.0)
    for _ in range(10):
        be.caption(frames(1), span=1.0)
    with pytest.raises(MissingCaptionCredentials, match="is reached"):
        be.caption(frames(1), span=1.0)


def test_a_caption_request_leaves_room_for_thinking():
    client = replies("cliff diving, a man, rocky cliffs, sunny, ocean waves")
    ClaudeCaptionBackend("claude-haiku-5-5", client=client).caption(frames(4), span=4.0)
    assert client.messages.calls[0]["max_tokens"] == 200 + 8192


@requires_ffmpeg
def test_a_caption_cut_off_at_the_limit_fails_and_stores_nothing(
        tmp_path, synthetic_video):
    """Thinking can use up the whole limit, which leaves a reply with no text."""
    from moment_miner.indexer import caption_indexed

    client = fake_client()

    def create(**kwargs):
        client.messages.calls.append(kwargs)
        return types.SimpleNamespace(stop_reason="max_tokens", usage=usage(),
                                     content=[types.SimpleNamespace(type="thinking", thinking="")])

    client.messages.create = create
    manifest, store = _indexed(tmp_path, synthetic_video)
    be = ClaudeCaptionBackend("claude-haiku-5-5", client=client)
    said = []
    counts = caption_indexed(manifest, store, be, synthetic_video.parent,
                             data_dir=tmp_path / "data", log=lambda *a: said.append(str(a)))
    assert counts["errors"] == 2 and counts["captioned"] == 0
    assert any("cut off at 8392 tokens" in s for s in said)
    assert len(client.messages.calls) == 2
    cache = CaptionCache(tmp_path / "data")
    assert not any(cache.get(r) for r in store.segments())


def test_a_second_miss_is_stored_and_counted():
    client = replies(SEMICOLONS, SEMICOLONS)
    be = ClaudeCaptionBackend("claude-haiku-4-5", client=client)
    assert be.caption(frames(8), span=8.0)["who"] == "unclear"
    assert len(client.messages.calls) == 2 and be.unfilled == 1


def test_a_refusal_is_asked_for_once_more_and_never_a_caption():
    # As many commas as a caption has.
    no = "I'm sorry, but I can't describe people, their faces, clothes, or age."
    client = replies(no, CAPTION)
    assert ClaudeCaptionBackend("claude-haiku-5-5", client=client).caption(
        frames(8), span=8.0)["action"] == "kong vault"
    with pytest.raises(ModelRefused, match="the model refused: I'm sorry"):
        ClaudeCaptionBackend("claude-haiku-5-5", client=replies(no, no)).caption(frames(8), span=8.0)


def test_an_answer_the_safety_filter_stopped_is_a_refusal():
    client = replies("kong vault, one")
    create = client.messages.create
    client.messages.create = lambda **k: types.SimpleNamespace(
        **vars(create(**k)), stop_reason="refusal")
    with pytest.raises(ModelRefused):
        ClaudeCaptionBackend("claude-haiku-5-5", client=client).caption(frames(8), span=8.0)
    assert len(client.messages.calls) == 1


@pytest.mark.parametrize("reply, refused", [
    ("I can’t caption these.\n\nIf you send others, I can help with the place, the light, the "
     "weather, or the things.", True),
    ("Sorry, no captions for people, their faces, clothes, or age.", True),
    ("These frames show a child, so I will not describe faces, age, clothes, or body.", True),
    ("This request isn't something I can help with.", True),
    (f"I can see the move, not the face:\n\n{CAPTION}", False),
    (f"Unfortunately the stills are dark.\n\n{CAPTION}", False),
    (f"{CAPTION}\nI don't know the name of the move.", False),
    ("kong vault, one person, plaza, sunny\n\nI don't see any things.", False),
    ("sorry gesture, two people, street, sunny, none", False),
])
def test_a_refusal_is_told_from_a_caption_beside_a_sentence(reply, refused):
    assert refuses(reply, GENERAL, SHIPPED) == refused


def test_an_unclear_the_model_wrote_fills_its_axis():
    assert fills_axes("unclear, nobody, unclear, unclear, unclear", GENERAL, SHIPPED)
    assert fills_axes('{"action": "a", "who": "b", "scene": "c", "light": "d", "things": "e"}', GENERAL, SHIPPED)
    assert not fills_axes(SEMICOLONS, GENERAL, SHIPPED)
    assert not fills_axes('{"action": "climbing"}', GENERAL, SHIPPED)


def test_things_is_searchable_and_kept_in_the_cache(tmp_path):
    axes = parse_axes("climbing, a man, old fort, overcast, stone tower, ladder", GENERAL, SHIPPED)
    assert SHIPPED.joined(axes).endswith("overcast, stone tower, ladder")
    sc = CaptionCache(tmp_path)
    sc.put("v:0.0", 0.0, 8.0, axes, "m")
    assert sc.get({"id": "v:0.0", "t1": 8.0})["things"] == "stone tower, ladder"


@pytest.mark.parametrize("name", ["general", "parkour"])
def test_a_shipped_prompt_is_sent_as_the_text_its_captions_were_measured_with(name):
    """Any other wording moves the answers, so every recorded score and every
    caption bought so far belongs to these two texts."""
    client = fake_client("a, b, c, sunny, e")
    ClaudeCaptionBackend("claude-haiku-5-5", client=client, prompt=name).caption(frames(8), 8.0)
    sent = client.messages.calls[0]["messages"][0]["content"][-1]["text"]
    measured = (Path(__file__).parent / "prompts" / f"{name}.txt").read_text(encoding="utf-8")
    assert SHIPPED.prompt(name) == measured
    assert sent == measured.replace("{n}", "8").replace("{span:.0f}", "8")


def test_every_shipped_prompt_asks_the_same_four_axes_first():
    for asked in SHIPPED.prompts.values():
        assert asked[:4] == ["action", "who", "scene", "light"]


def test_an_axis_the_prompt_does_not_ask_has_no_value():
    parkour = SHIPPED.asked(SHIPPED.prompt("parkour"))
    axes = parse_axes("jump over a wall, a man, skate park, sunny, kong vault", parkour, SHIPPED)
    assert axes["move"] == "kong vault" and "things" not in axes
    assert SHIPPED.joined(axes) == "jump over a wall, a man, skate park, sunny, kong vault"
    assert fills_axes("jump over a wall, a man, skate park, sunny, none", parkour, SHIPPED)
    assert not fills_axes("jump over a wall, a man, skate park, sunny", parkour, SHIPPED)


@pytest.mark.parametrize("line, named", [
    ("- mood: how it feels", "mood"),
    ("- shot-type: how it is framed", "shot-type"),
    ("- action: what happens, again", "action twice"),
])
def test_a_prompt_asking_an_unknown_or_repeated_axis_is_refused(line, named):
    with pytest.raises(ValueError, match=named):
        SHIPPED.asked(f"- action: what happens\n{line}\n")


def test_prompt_comments_are_not_sent_to_the_model():
    text = SHIPPED.prompt("parkour")
    assert "#" not in text.splitlines()[0]
    assert text.startswith("These {n} images")


@pytest.mark.parametrize("line, named", [
    ("Describe {the scene} in these stills.", "{the scene}"),
    ("Answer as {} or {0}.", "braces that are not a placeholder"),
    ('Answer as {"action": "..."}.', '{"action"}'),
    ("A lone } here.", "braces that are not a placeholder"),
    ("Answer as {n[0]}.", "braces that are not a placeholder"),
    ('Answer as {\n  "action": "..."\n}.', '{"action"}'),
    ("Answer as {n.a\nb}.", "braces that are not a placeholder"),
])
def test_a_prompt_with_a_placeholder_it_cannot_fill_is_refused_when_loaded(tmp_path, line, named):
    prompt = tmp_path / "brace.txt"
    prompt.write_text(f"These {{n}} stills span {{span:.0f}} s.\n{line}\n- action: what happens\n")
    with pytest.raises(ValueError) as e:
        SHIPPED.prompt(str(prompt))
    assert named in str(e.value) and "{{ or }}" in str(e.value) and "\n" not in str(e.value)


def test_a_prompt_with_doubled_braces_loads(tmp_path):
    prompt = tmp_path / "ok.txt"
    prompt.write_text("These {n} stills span {span:.0f} s. Answer as {{json}}.\n- action: what happens\n")
    assert "{{json}}" in SHIPPED.prompt(str(prompt))


@pytest.mark.parametrize("lights, settled", [
    (["sunny"] * 4 + ["overcast"], "sunny"),
    (["sunny"] * 3 + ["overcast"], None),
    (["indoors"] * 3 + ["sunny"] * 2, None),  # two places
    (["sunny", "overcast"], None),
    (["unclear", "unclear", "night"], "night"),
    (["unclear", "unclear"], None),
])
def test_a_clip_axis_is_settled_when_80_percent_of_the_segments_agree(lights, settled):
    rows = [{"scene": f"place {i}", "light": light} for i, light in enumerate(lights)]
    assert SHIPPED.settled(rows) == ({"light": settled} if settled else {})


@pytest.mark.parametrize("share, settled", [("60%", {"light": "indoors"}), ("61%", {})])
def test_the_share_that_has_to_agree_is_set_in_the_data_folder(tmp_path, share, settled):
    (tmp_path / "axes.yaml").write_text(
        f"axes:\n  light:\n    values: [sunny, indoors]\n    per-clip: {share}\n")
    rows = [{"light": light} for light in ["indoors"] * 3 + ["sunny"] * 2]
    assert Axes(tmp_path).settled(rows) == settled


def _five_segments(tmp_path, synthetic_video, *names):
    """An index of one video of five segments for each name."""
    import subprocess

    folder = tmp_path / "long"
    folder.mkdir()
    for i, name in enumerate(names):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-stream_loop", "4", "-i",
                        str(synthetic_video), "-c", "copy", "-t", f"{24 - i / 10}",
                        str(folder / name)], check=True, capture_output=True)
    manifest, store = _indexed(tmp_path, folder / names[0])
    assert store.count() == 5 * len(names)
    return manifest, store, folder


class FailsAt(MockCaptionBackend):
    """Raises for the requests with these numbers, counted from 1."""

    error = RuntimeError("the API is overloaded")

    def __init__(self, *numbers):
        self.numbers, self.asked = numbers, 0

    def caption(self, frames, span):
        self.asked += 1
        if self.asked in self.numbers:
            raise self.error
        return super().caption(frames, span)


@requires_ffmpeg
def test_a_failed_request_costs_one_segment_its_caption_and_the_next_run_buys_it(
        tmp_path, synthetic_video):
    from moment_miner.indexer import caption_indexed

    manifest, store, folder = _five_segments(tmp_path, synthetic_video, "a.mp4", "b.mp4")

    def run(*numbers):
        backend = FailsAt(*numbers)
        counts = caption_indexed(manifest, store, backend, folder, data_dir=tmp_path / "data",
                                 log=lambda *a: None)
        return backend.asked, *(counts[k] for k in ("videos", "captioned", "errors",
                                                    "without_caption"))

    assert run(2, 4, 5) == (10, 1, 7, 3, 3)
    assert run() == (3, 2, 3, 0, 0)


@requires_ffmpeg
def test_three_failures_in_a_row_leave_the_rest_of_a_video_to_the_next_run(tmp_path, synthetic_video):
    from moment_miner.indexer import caption_indexed

    manifest, store, folder = _five_segments(tmp_path, synthetic_video, "a.mp4", "b.mp4")
    backend = FailsAt(*range(1, 5))
    counts = caption_indexed(manifest, store, backend, folder, data_dir=tmp_path / "data",
                             log=lambda *a: None)
    # Three of the first video, all five of the second.
    assert backend.asked == 8
    assert (counts["captioned"], counts["errors"], counts["without_caption"]) == (4, 4, 6)


@requires_ffmpeg
def test_requests_that_keep_failing_end_the_run(tmp_path, synthetic_video):
    from moment_miner.indexer import caption_indexed

    names = [f"{n}.mp4" for n in range(5)]
    manifest, store, folder = _five_segments(tmp_path, synthetic_video, *names)
    backend = FailsAt(*range(2, 100))
    lines = []
    with pytest.raises(RuntimeError, match="10 requests failed in a row.*overloaded"):
        caption_indexed(manifest, store, backend, folder, data_dir=tmp_path / "data",
                        log=lines.append)
    assert backend.asked == 11
    assert lines[-1] == ("24 segment(s) have no caption yet: the same command without --force "
                         "buys them")
    assert sum("mock caption" in r["text"] for r in store.segments()) == 1


@requires_ffmpeg
def test_refusals_leave_out_no_other_segment(tmp_path, synthetic_video):
    from moment_miner.indexer import caption_indexed

    names = [f"{n}.mp4" for n in range(3)]
    manifest, store, folder = _five_segments(tmp_path, synthetic_video, *names)
    backend = FailsAt(*range(1, 13))
    backend.error = ModelRefused("the model refused")
    counts = caption_indexed(manifest, store, backend, folder, data_dir=tmp_path / "data",
                             log=lambda *a: None)
    assert (counts["captioned"], counts["errors"], counts["without_caption"]) == (3, 12, 12)


@requires_ffmpeg
@pytest.mark.parametrize("has_older", [True, False])
def test_the_last_line_says_how_to_buy_what_force_could_not(tmp_path, synthetic_video, monkeypatch,
                                                            has_older):
    from click.testing import CliRunner

    from moment_miner.cli import main

    _, _, folder = _five_segments(tmp_path, synthetic_video, "a.mp4")

    def caption(*options, fails=()):
        backend = FailsAt(*fails)
        monkeypatch.setattr("moment_miner.captions.get_caption_backend", lambda *a, **kw: backend)
        result = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "caption",
                                           str(folder), "--model", "mock", "--backend", "mock",
                                           *options])
        return result, backend.asked

    if has_older:
        assert caption()[0].exit_code == 0
    result, _ = caption("--force", fails=[2])
    assert result.exit_code == 1
    assert ("1 segment(s) keep an older caption: only --force" in result.output) == has_older
    assert ("1 segment(s) got no caption: the same command, without --force, tries them again"
            in result.output) != has_older
    result, asked = caption()
    assert result.exit_code == 0 and asked == (0 if has_older else 1)


@requires_ffmpeg
def test_a_caption_that_another_run_bought_meanwhile_is_not_missing(tmp_path, synthetic_video):
    from moment_miner.indexer import caption_indexed

    manifest, store, folder = _five_segments(tmp_path, synthetic_video, "a.mp4")

    class Overtaken(FailsAt):
        def caption(self, frames, span):
            if self.asked == 0:
                for s in store.segments():
                    CaptionCache(tmp_path / "data").put(s["id"], s["t0"], s["t1"],
                                                        {"action": "theirs"}, "mock")
            return super().caption(frames, span)

    counts = caption_indexed(manifest, store, Overtaken(1), folder, data_dir=tmp_path / "data",
                             log=lambda *a: None)
    assert (counts["errors"], counts["without_caption"], counts["older_kept"]) == (1, 0, 0)


@requires_ffmpeg
def test_a_broken_video_costs_the_next_one_only_its_own_damage(tmp_path, synthetic_video, monkeypatch):
    from moment_miner import indexer

    manifest, store, folder = _five_segments(tmp_path, synthetic_video, "a.mp4", "b.mp4")
    read = indexer.extract_stills

    def damaged(path, times, *args):
        if path.endswith("a.mp4") or times[0] < 1:
            raise RuntimeError("damaged")
        return read(path, times, *args)

    monkeypatch.setattr(indexer, "extract_stills", damaged)
    counts = indexer.caption_indexed(manifest, store, FailsAt(), folder,
                                     data_dir=tmp_path / "data", log=lambda *a: None)
    # Three tries in a.mp4, and the first segment of b.mp4.
    assert (counts["captioned"], counts["errors"], counts["without_caption"]) == (4, 4, 6)


@requires_ffmpeg
def test_a_captioned_segment_between_two_failures_ends_the_row(tmp_path, synthetic_video,
                                                               monkeypatch):
    from moment_miner import indexer

    manifest, store, folder = _five_segments(tmp_path, synthetic_video, "a.mp4")
    read = indexer.extract_stills

    def damaged(path, times, *args):
        if int(times[0]) // 4 in (0, 2, 3):
            raise RuntimeError("damaged")
        return read(path, times, *args)

    monkeypatch.setattr(indexer, "extract_stills", damaged)
    for fails, captioned in ((2,), 1), ((), 1):
        counts = indexer.caption_indexed(manifest, store, FailsAt(*fails), folder,
                                         data_dir=tmp_path / "data", log=lambda *a: None)
        assert counts["captioned"] == captioned
    assert (counts["reused"], counts["without_caption"]) == (1, 3)


@requires_ffmpeg
def test_a_segment_without_frames_is_not_a_missing_caption(tmp_path, synthetic_video, monkeypatch):
    from moment_miner import indexer

    manifest, store, folder = _five_segments(tmp_path, synthetic_video, "a.mp4")
    read = indexer.extract_stills
    monkeypatch.setattr(indexer, "extract_stills", lambda path, times, *args: (
        [] if int(times[0]) == 8 else read(path, times, *args)))
    counts = indexer.caption_indexed(manifest, store, FailsAt(), folder,
                                     data_dir=tmp_path / "data", log=lambda *a: None)
    assert (counts["captioned"], counts["without_caption"], counts["videos"]) == (4, 0, 1)


@requires_ffmpeg
@pytest.mark.parametrize("locked", [False, True])
def test_a_caption_that_cannot_be_stored_ends_the_run(tmp_path, synthetic_video, monkeypatch, locked):
    import sqlite3

    from moment_miner.indexer import caption_indexed

    manifest, store, folder = _five_segments(tmp_path, synthetic_video, "a.mp4", "b.mp4")
    put = CaptionCache.put

    def full(self, *args, **kwargs):
        if self.rows():
            if locked:
                monkeypatch.setattr(CaptionCache, "get", full)
            raise sqlite3.OperationalError("database or disk is full")
        put(self, *args, **kwargs)

    monkeypatch.setattr(CaptionCache, "put", full)
    backend = FailsAt()
    with pytest.raises(RuntimeError, match="cannot write captions to .*: database or disk is full"):
        caption_indexed(manifest, store, backend, folder, data_dir=tmp_path / "data",
                        log=lambda *a: None)
    assert backend.asked == 2 and len(CaptionCache(tmp_path / "data").rows()) == 1


def test_batches_do_not_report_a_segment_without_frames_as_missing(tmp_path, monkeypatch):
    from moment_miner import batches

    b = batches.Batches(CaptionCache(tmp_path))
    b.log, b.rate, b.rotation = lambda *a: None, 1.0, lambda path: None
    b.check_still = lambda *a: None
    monkeypatch.setattr(batches, "extract_stills", lambda *args: [])
    b._send([{"id": "v:0.0", "video_id": "v", "path": "/a.mp4", "t0": 0.0, "t1": 8.0}])
    assert b.no_frames == {"v:0.0"} and not b.failed


@requires_ffmpeg
def test_search_gets_the_settled_value_and_the_cache_keeps_what_was_bought(tmp_path, synthetic_video):
    from click.testing import CliRunner

    from moment_miner.cli import main
    from moment_miner.indexer import caption_indexed

    manifest, store, folder = _five_segments(tmp_path, synthetic_video, "a.mp4")
    bought = ["sunny", "overcast", "sunny", "sunny", "sunny"]

    class Lights(MockCaptionBackend):
        def __init__(self, lights):
            self.lights = list(lights)

        def caption(self, frames, span):
            if not self.lights:
                raise MissingCaptionCredentials("the budget is reached")
            return {**super().caption(frames, span), "light": self.lights.pop(0)}

    def run(lights):
        caption_indexed(manifest, store, Lights(lights), folder,
                        data_dir=tmp_path / "data", log=lambda *a: None)

    def searched(light):
        return sum(light in r["text"] for r in store.segments())

    with pytest.raises(MissingCaptionCredentials):
        run(bought[:2])
    assert (searched("sunny"), searched("overcast")) == (1, 1)
    run(bought[2:])
    assert (searched("sunny"), searched("overcast")) == (5, 0)
    cache = CaptionCache(tmp_path / "data")
    assert [r["light"] for r in cache.rows()] == bought
    # `mm probe` reads the same, and what is left of another --stride decides nothing.
    segment = store.segments()[0]
    for i in range(5):
        cache.put(f"{segment['video_id']}:{i}.5", i + 0.5, i + 8.5, {"light": "night"}, "mock")
    assert [axes["light"] for _, axes in cache.searched(store.segments())] == ["sunny"] * 5
    (tmp_path / "prompts.txt").write_text("sunny\n")
    probed = CliRunner().invoke(main, ["--data-dir", str(tmp_path / "data"), "probe",
                                       str(tmp_path / "prompts.txt"), "--axis", "light",
                                       "--backend", "mock"])
    assert probed.exit_code == 0 and "overcast" not in probed.output, probed.output
    assert "night" not in probed.output


@requires_ffmpeg
def test_only_the_default_set_feeds_search(tmp_path, synthetic_video):
    from moment_miner.indexer import caption_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    data = tmp_path / "data"
    caption_indexed(manifest, store, Recording(), synthetic_video.parent,
                    data_dir=data, log=lambda *a: None)

    counts = caption_indexed(manifest, store, Recording("backflip off a wall"),
                             synthetic_video.parent, data_dir=data, caption_set="trial",
                             log=lambda *a: None)

    assert counts["captioned"] == 2
    assert all(r["action"] == "backflip off a wall" for r in CaptionCache(data, "trial").rows())
    assert len(_fts(store, "kong")) == 2 and _fts(store, "backflip") == []


class NamesTheMove(MockCaptionBackend):
    name = "names-the-move"

    def caption(self, frames, span):
        return {"action": "jump over a wall", "who": "a man", "scene": "a park",
                "light": "sunny", "things": "", "move": "kong vault"}


@requires_ffmpeg
def test_a_profile_axis_is_searched_only_when_its_axis_is_named(tmp_path, synthetic_video):
    from moment_miner.embeddings.mock import MockBackend
    from moment_miner.indexer import caption_indexed

    manifest, store = _indexed(tmp_path, synthetic_video)
    caption_indexed(manifest, store, NamesTheMove(), synthetic_video.parent,
                    data_dir=tmp_path / "data", log=lambda *a: None)
    vec = MockBackend().embed_text(["kong"])[0]

    plain = store.search(vec, "kong")
    assert plain and all(h["text_score"] == 0 and "kong" not in h["text"] for h in plain)
    assert all(h["text_score"] > 0 for h in store.search(vec, "wall"))

    named = store.search(vec, "kong", axes=("move",))
    assert all(h["text_score"] > 0 and h["text"].endswith("kong vault") for h in named)

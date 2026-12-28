import json
import os
import threading
import urllib.request

import pytest

from moment_miner.embeddings.mock import MockBackend
from moment_miner.serve import make_server
from moment_miner.store import SegmentStore

from .conftest import requires_unix


@pytest.fixture
def server(tmp_path):
    be = MockBackend()
    store = SegmentStore(tmp_path, be.name)
    store.add([{
        "id": "v1:0", "video_id": "v1", "path": "/x/v1.mp4",
        "t0": 4.0, "t1": 12.0, "text": "kong vault",
        "vector": be.embed_text(["kong vault"])[0],
    }])
    store.rebuild_fts()
    srv = make_server(be, store, host="127.0.0.1", port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _get(url):
    with urllib.request.urlopen(url) as r:
        return r.status, json.loads(r.read())


def test_health(server):
    status, body = _get(f"{server}/health")
    assert status == 200
    assert body["status"] == "ok" and body["backend"] == "mock"
    assert body["segments"] == 1


def test_search_endpoint(server):
    status, body = _get(f"{server}/search?q=kong%20vault&k=5")
    assert status == 200
    assert body["results"][0]["path"] == os.path.abspath("/x/v1.mp4")
    assert body["results"][0]["t0"] == 4.0
    assert body["results"][0]["captions"] == [{"t0": 4.0, "t1": 12.0, "text": "kong vault"}]


@requires_unix
def test_search_endpoint_names_the_video_as_the_user_knows_it(server, monkeypatch):
    monkeypatch.setenv("MM_HOST_PATHS", "/x=/home/me/Videos")
    _, body = _get(f"{server}/search?q=kong%20vault")
    assert body["results"][0]["path"] == "/home/me/Videos/v1.mp4"


def test_search_requires_query(server):
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(f"{server}/search")
    assert e.value.code == 400


@pytest.mark.parametrize("host, status", [
    ("localhost:7700", 200), ("127.0.0.1", 200), ("192.168.1.5:7700", 200), ("[::1]:7700", 200),
    ("evil.example:7700", 403), ("localhost.evil.example", 403), ("", 403), ("[bad", 403)])
def test_a_website_that_points_its_name_at_this_computer_gets_no_answer(server, host, status):
    request = urllib.request.Request(f"{server}/search?q=kong", headers={"Host": host})
    try:
        with urllib.request.urlopen(request) as r:
            assert r.status == status
    except urllib.error.HTTPError as e:
        assert e.code == status


@pytest.mark.parametrize("k", ["0", "-1", "101", "ten", "1" * 5000])
def test_search_takes_no_k_that_makes_no_sense_or_reads_the_whole_index(server, k):
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(f"{server}/search?q=kong&k={k}")
    assert e.value.code == 400


def test_search_endpoint_matches_the_axes_the_server_was_given(tmp_path):
    be = MockBackend()
    store = SegmentStore(tmp_path, be.name)
    store.add([{"id": "v1:0", "video_id": "v1", "path": "/x/v1.mp4", "t0": 4.0, "t1": 12.0,
                "text": "a man in a park", "move": "kong vault",
                "vector": be.embed_text(["a man in a park"])[0]}])
    store.rebuild_fts()
    captions = {}
    for axes in ((), ("move",)):
        srv = make_server(be, store, host="127.0.0.1", port=0, axes=axes)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        _, body = _get(f"http://127.0.0.1:{srv.server_address[1]}/search?q=kong")
        srv.shutdown()
        captions[axes] = body["results"][0]["captions"][0]["text"]
    assert captions == {(): "a man in a park", ("move",): "a man in a park, kong vault"}


def test_a_search_before_the_first_index_gets_an_answer(tmp_path):
    srv = make_server(MockBackend(), SegmentStore(tmp_path, "mock"), host="127.0.0.1", port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(f"http://127.0.0.1:{srv.server_address[1]}/search?q=kong")
    srv.shutdown()
    assert e.value.code == 503
    assert "run `mm index` first" in json.loads(e.value.read())["error"]

import ipaddress
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import click

from .embeddings.base import EmbeddingBackend
from .hostpaths import on_host
from .search import search as run_search
from .store import SegmentStore

RESULT_FIELDS = ("path", "t0", "t1", "score", "captions")
MAX_K = 100


def _asked_directly(host: str) -> bool:
    """Whether a request's Host header is `localhost` or an address. A website can point
    its own name at this computer, and its scripts could then read the answers."""
    try:
        name = urlparse(f"//{host}").hostname or ""
        return name == "localhost" or bool(ipaddress.ip_address(name))
    except ValueError:
        return False


def make_server(
    backend: EmbeddingBackend,
    store: SegmentStore,
    host: str = "127.0.0.1",
    port: int = 7700,
    axes: tuple[str, ...] = (),
) -> ThreadingHTTPServer:
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code: int, obj: dict):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not _asked_directly(self.headers.get("Host", "")):
                self._json(403, {"error": "ask by localhost or by the computer's address, not by a name"})
                return
            url = urlparse(self.path)
            if url.path == "/health":
                self._json(200, {
                    "status": "ok",
                    "backend": backend.name,
                    "device": getattr(backend, "device", "cpu"),
                    "segments": store.count(),
                })
            elif url.path == "/search":
                params = parse_qs(url.query)
                query = params.get("q", [""])[0].strip()
                if not query:
                    self._json(400, {"error": "missing query parameter q"})
                    return
                k = params.get("k", ["10"])[0]
                # One request holds the lock, and a large k reads the whole index.
                if not (k.isdecimal() and len(k) <= 3 and 1 <= int(k) <= MAX_K):
                    self._json(400, {"error": f"k must be a whole number from 1 to {MAX_K}"})
                    return
                try:
                    with lock:
                        hits = run_search(query, backend, store, k=int(k), axes=axes)
                except click.ClickException as e:  # nothing is indexed yet
                    self._json(503, {"error": e.message})
                    return
                self._json(200, {
                    "query": query,
                    "results": [{**{f: h.get(f) for f in RESULT_FIELDS}, "path": on_host(h["path"])}
                                for h in hits],
                })
            else:
                self._json(404, {"error": "not found"})

        def log_message(self, fmt, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)

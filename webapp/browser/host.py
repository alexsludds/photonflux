"""The app's Python half in the browser: answers the page's /api requests.

Runs in Pyodide, in a web worker. ``runtime.js`` calls :func:`start` once and
:func:`answer` for each request; both ends use the app's own request handler.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import time
from email.message import Message
from io import BytesIO
from pathlib import Path

PUSH_S = 0.2        # between progress reports to the page


class SerialPool(concurrent.futures.Executor):
    """A thread pool without threads, which a browser's Python has not got."""

    def __init__(self, *_args, **_kwargs):
        pass

    def submit(self, fn, /, *args, **kwargs):
        done = concurrent.futures.Future()
        try:
            done.set_result(fn(*args, **kwargs))
        except Exception as exc:  # noqa: BLE001 - it belongs to the caller
            done.set_exception(exc)
        return done


def start(engine, send, components: str) -> None:
    """Import the app. ``engine`` is engine.js's object; ``send(json)`` takes
    progress to the page while a run keeps this thread busy; ``components`` is
    the folder with circulax's component files."""
    os.environ.update(PHOTONFLUX_THREADS="1", PHOTONFLUX_ENABLE_BRIDGE="0",
                      PHOTONFLUX_ALLOW_VA_UPLOAD="0", PHOTONFLUX_ALLOW_LESSON_SAVE="0")
    concurrent.futures.ThreadPoolExecutor = SerialPool
    from photonflux import _stateye_pure, nojax
    from photonflux.engine import library, wasm

    nojax.install(Path(components))
    _stateye_pure.install()
    library.use(wasm.WasmLibrary(engine))
    import server

    server._load_engine()
    import eyemeasure
    from progress import PROGRESS

    PROGRESS.flow_echo = None
    push = _Push(send)
    for name in ("report", "set_run", "set_label", "flow_step", "flow_eval", "flow_log"):
        setattr(PROGRESS, name, push.after(getattr(PROGRESS, name), "/api/progress",
                                           lambda: PROGRESS.snapshot(PROGRESS._token)))
    eyemeasure._status = push.after(eyemeasure._status, "/api/eyemeasure/progress",
                                    lambda: dict(eyemeasure.STATUS))


class _Push:
    """Sends the page what it would have polled for."""

    def __init__(self, send):
        self.send, self.last = send, 0.0

    def after(self, call, path, state):
        def wrapped(*args, **kwargs):
            out = call(*args, **kwargs)
            now = time.monotonic()
            if now - self.last >= PUSH_S:
                self.last = now
                self.send(json.dumps({"path": path, "state": state()}))
            return out
        return wrapped


def answer(method: str, path: str, body: str) -> tuple[int, str]:
    """(status, JSON) of the app's response to a request."""
    import server

    sent = body.encode()

    class Request(server.Handler):
        def __init__(self):                      # no socket
            self.command, self.path = method, path
            self.headers, self.rfile = Message(), BytesIO(sent)
            self.headers["Content-Length"] = str(len(sent))
            getattr(self, f"do_{method}")()

        def _send(self, code, data, ctype):
            self.reply = code, data.decode()

    return Request().reply

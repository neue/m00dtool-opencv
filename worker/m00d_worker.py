"""m00d node pack worker SDK for Python, protocol 1.

A port of the example pack's `m00d_worker.rs`, for one request at a time. m00d writes one
JSON object per line to stdin; the worker answers each request with one line on stdout.
Pixels are in shared memory m00d made: raw float32 RGBA, row-major from the top-left,
scene-linear Rec.709, premultiplied, unbounded.

    def load():                           # imports what is slow to import
        def handler(request):             # returns a (height, width, 4) float32 array
            return request.inputs["image"] * 0.5
        return handler

    run(load)

The handshake is answered with the standard library alone: m00d gives it 10 seconds,
which the first load of NumPy and OpenCV after an install can exceed. `load` runs in the
first request, which has the pack's `timeout_ms`.

For nodes with `body = "worker"`, `run(load, body)` also takes a function that draws
their bodies: it gets the call's message and returns `{"list": [...], "layout"?: {...},
"effects"?: {...}}`. It runs on the thread that reads stdin, also while a filter works, and
has 2 seconds, so it must be quick and must not import anything slow.

`features` used: progress, cancel, release, body. See docs/EXTERNAL_NODES.md in m00d.
"""

import json
import os
import queue
import sys
import threading
import time
import traceback
from multiprocessing import shared_memory

FEATURES = ("progress", "cancel", "release")


class Cancelled(Exception):
    """m00d no longer wants the result of the request being worked on."""


class Request:
    def __init__(self, message, inputs, output_size, channel, cancel):
        self.node = message.get("node", "")
        self.domain = message.get("domain", "Linear")
        # The preview scale. Params marked `pixels = true` are already multiplied by it.
        self.scale = float(message.get("scale", 1.0))
        self.time = float(message.get("time", 0.0))
        self.params = message.get("params", {})
        # Read-only (h, w, 4) float32 views by input name. An optional input with no
        # image is not here. They are only valid while the handler runs.
        self.inputs = inputs
        # Content keys by input name: equal keys mean equal pixels.
        self.keys = {i["name"]: i.get("key", "") for i in message.get("inputs", [])}
        self.output_size = output_size  # (width, height) of the first output
        self.status = None
        self.values = {}  # outputs that are not images, by name; None is no value
        self._id = message.get("id")
        self._channel = channel
        self._cancel = cancel

    def number(self, key, default=0.0):
        value = self.params.get(key)
        return float(value) if isinstance(value, (int, float)) else default

    def integer(self, key, default=0):
        return int(round(self.number(key, default)))

    def text(self, key, default=""):
        value = self.params.get(key)
        return value if isinstance(value, str) else default

    def flag(self, key, default=False):
        value = self.params.get(key)
        return value if isinstance(value, bool) else default

    def check_cancelled(self):
        """Call between the steps of anything slow. Raises `Cancelled`."""
        if self._cancel.is_set():
            raise Cancelled()

    def progress(self, fraction, status=None):
        """Tells m00d the request is still being worked on, which restarts its timeout."""
        if not self._channel.reports:
            return
        message = {"id": self._id, "progress": fraction}
        if status is not None:
            message["status"] = status
        self._channel.send(message)


class Channel:
    """The protocol's two pipes. stdout is taken over, so that nothing a library prints
    can land in the protocol: file descriptor 1 is pointed at stderr."""

    def __init__(self):
        self.reports = False
        self._out = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
        os.dup2(2, 1)
        sys.stdout = sys.stderr
        self._in = sys.stdin.buffer
        self._lock = threading.Lock()

    def read(self):
        """The next message, or None once stdin has closed."""
        while True:
            line = self._in.readline()
            if not line:
                return None
            try:
                message = json.loads(line)
            except ValueError as error:
                print(f"not a request: {error}", file=sys.stderr, flush=True)
                continue
            if isinstance(message, dict):
                return message

    def send(self, message):
        with self._lock:
            try:
                self._out.write(json.dumps(message, allow_nan=False) + "\n")
                self._out.flush()
            except (BrokenPipeError, OSError):
                pass  # m00d has gone; the reader sees EOF and exits.


def _attach(name):
    # Python adds the leading "/" of a POSIX name itself.
    name = name.lstrip("/")
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, track=False)
    segment = shared_memory.SharedMemory(name=name)
    if os.name != "nt":
        # Before 3.13 Python would remove the name when this worker exits, and m00d
        # may still need it.
        from multiprocessing import resource_tracker

        resource_tracker.unregister(segment._name, "shared_memory")
    return segment


class Segments:
    """Every segment m00d has named, kept mapped until it says to let go."""

    def __init__(self):
        self._mapped = {}
        self._closing = []  # released while a view of them was still alive

    def view(self, entry, writable):
        import numpy as np

        name = entry["shm"]
        width, height = int(entry["width"]), int(entry["height"])
        segment = self._mapped.get(name)
        if segment is None:
            segment = self._mapped[name] = _attach(name)
        need = width * height * 16
        if segment.size < need:
            raise ValueError(f"{name} holds {segment.size} bytes, not {width}x{height} pixels")
        array = np.ndarray((height, width, 4), dtype=np.float32, buffer=segment.buf)
        array.flags.writeable = writable
        return array

    def release(self, names):
        for name in names:
            segment = self._mapped.pop(name, None)  # may never have been attached
            if segment is not None:
                self._closing.append(segment)
        self.sweep()

    def sweep(self):
        still_open = []
        for segment in self._closing:
            try:
                segment.close()
            except BufferError:
                still_open.append(segment)
        self._closing = still_open


def _answer(message, segments, channel, cancel, handler):
    """Runs one request. Its views of shared memory die when this returns."""
    import numpy as np

    inputs = {e["name"]: segments.view(e, writable=False) for e in message.get("inputs", [])}
    outputs = message.get("outputs", [])
    views = [segments.view(e, writable=True) for e in outputs]
    size = (views[0].shape[1], views[0].shape[0]) if views else (0, 0)
    request = Request(message, inputs, size, channel, cancel)

    request.check_cancelled()
    result = handler(request)
    request.check_cancelled()

    results = result if isinstance(result, (tuple, list)) else (result,)
    if len(results) != len(views):
        raise ValueError(f"the filter gave {len(results)} images for {len(views)} outputs")
    for view, image in zip(views, results):
        if image.shape != view.shape:
            raise ValueError(
                f"the filter gave a {image.shape[1]}x{image.shape[0]} image "
                f"for a {view.shape[1]}x{view.shape[0]} output"
            )
        np.copyto(view, image, casting="same_kind")

    reply = {
        "id": message["id"],
        "ok": True,
        "outputs": [
            {"name": e["name"], "width": e["width"], "height": e["height"]} for e in outputs
        ],
    }
    if request.values:
        reply["values"] = request.values
    if request.status is not None:
        reply["status"] = request.status
    return reply


def run(load, body=None):
    """Answers m00d until stdin closes. `load()` gives the handler; a handler that raises
    fails that request only."""
    channel = Channel()
    hello = channel.read()
    if hello is None:
        return
    offered = hello.get("features", [])
    used = [f for f in FEATURES if f in offered]
    if body is not None and "body" in offered:
        used.append("body")
    channel.reports = "progress" in used
    channel.send({"protocol": 1, "features": used})

    incoming = queue.Queue()
    cancels = {}  # request id -> Event, from arrival until answered
    lock = threading.Lock()

    def listen():
        # On its own thread, so that a cancel is heard while a filter works: OpenCV
        # releases the GIL.
        while True:
            message = channel.read()
            if message is None:
                break
            if "cancel" in message:
                with lock:
                    event = cancels.get(message["cancel"])
                if event is not None:
                    event.set()
                continue
            if "body" in message and body is not None:
                try:
                    answer = {"body": message["body"], **body(message)}
                except Exception as error:
                    traceback.print_exc(file=sys.stderr)
                    answer = {"body": message["body"], "error": str(error)[:300]}
                channel.send(answer)
                continue
            if "id" in message:
                # Before it is handed on, so that a cancel for it is not missed.
                with lock:
                    cancels[message["id"]] = threading.Event()
            incoming.put(message)
        with lock:
            for event in cancels.values():
                event.set()
        incoming.put(None)
        # stdin closed with a filter still at work: m00d has gone.
        time.sleep(0.5)
        os._exit(0)

    threading.Thread(target=listen, daemon=True).start()

    segments = Segments()
    handler = None
    while True:
        message = incoming.get()
        if message is None:
            break
        segments.release(message.get("release", []))
        if "id" not in message:  # only a release, which wants no answer
            continue
        with lock:
            cancel = cancels.get(message["id"]) or threading.Event()
        try:
            if handler is None:
                if channel.reports:
                    channel.send({"id": message["id"], "progress": None, "status": "loading OpenCV"})
                handler = load()
            reply = _answer(message, segments, channel, cancel, handler)
        except Cancelled:
            reply = {"id": message["id"], "ok": False, "cancelled": True}
        except MemoryError:
            reply = {"id": message["id"], "ok": False, "error": "out of memory"}
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            text = " ".join(str(error).split())[:300] or type(error).__name__
            reply = {"id": message["id"], "ok": False, "error": text}
        with lock:
            cancels.pop(message["id"], None)
        channel.send(reply)
        segments.sweep()
    # Skips finalisers that would complain about mappings still open.
    os._exit(0)

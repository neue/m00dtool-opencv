# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy>=2.0",
#     "opencv-python-headless>=4.10,<5",
# ]
# ///
"""The pack's worker: one program for all its nodes. m00d starts it with
`uv run --script worker/main.py`, so the versions come from worker/main.py.lock."""

import box_body
import select_body
from m00d_worker import run

# Nodes with `body = "worker"`, and what draws each. Standard library only.
BODIES = {**{node: box_body.draw for node in box_body.NODES},
          "select-object": select_body.draw}


def load():
    """Imports NumPy, OpenCV and the filters, after the handshake."""
    from filters import NODES
    from pixels import sanitize

    def handle(request):
        function = NODES.get(request.node)
        if function is None:
            raise ValueError(f"this worker has no node {request.node!r}")
        if "image" in request.inputs:
            request.inputs["image"] = sanitize(request.inputs["image"])
        return function(request)

    return handle


def body(message):
    draw = BODIES.get(message.get("node"))
    if draw is None:
        raise ValueError(f"this worker draws no body for {message.get('node')!r}")
    return draw(message)


if __name__ == "__main__":
    run(load, body)

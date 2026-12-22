"""The body of a node that finds boxes: its preview and a table of their coordinates.

It reads the boxes back from the status text the filter published (common.describe).
Standard library only: it runs on the thread that reads stdin."""

import re

BOX = re.compile(r"#(\d+) (-?\d+),(-?\d+) (\d+)x(\d+)(?: ([\w -]+))?")
CHOSEN = re.compile(r"chose #(\d+)")  # the one used, also when a link sets it
TOTAL = re.compile(r"(\d+) [a-z ]*?(?:face|object|line)s?\b")  # "2 cat faces"

MARGIN = 12
IMAGE_HEIGHT = 150
ROW = 14
ROWS = 6  # more than this are counted, but the chosen one is always listed
# node id -> where its preview starts, below its output ports (20 apiece), and which
# image output it shows.
NODES = {
    "face-detect": (148, 1),
    "cat-face-detect": (148, 1),
    "object-detect": (168, 1),
    "text-detect": (148, 1),
}


def text(x, y, value, color="body.text", align="left"):
    return {"op": "text", "x": x, "y": y, "text": value, "color": color, "size": 10,
            "align": align}


def draw(message):
    top, slot = NODES.get(message.get("node"), (148, 1))
    data = message.get("input") or {}
    width = float(data.get("width") or 260)
    status = str((data.get("info") or {}).get("status") or "")
    used = CHOSEN.search(status)
    wanted = int(used.group(1)) if used else 0
    total = TOTAL.search(status)
    old = "(updating)" in status  # the last result, while the next is worked out
    found = BOX.findall(status)
    inner = width - 2 * MARGIN

    ops = [{"op": "image", "x": MARGIN, "y": top, "w": inner, "h": IMAGE_HEIGHT, "slot": slot}]
    y = top + IMAGE_HEIGHT + 16
    summary = status.split(":")[0] if status else "no result yet"
    ops.append(text(MARGIN, y, summary))
    # The height is the same with no result, one box or thirty, so that the rows below do
    # not move while the node is being worked on.
    bottom = y + (ROW + 2) + ROW * (ROWS + 1)
    if found:
        columns = [MARGIN + inner * part for part in (0.46, 0.64, 0.82, 1.0)]
        y += ROW + 2
        ops.append(text(MARGIN, y, "#", "body.text.dim"))
        for x, label in zip(columns, ("x", "y", "w", "h")):
            ops.append(text(x, y, label, "body.text.dim", "right"))
        shown = found[:ROWS]
        if wanted and all(int(row[0]) != wanted for row in shown):
            shown[-1:] = [row for row in found if int(row[0]) == wanted] or shown[-1:]
        for number, *box, label in shown:
            y += ROW
            color = "body.handle.active" if int(number) == wanted else "body.text"
            if old:
                color = "body.text.dim"
            name = f"#{number} {label}" if label else f"#{number}"
            ops.append(text(MARGIN, y, name[:13], color))
            for x, value in zip(columns, box):
                ops.append(text(x, y, value, color, "right"))
        more = (int(total.group(1)) if total else len(found)) - len(shown)
        if more > 0:
            y += ROW
            ops.append(text(MARGIN, y, f"and {more} more", "body.text.dim"))
    return {"list": ops, "layout": {"top": bottom + 10, "min_width": 220}}

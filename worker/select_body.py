"""CV Select Object's body: the preview, where a click selects the thing at a point and a
drag the thing in a box.

The image's full size comes from the filter's status, and the preview is placed as m00d's
`image` places it, so a click is turned into full-resolution pixels. Standard library only:
it runs on the thread that reads stdin."""

import re

SIZE = re.compile(r"(\d+)x(\d+) image, (.*)")
MARGIN = 12
TOP = 148  # below the output ports, 20 apiece
SHAPE = 0.85  # the preview's room: its height for its width
CLICK = 4  # graph units a press may move and still be a click
SLOT = 2  # the overlay output
REGION = "image"


def fitted(size, left, top, width, height):
    """Where `image` draws a picture of `size` in this rectangle: fitted and centred."""
    aspect = size[0] / size[1]
    w, h = width, width / aspect
    if h > height:
        w, h = height * aspect, height
    return left + (width - w) / 2, top + (height - h) / 2, w, h


def on_area(x, y, area):
    """The point of the preview nearest to (x, y)."""
    left, top, w, h = area
    return min(max(x, left), left + w), min(max(y, top), top + h)


def pixel(point, area, size):
    """The place on the image, in its pixels, of a point of the preview."""
    return tuple((point[i] - area[i]) / area[i + 2] * size[i] for i in (0, 1))


def chosen(event, area, size):
    """The params a press that ends like this asks for."""
    end = event.get("x", 0.0), event.get("y", 0.0)
    moved = event.get("dx", 0.0), event.get("dy", 0.0)
    start = end[0] - moved[0], end[1] - moved[1]
    a = pixel(on_area(*start, area), area, size)
    if max(map(abs, moved)) <= CLICK:
        x, y = (min(int(a[i]), size[i] - 1) for i in (0, 1))
        return {"prompt": "Point", "x": x, "y": y}
    b = pixel(on_area(*end, area), area, size)
    low = [min(round(min(a[i], b[i])), size[i] - 1) for i in (0, 1)]
    long = [max(1, round(max(a[i], b[i])) - low[i]) for i in (0, 1)]
    return {"prompt": "Box", "x": low[0], "y": low[1], "width": long[0], "height": long[1]}


def draw(message):
    data = message.get("input") or {}
    event = message.get("event") or {}
    call = message.get("call")
    inner = max(1.0, float(data.get("width") or 260) - 2 * MARGIN)
    tall = round(inner * SHAPE)
    status = str((data.get("info") or {}).get("status") or "")
    found = SIZE.match(status)
    driven = set(data.get("driven") or ())
    # A link's value would win over what is stored, so what it drives is left alone.
    can_click = not driven & {"x", "y"}
    can_drag = can_click and not driven & {"width", "height"}

    ops = [{"op": "image", "x": MARGIN, "y": TOP, "w": inner, "h": tall, "slot": SLOT}]
    effects = {}
    state = data.get("state") or {}
    size = (int(found.group(1)), int(found.group(2))) if found else (0, 0)
    if min(size) > 0 and can_click:
        area = fitted(size, MARGIN, TOP, inner, tall)
        ops.append({"op": "region", "id": REGION, "x": area[0], "y": area[1], "w": area[2],
                    "h": area[3], "cursor": "crosshair"})
        band = state.get("band") if data.get("active") == REGION else None
        if event.get("region") == REGION and call in ("drag", "release"):
            values = chosen(event, area, size)
            band = None
            if call == "release":
                # A drag that may not store a box stores nothing.
                if values["prompt"] == "Point" or can_drag:
                    effects["set"] = values
            elif values["prompt"] == "Box" and can_drag:
                end = event.get("x", 0.0), event.get("y", 0.0)
                start = end[0] - event.get("dx", 0.0), end[1] - event.get("dy", 0.0)
                band = [*on_area(*start, area), *on_area(*end, area)]
            # Kept, so that the band stays when the body is drawn for another reason.
            effects["state"] = {"band": band} if band else {}
        if band:
            x0, y0, x1, y1 = band
            ops.append({"op": "stroke_rect", "x": min(x0, x1), "y": min(y0, y1),
                        "w": abs(x1 - x0), "h": abs(y1 - y0), "width": 1.5,
                        "color": "body.handle.active"})

    if not can_click:
        hint = "x, y come from links: clicking is off"
    elif not can_drag:
        hint = "width, height are linked: click only"
    else:
        hint = "click the thing, or drag a box on it"
    y = TOP + tall + 16
    # Always two lines, so that the rows below never move.
    for row, (words, color) in enumerate((
        (found.group(3) if found else status or "no result yet", "body.text"),
        (hint, "body.text.dim"),
    )):
        ops.append({"op": "text", "x": MARGIN, "y": y + 14 * row, "text": words[:60],
                    "color": color, "size": 10})
    answer = {"list": ops, "layout": {"top": y + 14 + 10, "min_width": 220}}
    if effects:
        answer["effects"] = effects
    return answer

"""Checks that the node icons only use what m00d's title bar draws.

It strokes them itself (butt caps, miter joins, no dashes) and does not use an SVG renderer,
so what another viewer shows from round caps or a dash pattern is lost there."""

import re
import tomllib
from xml.etree import ElementTree

from harness import PACK

COVERS = set()  # no node's pixels: runs with the whole suite


def test_every_icon_is_there():
    manifest = tomllib.loads((PACK / "m00d-pack.toml").read_text())
    for node in manifest["node"]:
        assert (PACK / node["icon"]).is_file(), (node["id"], node["icon"])


def test_no_drawing_that_the_title_bar_ignores():
    for path in sorted((PACK / "icons").glob("*.svg")):
        for element in ElementTree.parse(path).iter():
            assert element.get("stroke-dasharray") is None, (path.name, "dashes are drawn solid")
            assert element.get("stroke-linecap", "butt") == "butt", (path.name, "caps are butt")
            assert element.get("stroke-linejoin", "miter") == "miter", (path.name, "joins are miter")
            # A dot made of a tiny stroke shows only through its caps: draw a filled circle.
            tiny = re.search(r"[hv]\s*-?0?\.0\d*(?![\d])", element.get("d", ""))
            assert not tiny, (path.name, tiny and tiny.group(0), "too short to be seen")

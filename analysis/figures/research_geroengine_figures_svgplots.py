"""Read plot geometry from GeroEngine's Matplotlib performance SVGs.

The input contract is the approved B104 SVG dialect, not arbitrary SVG.
Coordinates are normalized to an individual axes rectangle, y down. Preserve
out-of-bounds endpoints: clipping is a rendering operation, and break marks
deliberately extend outside the rectangle. Widths and radii remain in points.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET


def _num(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite SVG coordinate")
    return number


def _tag(element):
    return element.tag.rsplit("}", 1)[-1]


def _styles(element):
    return dict(tuple(part.strip() for part in attr.split(":", 1))
                for attr in element.get("style", "").split(";") if attr.strip())


def _paint(style, clipped):
    def color(key, default):
        value = style.get(key, default)
        if value == "none":
            return None
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
            raise ValueError(f"Unsupported {key}: {value}")
        return value.lower()

    stroke = color("stroke", "none")
    fill = color("fill", "#000000")
    alphas = {_num(style.get(k + "-opacity", "1"))
              for k, ink in (("fill", fill), ("stroke", stroke)) if ink}
    if len(alphas) > 1:
        raise ValueError("Mixed stroke and fill opacity")
    return dict(stroke=stroke, fill=fill, width=_num(style.get("stroke-width", 1)),
                alpha=_num(style.get("opacity", 1)) * next(iter(alphas), 1), clip=clipped)


def _linear(data):
    # Matplotlib writes explicit absolute command letters separated by spaces.
    # Each M starts a new segment, in particular for the three error-bar strokes.
    points = []
    tokens = iter(data.split())
    for op in tokens:
        if op in ("M", "L"):
            if op == "M" and points:
                yield points, False
                points = []
            if op == "L" and not points:
                raise ValueError("SVG line missing its start")
            points.append([_num(next(tokens, "")), _num(next(tokens, ""))])
        elif op in ("z", "Z") and points:
            yield points, True
            points = []
        else:
            raise ValueError(f"Unrecognized SVG path command {op!r}")
    if points:
        yield points, False


def _circle_radius(data):
    # Matplotlib's circle marker is eight cubics about (0, 0).
    parts = data.split()
    if (len(parts) != 60 or parts[0] != "M" or parts[-1] not in ("z", "Z")
            or parts[3:59:7] != ["C"] * 8):
        raise ValueError("Unsupported marker geometry")
    radius = _num(parts[2])
    if radius <= 0 or _num(parts[1]) != 0:
        raise ValueError("Unexpected marker origin")
    for i in range(8):
        k = 4 + 7 * i
        angle = math.pi * (i + 1) / 4
        if (abs(_num(parts[k + 4]) - radius * math.sin(angle)) > 2e-6
                or abs(_num(parts[k + 5]) - radius * math.cos(angle)) > 2e-6):
            raise ValueError("Noncircular marker")
    return radius


def _clip_rect(ref, ids):
    match = re.fullmatch(r"url\(#([^)]+)\)", ref)
    node = ids.get(match[1]) if match else None
    if (node is None or _tag(node) != "clipPath" or len(node) != 1
            or _tag(node[0]) != "rect" or node.get("transform") or node[0].get("transform")):
        raise ValueError(f"Expected rectangular axes clip, got {ref}")
    return [_num(node[0].attrib[key]) for key in ("x", "y", "width", "height")]


def _axis(axis, ids):
    if axis.get("transform") or not len(axis) or not axis[0].get("id", "").startswith("patch_"):
        raise ValueError("Missing untransformed axes background")
    refs = {n.get("clip-path") for n in axis.iter() if n.get("clip-path")}
    if len(refs) != 1:
        raise ValueError(f"Ambiguous axes clipping regions: {refs}")
    box = _clip_rect(next(iter(refs)), ids)
    x, y, w, h = box
    if min(w, h) <= 0:
        raise ValueError(f"Empty axes rectangle {box}")
    # Check that the excluded background actually matches the clip bounds.
    background = axis[0].find("{*}path")
    if background is None or _styles(background).get("fill") != "#ffffff":
        raise ValueError("Unrecognized axes background")
    (corners, closed), = _linear(background.attrib["d"])
    expected = ((x, y + h), (x + w, y + h), (x + w, y), (x, y))
    if (not closed or len(corners) != 4
            or any(math.dist(a, b) > 1e-5 for a, b in zip(corners, expected))):
        raise ValueError("Axes extent differs from clip rectangle")

    def point(u, v):
        return [(u - x) / w, (v - y) / h]

    result = dict(box=box, xticks=[], yticks=[], primitives=[])
    add = result["primitives"].append

    def ticks(group):
        for tick in group:
            key = tick.get("id", "").split("_", 1)[0]
            if key not in ("xtick", "ytick") or not len(tick):
                continue
            # Locate ticks at the marker origin, never the offset text baseline.
            marker, = tick.findall(".//{*}use")
            label, = tick.findall(".//{*}text")
            position = point(_num(marker.attrib["x"]), _num(marker.attrib["y"]))
            result[key + "s"].append([position[0 if key == "xtick" else 1],
                                       "".join(label.itertext()).strip()])

    def draw(element, inherited, clipped):
        tag = _tag(element)
        if tag == "defs":
            return
        if element.get("transform"):
            raise ValueError("Unexpected plot transform")
        style = {**inherited, **_styles(element)}
        clipped = clipped or bool(element.get("clip-path"))
        if tag == "g":
            for child in element:
                draw(child, style, clipped)
            return
        dx = dy = 0.0
        if tag == "use":
            href = element.get("{http://www.w3.org/1999/xlink}href", element.get("href", ""))
            marker = ids.get(href[1:]) if href.startswith("#") else None
            if marker is None or _tag(marker) != "path" or marker.get("transform"):
                raise ValueError(f"Unsupported marker reference {href}")
            dx, dy = _num(element.attrib["x"]), _num(element.attrib["y"])
            style = {**style, **_styles(marker)}
            element = marker
        elif tag != "path":
            raise ValueError(f"Unexpected plot element {tag}")
        data = element.get("d", "")  # empty path = fully clipped or missing datum
        paint = _paint(style, clipped)
        if "C" in data:
            add(dict(type="circle", center=point(dx, dy), radius=_circle_radius(data), **paint))
        else:
            for points, closed in _linear(data):
                add(dict(type="path", points=[point(u + dx, v + dy) for u, v in points],
                         closed=closed, **paint))

    for group in axis[1:]:
        family = group.get("id", "").split("_", 1)[0]
        if family == "matplotlib.axis":
            ticks(group)
        elif family in ("line2d", "PathCollection", "patch"):
            draw(group, {}, bool(axis.get("clip-path")))
        elif family not in ("legend", "text"):
            raise ValueError(f"Unrecognized axes group {family!r}")
    return result


def parse_plot(path):
    """Return one entry per axes in source order for a B104 performance panel."""
    root = ET.parse(path).getroot()
    ids = {node.get("id"): node for node in root.iter() if node.get("id")}
    axes = [el for el in root.iter() if re.fullmatch(r"axes_\d+", el.get("id", ""))]
    if not axes or [el.get("id") for el in axes] != [f"axes_{i+1}" for i in range(len(axes))]:
        raise ValueError(f"{path}: missing or disordered Matplotlib axes")
    try:
        return [_axis(axis, ids) for axis in axes]
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


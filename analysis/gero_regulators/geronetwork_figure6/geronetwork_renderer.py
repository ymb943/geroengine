"""Create the two-panel GeroNetwork figure from its published node and link tables.

Coordinates and offsets are in SVG viewBox units, x rightward/y downward. All
gene-specific overrides use the complete case-sensitive node_id from the CSV.
The SVG retains live text and semantic IDs; the PDF contains text and vectors.
"""
import base64
from copy import deepcopy
import csv
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from .geronetwork_pdf import gene_text_width, render_pdf, resolve_fonts
from .geronetwork_png import render_png


DEFAULT_CONFIG = Path(__file__).with_name("figure6_style.json")
GROUPS = ("I", "II", "III", "Outside")
SVG_NS = "http://www.w3.org/2000/svg"
GENE_ROLES = {"regulator", "target", "regulator_and_target"}
ROW_TOP = 150
LABEL_DEPTH = 150
ET.register_namespace("", SVG_NS)


def number(value, label, positive=False):
    out = float(value)
    if not math.isfinite(out) or (positive and out <= 0):
        raise ValueError(f"{label} must be a finite {'positive ' if positive else ''}number")
    return out


def pair(value, label):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} must be [dx, dy]")
    return tuple(number(v, label) for v in value)


def update_config(base, edits):
    for key, value in edits.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            update_config(base[key], value)
        else:
            base[key] = value


def load_config(config_path, style_overrides=None, *, full_style=False):
    source = Path(config_path).resolve() if config_path else DEFAULT_CONFIG.resolve()
    if full_style:
        cfg = deepcopy(style_overrides)
    else:
        cfg = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        if source != DEFAULT_CONFIG.resolve():
            update_config(cfg, json.loads(source.read_text(encoding="utf-8-sig")))
        if style_overrides:
            update_config(cfg, style_overrides)
    # Edited style files from the earlier two-format release remain usable.
    cfg.setdefault("png_dpi", 600)
    cfg["colors"].setdefault("center_label_text", "#000000")
    cfg["colors"].setdefault("center_label_background", "#FFFFFF")
    for key in ("show_direction_arrows", "show_edge_arrowheads"):
        if not isinstance(cfg[key], bool):
            raise ValueError(f"{key} must be a JSON boolean")
    if type(cfg["png_dpi"]) is not int or cfg["png_dpi"] <= 0:
        raise ValueError("png_dpi must be a positive integer")
    for key in ("width_mm", "gene_font_pt", "annotation_scale", "target_diameter",
                "regulator_scale", "inset_diameter", "outline_width"):
        cfg[key] = number(cfg[key], key, positive=True)
    for group in GROUPS:
        style = cfg["links"][group]
        style["width"] = number(style["width"], f"links.{group}.width", positive=True)
        for token in style["dash"].split():
            number(token, f"links.{group}.dash", positive=True)
    for color in [*cfg["colors"].values(), *(s["color"] for s in cfg["links"].values())]:
        if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise ValueError(f"Color must use six-digit #RRGGBB: {color!r}")
    cfg["label_angle_deg"] = number(cfg["label_angle_deg"], "label_angle_deg")
    folder = cfg["font_directory"]
    if folder and folder != "system:Arial":
        cfg["font_directory"] = (source.parent / folder).resolve()
    return cfg


def read_table(path, fields):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(fields) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        return list(reader)


# Drawn TF × list rows from GeroEngine_S_Table_5.csv (B99).
# SHA-256 of complete table: a75c01f4be93c3575298898287992ba45331c85122c0245968398a20821918b9
MATCHED_RETURNS = Path(__file__).with_name("geronetwork_matched_returns.csv")
MATCHED_RETURNS_SHA256 = "70e62519c0a8085bdd37bd2deb09cf2ca4f4369a6fc6df5fbd97576e2e7f7e1b"


def add_publication_markers(nodes_csv, links_csv, nodes, links):
    """Restore matched-return daggers on reviewed publication inputs only."""
    from .figure_run import PUBLICATION_INPUT_SHA256, sha256
    if (sha256(Path(nodes_csv)) != PUBLICATION_INPUT_SHA256["nodes"]
            or sha256(Path(links_csv)) != PUBLICATION_INPUT_SHA256["links"]):
        return "False"
    if sha256(MATCHED_RETURNS) != MATCHED_RETURNS_SHA256:
        raise ValueError("Publication marker table differs from the reviewed S-Table 5 extract")
    data = read_table(MATCHED_RETURNS, ("node_id", "target_direction", "matched_pass_count",
                                       "matched_usable", "matched_within_list_BH_q"))
    connected = {(edge["source_node_id"], edge["target_direction"]) for edge in links}
    shown, stars, daggers = set(), set(), set()
    for row in data:
        node_id = row["node_id"]
        key = (node_id, row["target_direction"])
        if key in shown or key not in connected:
            raise ValueError(f"Unexpected or duplicate regulator and direction in S-Table 5: {key}")
        shown.add(key)
        count, total = int(row["matched_pass_count"]), int(row["matched_usable"])
        q = number(row["matched_within_list_BH_q"], f"{key} within-list q")
        if total <= 0 or not 0 <= count <= total or not 0 <= q <= 1:
            raise ValueError(f"Invalid matched tests at {key}")
        if q <= 0.05:
            stars.add(node_id)
        if 10 * count < total:
            daggers.add(node_id)
    if shown != connected or stars != {k for k, v in nodes.items() if v["mark"] == "*"}:
        raise ValueError("S-Table 5 does not match the published network edges or asterisks")
    # One visible glyph per regulator even when linked to two directional lists.
    # Only the star darkens the triangle. Return frequency is a separate quantity.
    for key in daggers:
        nodes[key]["return_mark"] = "†"
    return "True"


def read_network(nodes_csv, links_csv, cfg):
    rows = read_table(nodes_csv, ("node_id", "panel", "role", "display_symbol", "target_direction",
                                  "group", "mark", "tier", "x", "y", "width"))
    links = read_table(links_csv, ("edge_id", "panel", "source_node_id", "target_node_id", "group_of_target"))
    nodes = {}
    for row in rows:
        key, role = row["node_id"], row["role"]
        if not key or key in nodes or row["panel"] not in ("a", "b") or role not in GENE_ROLES:
            raise ValueError(f"Invalid or repeated node, role, or panel for {key!r}")
        if role != "regulator" and (row["target_direction"] not in ("up", "down") or row["group"] not in GROUPS):
            raise ValueError(f"Target {key} needs an up/down direction and a group")
        if not row["display_symbol"] or row["mark"] not in ("", "*"):
            raise ValueError(f"Missing gene label or unexpected statistical marker on {key}")
        if role == "target":
            width = cfg["target_diameter"]
        else:
            # The publication layout recorded triangle widths to two decimals.
            # Recompute from the unrounded maximum PPR where it is supplied.
            if row.get("max_shown_ppr"):
                ppr = number(row["max_shown_ppr"], key + " PPR", positive=True)
                width = round(math.sqrt(49000 * ppr), 2)
            else:
                width = number(row["width"], key + " width", positive=True)
            width *= cfg["regulator_scale"]
        nodes[key] = dict(row, x=number(row["x"], key + " x"), y=number(row["y"], key + " y"), w=width)
    for name in ("node_offsets", "label_offsets"):
        unknown = cfg[name].keys() - nodes.keys()
        if unknown:
            raise ValueError(f"Unknown node_id in {name}: {', '.join(sorted(unknown))}")
    seen_pairs, seen_ids = set(), set()
    for link in links:
        key = link["edge_id"]
        ends = link["source_node_id"], link["target_node_id"]
        if not key or key in seen_ids or ends in seen_pairs or ends[0] == ends[1]:
            raise ValueError(f"Invalid, duplicate, or self-directed edge {key!r}")
        seen_ids.add(key)
        seen_pairs.add(ends)
        if not all(n in nodes and nodes[n]["panel"] == link["panel"] for n in ends):
            raise ValueError(f"Edge {key} has a missing endpoint or crosses panels")
        src, dst = (nodes[n] for n in ends)
        if src["role"] == "target" or dst["role"] == "regulator" or dst["group"] != link["group_of_target"]:
            raise ValueError(f"Edge {key} disagrees with endpoint roles or target group")
    return nodes, links


def element(parent, tag, **attrs):
    return ET.SubElement(parent, f"{{{SVG_NS}}}{tag}", {key.replace("_", "-"): str(val) for key, val in attrs.items()})


def font_css(root, family, files):
    if family != "Liberation Sans":
        return family
    # The shared alias pins this SVG to the same redistributable faces as its
    # companion PDF even when a viewer has different default sans-serif faces.
    alias = "GeroNetwork Liberation Sans"
    license_path = Path(__file__).with_name("fonts") / "OFL.txt"
    element(root, "metadata").text = license_path.read_text(encoding="utf-8")
    definitions = []
    for name, weight, style in (("regular", 400, "normal"), ("bold", 700, "normal"), ("italic", 400, "italic")):
        font_data = base64.b64encode(files[name].read_bytes()).decode("ascii")
        definitions.append(f"@font-face{{font-family:'{alias}';font-style:{style};font-weight:{weight};"
                           f"src:url(data:font/ttf;base64,{font_data}) format('truetype');}}")
    element(element(root, "defs"), "style", type="text/css").text = "\n".join(definitions)
    return f"{alias}, Liberation Sans, sans-serif"


def triangle(cx, cy, w):
    return [(cx, cy - w / 2), (cx - w / 2, cy + w / 2), (cx + w / 2, cy + w / 2)]


def leave_point(node, towards):
    """Intersect a centre-to-centre link with the actual circle or triangle."""
    cx, cy, w = node["cx"], node["cy"], node["w"]
    dx, dy = towards[0] - cx, towards[1] - cy
    length = math.hypot(dx, dy)
    if length == 0:
        raise ValueError("Connected nodes have identical coordinates; move one of the nodes")
    if node["role"] == "target":
        return cx + dx / length * w / 2, cy + dy / length * w / 2
    points = triangle(cx, cy, w)
    best = math.inf
    for i in range(3):
        (x1, y1), (x2, y2) = points[i], points[(i + 1) % 3]
        ex, ey = x2 - x1, y2 - y1
        den = dx * ey - dy * ex
        if abs(den) < 1e-9:
            continue
        t = ((x1 - cx) * ey - (y1 - cy) * ex) / den
        u = ((x1 - cx) * dy - (y1 - cy) * dx) / den
        if t > 0 and -1e-9 <= u <= 1 + 1e-9:
            best = min(best, t)
    if not math.isfinite(best):
        raise ValueError(f"Cannot locate boundary of the node at {cx}, {cy}")
    return cx + dx * best, cy + dy * best


def points_attr(coords):
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)


def draw_link(root, source, target, style, heads, shift=0, key=None):
    sx, sy = source["cx"], source["cy"]
    tx, ty = target["cx"], target["cy"]
    start = leave_point(source, (tx, ty))
    end = leave_point(target, (sx, sy))
    length = math.hypot(tx - sx, ty - sy)
    nx, ny = -(ty - sy) / length, (tx - sx) / length
    start = (start[0] + nx * shift, start[1] + ny * shift)
    end = (end[0] + nx * shift, end[1] + ny * shift)
    dx, dy = end[0] - start[0], end[1] - start[1]
    distance = math.hypot(dx, dy)
    if distance == 0:
        raise ValueError(f"Coincident node boundaries on edge {key}")
    ux, uy = dx / distance, dy / distance
    tip = (end[0] - ux * 1.5, end[1] - uy * 1.5)
    base = (tip[0] - ux * 13, tip[1] - uy * 13) if heads else end
    line = element(root, "line", x1=f"{start[0]:.1f}", y1=f"{start[1]:.1f}", x2=f"{base[0]:.1f}",
                   y2=f"{base[1]:.1f}", stroke=style["color"], stroke_width=style["width"], fill="none")
    if key:
        line.set("data-edge-id", key)
    if style["dash"]:
        line.set("stroke-dasharray", style["dash"])
        if style.get("round_caps"):
            line.set("stroke-linecap", "round")
    if heads:
        left = (base[0] - uy * 4.6, base[1] + ux * 4.6)
        right = (base[0] + uy * 4.6, base[1] - ux * 4.6)
        head = element(root, "polygon", points=points_attr((tip, left, right)), fill=style["color"])
        if key:
            head.set("data-edge-head", key)


def draw_node(root, cfg, node):
    cx, cy, w = node["cx"], node["cy"], node["w"]
    colors = cfg["colors"]
    stroke = {"stroke": colors["outline"], "stroke_width": cfg["outline_width"]}
    if node["role"] == "target":
        glyph = element(root, "circle", cx=f"{cx:.1f}", cy=f"{cy:.1f}", r=f"{w / 2:.1f}",
                        fill=colors[node["target_direction"]], **stroke)
    else:
        fill = colors["marked" if node["mark"] else "regulator"]
        glyph = element(root, "polygon", points=points_attr(triangle(cx, cy, w)), fill=fill,
                        stroke_linejoin="round", **stroke)
        if node["role"] == "regulator_and_target":
            element(root, "circle", cx=f"{cx:.1f}", cy=f"{cy + w * 0.14:.1f}", r=f"{cfg['inset_diameter'] / 2:g}",
                    fill=colors[node["target_direction"]], **stroke)
    if "node_id" in node:
        glyph.set("data-node-id", node["node_id"])


def draw_text(root, cfg, x, y, size=None, anchor="start", weight="normal", rotation=None, value=None):
    size = size or f"{28.22 * cfg['annotation_scale']:.2f}"
    text = element(root, "text", x=f"{x:.1f}", y=f"{y:.1f}", font_family=cfg["family"], font_size=size,
                   font_weight=weight, text_anchor=anchor, fill=cfg["colors"]["text"])
    if rotation is not None:
        text.set("transform", f"rotate({rotation:g} {x:.1f} {y:.1f})")
    text.text = value
    return text


def draw_direction(root, x, baseline, em, direction, fill, key, legend=False):
    """A freestanding, upright arrow. The polygon has no text or transform dependency."""
    # x is the left side of the direction symbol's own bounding box.
    center = x + .25 * em
    top, bottom = baseline - .66 * em, baseline + .05 * em
    stem, wing, shoulder = .038 * em, .18 * em, .23 * em
    up = [(center, top),
          (center + wing, top + shoulder), (center + wing - stem, top + shoulder + stem),
          (center + stem, top + .14 * em), (center + stem, bottom),
          (center - stem, bottom), (center - stem, top + .14 * em),
          (center - wing + stem, top + shoulder + stem), (center - wing, top + shoulder)]
    points = up if direction == "up" else [(px, top + bottom - py) for px, py in up]
    glyph = element(root, "polygon", points=points_attr(points), fill=fill)
    glyph.set("data-legend-direction" if legend else "data-direction-for", key)
    glyph.set("data-direction", direction)
    description = "↑ higher in simulated old cells" if direction == "up" else "↓ lower in simulated old cells"
    element(glyph, "title").text = description
    return glyph


def draw_gene_label(root, cfg, n):
    dx, dy = pair(cfg["label_offsets"].get(n["node_id"], [0, 0]), n["node_id"] + " label offset")
    role, angle = n["role"], cfg["label_angle_deg"]
    x, y = n["cx"] + dx, n["cy"] + dy
    if role == "regulator":
        x, y, anchor, rotation = x - 4, y - 34, "start", angle
    elif role == "target":
        x, y, anchor, rotation = x + 6, y + n["w"] / 2 + 15, "end", angle
    else:
        x, y, anchor, rotation = x + n["w"] / 2 + 7, y + 11, "start", None
    canvas_width = number(cfg["canvas"]["width"], "canvas.width", positive=True)
    size = cfg["gene_font_pt"] * 25.4 * canvas_width / (72 * cfg["width_mm"])
    arrow_size = size * 33.51 / 28.22
    show_direction = cfg["show_direction_arrows"] and role != "regulator"
    color = cfg["colors"]["text"]
    group = root
    if role != "regulator":
        group = element(root, "g", role="img")
        behavior = "higher" if n["target_direction"] == "up" else "lower"
        group.set("aria-label", f"{n['display_symbol']}, {behavior} in simulated old cells")
    if role == "target" and show_direction:
        # Reserve space along the name's actual baseline, then place the sign
        # independently in page coordinates. Only the gene name is rotated.
        theta = math.radians(angle)
        arrow_advance = .50 * arrow_size
        arrow_x = x - arrow_advance * math.cos(theta)
        arrow_y = max(y - arrow_advance * math.sin(theta), n["cy"] + dy + n["w"] / 2 + .66 * arrow_size + 2)
        gap = .27 * size
        x -= (arrow_advance + gap) * math.cos(theta)
        y -= (arrow_advance + gap) * math.sin(theta)
    if role == "regulator_and_target":
        color = cfg["colors"]["center_label_text"]
        width = cfg["measure_gene"](n["display_symbol"], n["mark"], size)
        arrow_x, arrow_y = x + width + .17 * size, y
        right = arrow_x + .47 * arrow_size if show_direction else x + width
        padding = .12 * size
        box = element(group, "rect", x=f"{x - padding:.1f}", y=f"{y - .82 * size - padding:.1f}",
                      width=f"{right - x + 2 * padding:.1f}", height=f"{1.07 * size + 2 * padding:.1f}",
                      fill=cfg["colors"]["center_label_background"])
        box.set("data-label-background-for", n["node_id"])
    text = draw_text(group, cfg, x, y, f"{size:.7f}", anchor, rotation=rotation)
    text.set("data-label-for", n["node_id"])
    text.set("fill", color)
    text.set("font-style", "italic")
    text.text = n["display_symbol"]
    marks = n["mark"] + n.get("return_mark", "")
    if marks:
        element(text, "tspan", font_style="normal").text = marks
    if show_direction:
        draw_direction(group, arrow_x, arrow_y, arrow_size, n["target_direction"], color, n["node_id"])


def draw_panel(root, cfg, panel_id, nodes, links, top):
    panel = cfg["panels"][panel_id]
    px, py = pair(panel["offset"], f"panels.{panel_id}.offset")
    tx, ty = pair(panel["title_offset"], "title offset")
    top += py
    title = draw_text(root, cfg, 20 + px + tx, top + 36 + ty, size=f"{35.28 * cfg['annotation_scale']:.2f}")
    title.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    letter = element(title, "tspan", font_weight="bold")
    letter.text, letter.tail = panel_id, "  " + panel["title"]
    table = {}
    for n in nodes:
        row = n["tier"]
        offsets = panel["row_offsets"]
        rx, ry = pair(offsets.get(row, offsets.get("targets" if row.startswith("targets_") else row, [0, 0])), row)
        nx, ny = pair(cfg["node_offsets"].get(n["node_id"], [0, 0]), n["node_id"])
        table[n["node_id"]] = dict(n, cx=px + n["x"] + rx + nx, cy=top + ROW_TOP + n["y"] + ry + ny)
    pairs = {(link["source_node_id"], link["target_node_id"]) for link in links}
    for link in sorted(links, key=lambda row: -GROUPS.index(row["group_of_target"])):
        src, dst = link["source_node_id"], link["target_node_id"]
        shift = 5 if (dst, src) in pairs else 0
        draw_link(root, table[src], table[dst], cfg["links"][link["group_of_target"]],
                  cfg["show_edge_arrowheads"], shift, link["edge_id"])
    for n in table.values():
        draw_node(root, cfg, n)
    for n in table.values():
        draw_gene_label(root, cfg, n)
    target_bottom = max((n["cy"] + cfg["target_diameter"] / 2 for n in table.values() if n["role"] == "target"),
                        default=top + ROW_TOP + cfg["target_diameter"] / 2)
    bracket_y = target_bottom + LABEL_DEPTH
    lowest_key = bracket_y
    for group in GROUPS:
        xs = sorted(n["cx"] for n in table.values() if n["role"] == "target" and n["group"] == group)
        if not xs:
            continue
        dx, dy = pair(panel["group_key_offsets"].get(group, [0, 0]), "group key offset")
        x1, x2, y = xs[0] - 22 + dx, xs[-1] + 22 + dx, bracket_y + dy
        lowest_key = max(lowest_key, y)
        element(root, "path", d=f"M{x1:.1f},{y - 7:.1f} V{y:.1f} H{x2:.1f} V{y - 7:.1f}",
                fill="none", stroke=cfg["colors"]["text"], stroke_width="1.2")
        middle = (x1 + x2) / 2
        text = draw_text(root, cfg, middle, y + 31, anchor="middle")
        if group == "Outside":
            text.text = panel["group_names"][group]
        else:
            text.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            group_label = element(text, "tspan", font_weight="bold")
            group_label.text, group_label.tail = group, "  " + panel["group_names"][group]
        source = dict(cx=middle - 40, cy=y + 48, w=0, role="target")
        target = dict(cx=middle + 40, cy=y + 48, w=0, role="target")
        draw_link(root, source, target, cfg["links"][group], cfg["show_edge_arrowheads"])
    return lowest_key + 66


def draw_legend(root, cfg, top):
    dx, dy = pair(cfg["legend_offset"], "legend_offset")
    components = cfg["legend_component_offsets"]
    sx, sy = pair(components["size"], "legend size offset")
    x, y = 60 + dx + sx, top + dy + sy
    draw_text(root, cfg, x, y, weight="bold", value="GeroRegulator: triangle area shows PPR score")
    for i, score in enumerate((0.01, 0.03, 0.05)):
        cx = x + 30 + i * 100
        size = math.sqrt(49000 * score) * cfg["regulator_scale"]
        draw_node(root, cfg, dict(cx=cx, cy=y + 56, w=size, role="regulator", mark=""))
        draw_text(root, cfg, cx, y + 112, anchor="middle", value=f"{score:.2f}")
    mx, my = pair(components["marks"], "legend marks offset")
    x, y = 760 + dx + mx, top + dy + my
    size = math.sqrt(49000 * 0.0175) * cfg["regulator_scale"]
    draw_node(root, cfg, dict(cx=x + 16, cy=y + 20, w=size, role="regulator", mark="*"))
    if cfg["publication_markers"] == "True":
        draw_text(root, cfg, x + 44, y + 16, value="* Within-list matched q ≤ 0.05")
        draw_text(root, cfg, x + 44, y + 57, value="† Matched return rate < 10%")
    else:
        draw_text(root, cfg, x + 44, y + 16, value="* adjusted P ≤ 0.05 against")
        draw_text(root, cfg, x + 44, y + 47, value="matched random targets")
    draw_node(root, cfg, dict(cx=x + 16, cy=y + 96, w=40 * cfg["regulator_scale"],
                               role="regulator_and_target", target_direction="up", mark=""))
    draw_text(root, cfg, x + 44, y + 106, value="GeroRegulator and GeroTarget")
    tx, ty = pair(components["targets"], "legend targets offset")
    x, y = 1255 + dx + tx, top + dy + ty
    draw_text(root, cfg, x, y, weight="bold", value="GeroTarget: circle")
    for i, (direction, label) in enumerate((("up", "higher in simulated old cells"),
                                            ("down", "lower in simulated old cells"))):
        cy = y + 50 + i * 48
        draw_node(root, cfg, dict(cx=x + 18, cy=cy - 10, w=cfg["target_diameter"], role="target", target_direction=direction))
        text_x = x + 48
        if cfg["show_direction_arrows"]:
            em = 33.51 * cfg["annotation_scale"]
            draw_direction(root, text_x, cy, em, direction, cfg["colors"]["text"], direction, legend=True)
            text_x += .77 * em
        draw_text(root, cfg, text_x, cy, value=label)
    return top + dy + max(sy, my, ty) + 136


def render_geronetworks(nodes_csv, links_csv, output_dir, config_path=None):
    """Write GeroNetwork_final in SVG, PDF and PNG; return absolute paths by format."""
    return _render_with_config(nodes_csv, links_csv, output_dir, load_config(config_path))


def _render_with_config(nodes_csv, links_csv, output_dir, cfg):
    nodes, links = read_network(nodes_csv, links_csv, cfg)
    cfg["publication_markers"] = add_publication_markers(nodes_csv, links_csv, nodes, links)
    family, files = resolve_fonts(cfg["font_directory"])
    root = ET.Element(f"{{{SVG_NS}}}svg")
    desc = element(root, "title")
    desc.text = "Direct regulator–target links in microglia and HSCs"
    cfg["family"] = font_css(root, family, files)
    cfg["measure_gene"] = gene_text_width(cfg["font_directory"])
    canvas = cfg["canvas"]
    left, top_limit = number(canvas["left"], "canvas.left"), number(canvas["top"], "canvas.top")
    width = number(canvas["width"], "canvas.width", positive=True)
    background = element(root, "rect", x=f"{left:g}", y=f"{top_limit:g}", width=f"{width:g}", fill=cfg["colors"]["background"])
    panel_top = 0
    for key in ("a", "b"):
        panel_nodes = [n for n in nodes.values() if n["panel"] == key]
        if panel_nodes:
            panel_links = [link for link in links if link["panel"] == key]
            panel_top = draw_panel(root, cfg, key, panel_nodes, panel_links, panel_top)
    bottom = draw_legend(root, cfg, panel_top + 34) + number(canvas["bottom_padding"], "canvas.bottom_padding")
    height = number(bottom - top_limit, "canvas height", positive=True)
    background.set("height", f"{height:g}")
    root.set("viewBox", f"{left:g} {top_limit:g} {width:g} {height:g}")
    root.set("width", f"{cfg['width_mm']:g}mm")
    root.set("height", f"{cfg['width_mm'] * height / width:.8f}mm")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".figure6-", dir=output_dir) as staging:
        svg_path = Path(staging) / "GeroNetwork_final.svg"
        pdf_path = svg_path.with_suffix(".pdf")
        png_path = svg_path.with_suffix(".png")
        ET.ElementTree(root).write(svg_path, encoding="utf-8", xml_declaration=True)
        render_pdf(svg_path, pdf_path, cfg["font_directory"])
        render_png(pdf_path, png_path, dpi=cfg["png_dpi"], font_directory=cfg["font_directory"])
        outputs = {"svg": svg_path, "pdf": pdf_path, "png": png_path}
        for path in outputs.values():
            os.replace(path, output_dir / path.name)
    return {format_name: str(output_dir / path.name) for format_name, path in outputs.items()}

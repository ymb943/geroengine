"""Write the editable figure's SVG primitives as a one-page vector PDF.

Lengths inside the SVG use its viewBox units. The root dimensions use mm or pt.
This renderer intentionally accepts the elements emitted by geronetwork_renderer.
"""
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

try:
    import reportlab
except ModuleNotFoundError as exc:
    # Prefer the environment's installation. Missing dependencies of an installed
    # ReportLab should report their own error rather than mix two installations.
    if exc.name != "reportlab":
        raise
    archive = Path(__file__).resolve().parent / "vendor" / "reportlab-4.4.9-figure6.pyz"
    if not archive.is_file():
        raise ModuleNotFoundError(
            f"ReportLab is unavailable and the bundled Figure 6 dependency is missing: {archive}. "
            "Extract the complete Figure 6 update into the project."
        ) from exc
    # Import just the root package using Python's standard import lock. Its
    # __path__ then resolves all its own modules inside the archive, including
    # later lazy imports, without keeping the archive on the process search path.
    archive_path = str(archive)
    sys.path.append(archive_path)
    try:
        import reportlab
    finally:
        sys.path.remove(archive_path)

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_FONT_FILES = {
    "Liberation Sans": (("LiberationSans-Regular.ttf",), ("LiberationSans-Bold.ttf",),
                        ("LiberationSans-Italic.ttf",), ("LiberationSans-BoldItalic.ttf",)),
    "Arial": (("arial.ttf", "Arial Regular.ttf"),
              ("arialbd.ttf", "Arial_Bold.ttf", "Arial Bold.ttf"),
              ("ariali.ttf", "Arial_Italic.ttf", "Arial Italic.ttf"),
              ("arialbi.ttf", "Arial_Bold_Italic.ttf", "Arial Bold Italic.ttf")),
}
_STYLE_KEYS = ("regular", "bold", "italic", "bold_italic")
_FONT_STYLES = ((False, False), (True, False), (False, True), (True, True))


def _system_arial_dirs():
    """Ask fontconfig for Arial, then try common Microsoft and Unix font locations."""
    if shutil.which("fc-match"):
        resolved = subprocess.run(
            ["fc-match", "-f", "%{family}\n%{file}", "Arial"],
            capture_output=True, text=True, check=False,
        ).stdout.splitlines()
        if len(resolved) == 2 and "arial" in resolved[0].casefold().split(","):
            yield Path(resolved[1]).parent
    if os.name == "nt":
        yield Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        if "LOCALAPPDATA" in os.environ:
            yield Path(os.environ["LOCALAPPDATA"]) / "Microsoft/Windows/Fonts"
    else:
        yield Path("/usr/share/fonts/truetype/msttcorefonts")
        yield Path("/usr/local/share/fonts")
        yield Path.home() / ".local/share/fonts"
        yield Path.home() / ".fonts"
        yield Path("/System/Library/Fonts/Supplemental")
        yield Path("/Library/Fonts")


def resolve_fonts(font_directory=None):
    """Return (family name, four absolute face paths) for PDF and SVG.

    None selects bundled Liberation Sans. "system:Arial" requires local Arial.
    A custom directory accepts all four Arial or Liberation Sans faces, with Arial
    taking priority if both are present. Explicit unavailable choices raise an error.
    """
    if font_directory is None:
        directories = [Path(__file__).resolve().with_name("fonts")]
        families = ("Liberation Sans",)
    elif str(font_directory) == "system:Arial":
        directories = _system_arial_dirs()
        families = ("Arial",)
    else:
        directories = [Path(font_directory).expanduser()]
        families = ("Arial", "Liberation Sans")
    for directory in directories:
        if not directory.is_dir():
            continue
        paths = {p.name.casefold(): p.resolve() for p in directory.iterdir() if p.is_file()}
        for family in families:
            faces = [next((paths[n.casefold()] for n in names if n.casefold() in paths), None)
                     for names in _FONT_FILES[family]]
            if all(faces):
                return family, dict(zip(_STYLE_KEYS, faces))
    raise ValueError(f"Couldn't find all four {' or '.join(families)} TTF faces in "
                     f"{font_directory or 'the bundled fonts directory'}. "
                     "Pass a font directory, or select the default bundled Liberation Sans.")


def _fonts(directory):
    _, paths = resolve_fonts(directory)
    registered = {}
    for kind, key in zip(_FONT_STYLES, _STYLE_KEYS):
        font_path = paths[key]
        digest = hashlib.sha256(font_path.read_bytes()).hexdigest()[:16]
        face = "GeroFigure" + digest
        if face not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(face, str(font_path)))
        registered[kind] = face
    return registered


def gene_text_width(directory=None):
    """Measure the published italic gene and its upright mark in drawing units."""
    faces = _fonts(directory)

    def measure(symbol, mark, size):
        return (pdfmetrics.stringWidth(symbol, faces[(False, True)], size)
                + pdfmetrics.stringWidth(mark, faces[(False, False)], size))

    return measure


def _points(value):
    m = re.fullmatch(rf"({_NUMBER})\s*(mm|pt|in)", value)
    if m is None:
        raise ValueError(f"Unsupported physical page size: {value}")
    return float(m[1]) * {"mm": 72 / 25.4, "pt": 1, "in": 72}[m[2]]


def _numbers(value):
    return [float(n) for n in re.findall(_NUMBER, value)]


def _transform(c, value):
    for fname, args in re.findall(r"(\w+)\(([^()]*)\)", value):
        nums = _numbers(args)
        if fname == "translate" and len(nums) in (1, 2):
            c.translate(nums[0], nums[1] if len(nums) == 2 else 0)
        elif fname == "scale" and len(nums) in (1, 2):
            c.scale(nums[0], nums[-1])
        elif fname == "rotate" and len(nums) in (1, 3):
            if len(nums) == 3:
                c.translate(nums[1], nums[2])
            c.rotate(nums[0])
            if len(nums) == 3:
                c.translate(-nums[1], -nums[2])
        elif fname == "matrix" and len(nums) == 6:
            c.transform(*nums)
        else:
            raise ValueError(f"Unsupported figure transform: {fname}({args})")


def _path(c, commands):
    tokens = re.findall(rf"[A-Za-z]|{_NUMBER}", commands)
    p = c.beginPath()
    idx = 0
    x = y = 0.0
    command = None
    while idx < len(tokens):
        if tokens[idx].isalpha():
            command = tokens[idx]
            idx += 1
        if command in ("M", "L"):
            x, y = map(float, tokens[idx:idx+2])
            idx += 2
            if command == "M":
                p.moveTo(x, y)
                command = "L"
            else:
                p.lineTo(x, y)
        elif command in ("V", "H"):
            val = float(tokens[idx])
            idx += 1
            if command == "H":
                x = val
            else:
                y = val
            p.lineTo(x, y)
        elif command in ("Z", "z"):
            p.close()
            command = None
        else:
            raise ValueError(f"Unsupported figure path command: {command}")
    return p


def _draw_text(c, element, style, fonts):
    chunks = [(element.text, style)]
    for child in element:
        if child.tag.rsplit("}", 1)[-1] != "tspan":
            raise ValueError(f"Unsupported child of text: {child.tag}")
        chunks.extend(((child.text, {**style, **child.attrib}), (child.tail, style)))

    # Ignore formatting indentation at text boundaries. Keep intentional inline
    # spacing, including the two-space gap in panel and biological-group headings.
    normalized = []
    preserve = style.get("{http://www.w3.org/XML/1998/namespace}space") == "preserve"
    for s, attrs in chunks:
        if not s:
            continue
        if preserve:
            s = re.sub(r"[\r\n\t]", " ", s)
        else:
            s = re.sub(r" *[\r\n\t]+[ \r\n\t]*", " ", s)
            if not normalized or normalized[-1][0].endswith(" "):
                s = s.lstrip(" ")
        if s:
            normalized.append((s, attrs))
    if normalized and not preserve:
        s, attrs = normalized[-1]
        normalized[-1] = (s.rstrip(" "), attrs)
    runs = []
    for s, attrs in normalized:
        if not s:
            continue
        weight = attrs.get("font-weight", "normal")
        italic = attrs.get("font-style") in ("italic", "oblique")
        font = fonts[(weight in ("bold", "600", "700", "800", "900"), italic)]
        em = float(attrs.get("font-size", 12))
        angle = float(attrs.get("rotate", 0))
        fragments = tuple(s) if angle else (s,)
        for fragment in fragments:
            runs.append((fragment, font, em, angle, pdfmetrics.stringWidth(fragment, font, em)))

    width = sum(run[-1] for run in runs)
    offset = {"start": 0, "middle": -width / 2, "end": -width}[style.get("text-anchor", "start")]
    c.translate(float(element.get("x", 0)), float(element.get("y", 0)))
    c.scale(1, -1)
    # Restore PDF text state after drawing the white halo so the second pass is a solid fill.
    passes = (1, 0) if style.get("paint-order", "").startswith("stroke") else (0,)
    for mode in passes:
        c.saveState()
        cursor = offset
        for fragment, font, em, angle, advance in runs:
            t = c.beginText()
            theta = math.radians(-angle)
            co, si = math.cos(theta), math.sin(theta)
            t.setTextTransform(co, si, -si, co, cursor, 0)
            t.setTextRenderMode(mode)
            t.setFont(font, em)
            t.textOut(fragment)
            c.drawText(t)
            cursor += advance
        c.restoreState()


def _draw(c, element, inherited, fonts):
    tag = element.tag.rsplit("}", 1)[-1]
    if tag in ("title", "desc", "metadata", "defs", "style"):
        return
    style = {**inherited, **element.attrib}
    c.saveState()
    try:
        _transform(c, element.get("transform", ""))
        if tag == "g":
            # Transforms are cumulative through the canvas, not presentation attributes.
            for child in element:
                _draw(c, child, style, fonts)
            return
        stroke = style.get("stroke", "none") != "none"
        fill = style.get("fill", "#000000") != "none"
        if stroke:
            c.setStrokeColor(HexColor(style["stroke"]))
        if fill:
            c.setFillColor(HexColor(style.get("fill", "#000000")))
        c.setLineWidth(float(style.get("stroke-width", 1)))
        c.setLineCap({"butt": 0, "round": 1, "square": 2}[style.get("stroke-linecap", "butt")])
        c.setLineJoin({"miter": 0, "round": 1, "bevel": 2}[style.get("stroke-linejoin", "miter")])
        dash = style.get("stroke-dasharray", "none")
        if dash != "none":
            c.setDash(_numbers(dash))
        def xy(*names):
            return [float(element.get(n, 0)) for n in names]
        if tag == "line":
            if stroke:
                c.line(*xy("x1", "y1", "x2", "y2"))
        elif tag == "circle":
            c.circle(*xy("cx", "cy", "r"), stroke=stroke, fill=fill)
        elif tag == "rect":
            c.rect(*xy("x", "y", "width", "height"), stroke=stroke, fill=fill)
        elif tag == "polygon":
            pts = _numbers(element.get("points"))
            if len(pts) < 6 or len(pts) % 2:
                raise ValueError(f"Invalid polygon: {pts}")
            path = c.beginPath()
            path.moveTo(*pts[:2])
            for i in range(2, len(pts), 2):
                path.lineTo(pts[i], pts[i+1])
            path.close()
            c.drawPath(path, stroke=stroke, fill=fill)
        elif tag == "path":
            c.drawPath(_path(c, element.get("d")), stroke=stroke, fill=fill)
        elif tag == "text":
            _draw_text(c, element, style, fonts)
        else:
            raise ValueError(f"Unsupported figure element: {tag}")
    finally:
        c.restoreState()


def render_pdf(svg_path, pdf_path, font_directory=None):
    """Render an editable figure SVG to PDF, embedding the supplied font family."""
    root = ET.parse(svg_path).getroot()
    x, y, width, height = _numbers(root.attrib["viewBox"])
    page = tuple(_points(root.attrib[k]) for k in ("width", "height"))
    fonts = _fonts(font_directory)
    target = Path(pdf_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=".geronetwork-", suffix=".pdf", dir=target.parent, delete=False) as temp:
        filename = temp.name
    try:
        canvas = Canvas(filename, pagesize=page, pageCompression=1, invariant=1,
                        initialFontName=fonts[(False, False)])
        canvas.setTitle("Direct regulator-target links in microglia and HSCs")
        canvas.translate(0, page[1])
        canvas.scale(page[0] / width, -page[1] / height)
        canvas.translate(-x, -y)
        for element in root:
            _draw(canvas, element, {}, fonts)
        canvas.showPage()
        canvas.save()
        os.replace(filename, target)
    finally:
        if os.path.exists(filename):
            os.unlink(filename)
    return target

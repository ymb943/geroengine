"""Headless raster fallback for the SVG primitives supported by the Figure 6 PDF writer."""
from functools import lru_cache
from io import BytesIO
import math
import xml.etree.ElementTree as ET

from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from PIL import Image

from . import geronetwork_pdf as vector


class _Path:
    def __init__(self):
        self.vertices, self.codes = [], []

    def moveTo(self, x, y):
        self.vertices.append((x, y))
        self.codes.append(Path.MOVETO)

    def lineTo(self, x, y):
        self.vertices.append((x, y))
        self.codes.append(Path.LINETO)

    def close(self):
        self.vertices.append((0, 0))
        self.codes.append(Path.CLOSEPOLY)


class _Text:
    def setTextTransform(self, *matrix):
        self.matrix = matrix

    def setTextRenderMode(self, mode):
        self.mode = mode

    def setFont(self, font, size):
        self.font, self.size = font, size

    def textOut(self, text):
        self.text = text


@lru_cache(maxsize=1024)
def _glyph(font, char):
    filename = vector.pdfmetrics.getFont(font).face.filename
    return TextPath((0, 0), char, size=1, prop=FontProperties(fname=filename), usetex=False)


class _AggCanvas(vector.Canvas):
    """Reuse the PDF canvas graphics state while painting paths with Agg."""

    def __init__(self, points, size, dpi, first_font):
        super().__init__(BytesIO(), pagesize=points, initialFontName=first_font, invariant=1)
        # Agg's 72 dpi makes the graphics context's line and dash widths pixel units.
        self.raster = RendererAgg(*size, 72)
        self.pixel_scale = dpi / 72
        self._lineDash = ((), 0)

    def setDash(self, array=(), phase=0):
        self._lineDash = (tuple(array), phase)

    def beginPath(self):
        return _Path()

    def beginText(self):
        return _Text()

    def _paint(self, path, transform, stroke, fill):
        if not stroke and not fill:
            return
        current = Affine2D.from_values(*self._currentMatrix)
        to_pixels = current + Affine2D().scale(self.pixel_scale)
        a, b, c, d, _, _ = self._currentMatrix
        pen_scale = math.sqrt(abs(a * d - b * c)) * self.pixel_scale
        gc = self.raster.new_gc()
        gc.set_snap(False)
        gc.set_linewidth(self._lineWidth * pen_scale if stroke else 0)
        if stroke:
            gc.set_foreground(self._strokeColorObj.rgb(), isRGBA=False)
            gc.set_capstyle(("butt", "round", "projecting")[self._lineCap])
            gc.set_joinstyle(("miter", "round", "bevel")[self._lineJoin])
            dashes, offset = self._lineDash
            if dashes:
                gc.set_dashes(offset * pen_scale, [value * pen_scale for value in dashes])
        self.raster.draw_path(gc, path, transform + to_pixels, self._fillColorObj.rgb() if fill else None)
        gc.restore()

    def line(self, x1, y1, x2, y2):
        self._paint(Path([(x1, y1), (x2, y2)]), Affine2D(), True, False)

    def circle(self, x, y, r, stroke=1, fill=0):
        self._paint(Path.unit_circle(), Affine2D().scale(r).translate(x, y), stroke, fill)

    def rect(self, x, y, width, height, stroke=1, fill=0):
        self._paint(Path.unit_rectangle(), Affine2D().scale(width, height).translate(x, y), stroke, fill)

    def drawPath(self, path, stroke=1, fill=0):
        self._paint(Path(path.vertices, path.codes), Affine2D(), stroke, fill)

    def drawText(self, text):
        placement = Affine2D.from_values(*text.matrix)
        advance = 0
        for char in text.text:
            if not char.isspace():
                transform = Affine2D().scale(text.size).translate(advance, 0) + placement
                self._paint(_glyph(text.font, char), transform, text.mode == 1, text.mode == 0)
            # ReportLab's simple TrueType text uses individual glyph advances.
            advance += vector.pdfmetrics.stringWidth(char, text.font, text.size)


def render_agg(svg_path, output, page_points, size, dpi, font_directory):
    root = ET.parse(svg_path).getroot()
    x, y, width, height = vector._numbers(root.attrib["viewBox"])
    fonts = vector._fonts(font_directory)
    canvas = _AggCanvas(page_points, size, dpi, fonts[(False, False)])
    # The partial pixel at the top follows the same page origin as a PDF rasterizer.
    canvas.translate(0, size[1] / canvas.pixel_scale)
    canvas.scale(page_points[0] / width, -page_points[1] / height)
    canvas.translate(-x, -y)
    for element in root:
        vector._draw(canvas, element, {}, fonts)
    with Image.frombuffer("RGBA", size, canvas.raster.buffer_rgba(), "raw", "RGBA", 0, 1) as rgba:
        with rgba.convert("RGB") as rgb:
            rgb.save(output, format="PNG")

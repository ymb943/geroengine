"""Publication figure drawing in one coordinate system (1200 units across).

This is deliberately small. Plot primitives go to PDF and SVG directly.
The PNG uses the same coordinates and a high-resolution Pillow canvas.
"""
from __future__ import annotations

import base64
import io
import math
from pathlib import Path
from functools import lru_cache
import xml.etree.ElementTree as ET

from PIL import Image, ImageColor, ImageDraw, ImageFont

# The existing GeroNetwork module also handles the project's offline ReportLab distribution.
from gero_regulators.geronetwork_figure6 import geronetwork_pdf as _network_pdf
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

FONTS = Path(_network_pdf.__file__).resolve().parent / "fonts"
FACES = {"normal": "LiberationSans-Regular", "bold": "LiberationSans-Bold"}
INK = "#20272a"
NS = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"


@lru_cache(maxsize=96)
def _pillow_font(face, size):
    return ImageFont.truetype(str(FONTS / (face + ".ttf")), size)


def as_white(im):
    if "A" not in im.getbands():
        return im.convert("RGB")
    result = Image.new("RGB", im.size, "white")
    result.paste(im, (0, 0), im.getchannel("A"))
    return result


def _rgb(text):
    return ImageColor.getrgb(text)


class Sheet:
    def __init__(self, stem, height, style, title):
        self.stem = Path(stem)
        self.stem.parent.mkdir(parents=True, exist_ok=True)
        self.W, self.H = 1200, height
        self.dpi = style["dpi"]
        self.mm = style["width_mm"]
        self.k = self.mm / 25.4 * 72 / self.W
        self.scale = self.mm / 25.4 * self.dpi / self.W
        self.image = Image.new("RGB", (round(self.W * self.scale), round(self.H * self.scale)), "white")
        self.draw = ImageDraw.Draw(self.image)
        for face in FACES.values():
            if face not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(face, str(FONTS / (face + ".ttf"))))
        self.pdf = Canvas(str(self.stem.with_suffix(".pdf")), pagesize=(self.W * self.k, self.H * self.k),
                          pageCompression=1, invariant=1)
        self.pdf.setTitle(title)
        self.pdf.setAuthor("GeroEngine")
        self.pdf.scale(self.k, self.k)
        self.svg = ET.Element("svg", {"xmlns": NS, "xmlns:xlink": XLINK, "width": f"{self.mm:g}mm",
                                    "height": f"{self.mm * height / self.W:.5f}mm",
                                    "viewBox": f"0 0 1200 {height}"})
        ET.SubElement(self.svg, "title").text = title
        self.defs = ET.SubElement(self.svg, "defs")
        ET.SubElement(self.svg, "rect", width="1200", height=str(height), fill="white")
        self.group = self.svg
        self.clip = None
        self.clip_id = None
        self.panel_ids = []
        self.labels = []
        self.frames = []
        self.inputs = []
        self.primitive_count = 0
        self.used_glyphs = set()

    def section(self, name):
        if name in self.panel_ids:
            raise ValueError("Duplicate panel " + name)
        self.group = ET.SubElement(self.svg, "g", id="panel-" + name)
        self.panel_ids.append(name)

    def _bounds(self, box, desc):
        x, y, w, h = box
        if min(w, h) <= 0 or x < -0.05 or y < -0.05 or x+w > self.W+.05 or y+h > self.H+.05:
            raise ValueError(f"Outside sheet {self.stem.name}: {box} {desc}")

    def label(self, x, y, label, size=15, bold=False, align="middle", color=INK,
              max_width=None, vertical=False):
        """x,y is an optical midpoint. Vertical labels read bottom to top."""
        face = FACES["bold" if bold else "normal"]
        if not label:
            return
        if any(ord(ch) not in pdfmetrics.getFont(face).face.charToGlyph for ch in label):
            raise ValueError("Unsupported glyph in " + label)
        self.used_glyphs.update(label)
        length = pdfmetrics.stringWidth(label, face, size)
        if max_width and length > max_width:
            size *= max_width / length
            length = max_width
        offset = {"middle": -length/2, "start": 0, "end": -length}[align]
        box = (x-size*.52, y-offset-length, size*1.04, length) if vertical else (x+offset, y-size*.52, length, size*1.04)
        self._bounds(box, label)
        self.labels.append({"text": label, "bounds": [round(n, 3) for n in box],
                            "size": round(size, 3), "panel": self.group.get("id", "")})
        c = self.pdf
        c.saveState()
        c.translate(x, self.H-y)
        if vertical:
            c.rotate(90)
        c.setFont(face, size)
        c.setFillColor(HexColor(color))
        c.drawString(offset, -size*.34, label)
        c.restoreState()
        item = ET.SubElement(self.group, "text", {
            "x": str(x), "y": str(y+size*.34), "text-anchor": align,
            "font-family": "Liberation Sans,Arial,Helvetica,sans-serif",
            "font-size": f"{size:.5f}", "font-weight": "bold" if bold else "normal", "fill": color})
        if vertical:
            item.set("transform", f"rotate(-90 {x} {y})")
        item.text = label
        s = self.scale
        f = _pillow_font(face, max(1, round(size*s)))
        if not vertical:
            self.draw.text((round(x*s), round((y+size*.34)*s)), label, font=f, fill=color,
                           anchor={"middle":"ms", "start":"ls", "end":"rs"}[align])
        else:
            pad = math.ceil(size*s)
            width = math.ceil(f.getlength(label)) + 2*pad
            stamp = Image.new("L", (width, 2*pad), 0)
            ImageDraw.Draw(stamp).text((width/2, pad+size*s*.34), label, font=f, fill=255, anchor="ms")
            stamp = stamp.transpose(Image.Transpose.ROTATE_90)
            self.image.paste(_rgb(color), (round(x*s-pad), round(y*s-width/2),
                             round(x*s-pad)+stamp.width, round(y*s-width/2)+stamp.height), stamp)

    def place(self, path, box, *, trim=False, crop=None, stretch=False, name="", top_align=False):
        """Fit a raster without distorting it. Only a bare, calibrated data rectangle can be scaled by axis."""
        x, y, w, h = box
        self._bounds(box, str(path))
        with Image.open(path) as old:
            im = as_white(old)
        if crop is not None:
            im = im.crop(crop)
        if trim:
            gray = im.convert("L")
            edge = gray.point(lambda v: 255 if v < 249 else 0).getbbox()
            if not edge:
                raise ValueError(f"Blank source {path}")
            im = im.crop(edge)
        if not stretch:
            scale = min(w/im.width, h/im.height)
            dw, dh = im.width*scale, im.height*scale
            x += (w-dw)/2
            y += 0 if top_align else (h-dh)/2
            w, h = dw, dh
        elif crop is None:
            raise ValueError("Only calibrated data regions may be fitted separately.")
        s = self.scale
        size = (max(1,round((x+w)*s)-round(x*s)), max(1,round((y+h)*s)-round(y*s)))
        native = im.size
        if im.width > size[0]*1.2 and im.height > size[1]*1.2:
            im.thumbnail(size, Image.Resampling.LANCZOS)
        self.image.paste(im.resize(size, Image.Resampling.LANCZOS), (round(x*s),round(y*s)))
        self.pdf.drawImage(ImageReader(im), x, self.H-y-h, w, h)
        encoded = io.BytesIO()
        im.save(encoded, format="PNG", compress_level=3)
        ET.SubElement(self.group, "image", {"x": str(x), "y": str(y), "width": str(w), "height": str(h),
                      "preserveAspectRatio": "none", "xlink:href": "data:image/png;base64," +
                      base64.b64encode(encoded.getvalue()).decode("ascii")})
        self.inputs.append(dict(name=name or Path(path).name, source_px=list(native), crop=crop,
                           box=[round(v,4) for v in (x,y,w,h)], calibrated_axes=stretch))

    def set_clip(self, rect):
        self.clip = rect
        self.clip_id = "clip" + str(len(self.defs))
        x,y,w,h = rect
        clip = ET.SubElement(self.defs, "clipPath", id=self.clip_id)
        ET.SubElement(clip, "rect", x=str(x), y=str(y), width=str(w), height=str(h))

    def shape(self, points, *, closed=False, stroke=None, fill=None, width=1, alpha=1,
              radius=0, clip=False):
        if not points or not (stroke or fill):
            return
        if not all(math.isfinite(v) for p in points for v in p):
            raise ValueError("Non-finite plot coordinates")
        self.primitive_count += 1
        c = self.pdf
        c.saveState()
        attrs = {"stroke": stroke or "none", "fill": fill or "none", "stroke-width": str(width),
                 "opacity": str(alpha), "stroke-linejoin": "round"}
        if clip:
            x0,y0,w0,h0 = self.clip
            clipper = c.beginPath()
            clipper.rect(x0,self.H-y0-h0,w0,h0)
            c.clipPath(clipper,stroke=0,fill=0)
            attrs["clip-path"] = f"url(#{self.clip_id})"
        if stroke:
            c.setStrokeColor(HexColor(stroke))
            c.setLineWidth(width)
            c.setLineJoin(1)
        if fill:
            c.setFillColor(HexColor(fill))
        if alpha < 1:
            c.setStrokeAlpha(alpha)
            c.setFillAlpha(alpha)
        x,y = points[0]
        if radius:
            c.circle(x, self.H-y, radius, stroke=int(bool(stroke)), fill=int(bool(fill)))
            ET.SubElement(self.group, "circle", attrs, cx=str(x), cy=str(y), r=str(radius))
        else:
            path = c.beginPath()
            path.moveTo(x, self.H-y)
            for px,py in points[1:]:
                path.lineTo(px,self.H-py)
            if closed:
                path.close()
            c.drawPath(path,stroke=int(bool(stroke)),fill=int(bool(fill)))
            d = "M " + " L ".join(f"{x:.6f} {y:.6f}" for x,y in points) + (" Z" if closed else "")
            ET.SubElement(self.group,"path",attrs,d=d)
        c.restoreState()
        # Rasterize only the visible intersection, even for bars crossing a broken axis.
        scale = self.scale
        pixels = [(round(x*scale),round(y*scale)) for x,y in points]
        xs,ys = zip(*pixels)
        m = math.ceil((radius+width)*scale)+2
        x1,y1 = max(0,min(xs)-m), max(0,min(ys)-m)
        x2,y2 = min(self.image.width,max(xs)+m), min(self.image.height,max(ys)+m)
        if clip:
            x1,y1 = max(x1,round(x0*scale)),max(y1,round(y0*scale))
            x2,y2 = min(x2,round((x0+w0)*scale)),min(y2,round((y0+h0)*scale))
        if x1>=x2 or y1>=y2:
            return
        patch = Image.new("RGBA", (x2-x1,y2-y1))
        pen = ImageDraw.Draw(patch)
        def color(v):
            return _rgb(v)+(round(alpha*255),) if v else None
        pts = [(x-x1,y-y1) for x,y in pixels]
        thick = max(1,round(width*scale))
        if radius:
            x,y=pts[0]
            r=radius*scale
            pen.ellipse((x-r,y-r,x+r,y+r), fill=color(fill), outline=color(stroke), width=thick)
        else:
            if fill and len(pts)>=3:
                pen.polygon(pts, fill=color(fill))
            if stroke:
                pen.line(pts + (pts[:1] if closed else []),fill=color(stroke),width=thick,joint="curve")
        self.image.paste(patch,(x1,y1),patch)

    def line(self,x,y,u,v,width=1,color=INK):
        self.shape([(x,y),(u,v)],stroke=color,width=width)

    def bar(self,x,y,w,h,color,alpha=1):
        self.shape([(x,y),(x+w,y),(x+w,y+h),(x,y+h)],fill=color,alpha=alpha,closed=True)

    def finish(self):
        self.pdf.showPage()
        self.pdf.save()
        self.image.save(self.stem.with_suffix(".png"),dpi=(self.dpi,self.dpi),compress_level=4)
        if self.used_glyphs:
            # Keep text editable and use the bundled matching family if installed.
            self.svg.set("font-family","Liberation Sans, Arial, sans-serif")
        ET.ElementTree(self.svg).write(self.stem.with_suffix(".svg"),encoding="utf-8",xml_declaration=True)
        return dict(figure=self.stem.name, size_px=list(self.image.size), viewbox=[self.W,self.H],
                    groups=self.panel_ids, labels=self.labels, axes=self.frames, rasters=self.inputs,
                    primitives=self.primitive_count)


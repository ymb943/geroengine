"""Rasterize the staged Figure 6 artwork and preserve the requested print density."""
from contextlib import closing
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
import zlib


_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_MAX_PIXELS = 100_000_000


def _chunks(stream):
    if stream.read(8) != _SIGNATURE:
        raise ValueError("The renderer did not produce a PNG file")
    while True:
        header = stream.read(8)
        if len(header) != 8:
            raise ValueError("Truncated PNG")
        length, kind = struct.unpack(">I4s", header)
        data = stream.read(length)
        checksum = stream.read(4)
        if len(data) != length or checksum != struct.pack(">I", zlib.crc32(data, zlib.crc32(kind))):
            raise ValueError(f"Damaged PNG chunk {kind!r}")
        yield kind, data
        if kind == b"IEND":
            return


def _write_chunk(stream, kind, data):
    stream.write(struct.pack(">I", len(data)) + kind)
    stream.write(data)
    stream.write(struct.pack(">I", zlib.crc32(data, zlib.crc32(kind))))


def read_png_metadata(path):
    """Return image dimensions, encoded print density, and renderer identity."""
    info = {}
    with Path(path).open("rb") as stream:
        for kind, data in _chunks(stream):
            if kind == b"IHDR":
                info["width_px"], info["height_px"] = struct.unpack(">II", data[:8])
            elif kind == b"pHYs":
                xppm, yppm, unit = struct.unpack(">IIB", data)
                if unit == 1:
                    info.update(dpi_x=xppm * 0.0254, dpi_y=yppm * 0.0254)
            elif kind == b"tEXt" and data.startswith(b"Software\0"):
                info["backend"] = data.split(b"\0", 1)[1].decode("latin1")
            elif kind == b"IDAT":
                break
    return info


def _finish_png(raw, dest, dpi, backend, expected_size):
    ppm = round(dpi / 0.0254)
    with raw.open("rb") as source, dest.open("wb") as target:
        target.write(_SIGNATURE)
        for kind, data in _chunks(source):
            if kind == b"pHYs" or (kind == b"tEXt" and data.startswith(b"Software\0")):
                continue
            _write_chunk(target, kind, data)
            if kind == b"IHDR":
                size = struct.unpack(">II", data[:8])
                if size != expected_size:
                    raise ValueError(f"Expected Figure 6 at {expected_size} pixels, got {size}")
                _write_chunk(target, b"pHYs", struct.pack(">IIB", ppm, ppm, 1))
                _write_chunk(target, b"tEXt", b"Software\0" + backend.encode("ascii"))


def _page_size(pdf, dpi):
    # This project writes a single unrotated ReportLab page with an explicit MediaBox.
    number = rb"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
    matches = re.findall(rb"/MediaBox\s*\[\s*(" + rb")\s+(".join([number] * 4) + rb")\s*\]", pdf.read_bytes())
    if len(matches) != 1:
        raise ValueError("Expected a single Figure 6 PDF page with an explicit MediaBox")
    left, bottom, right, top = map(float, matches[0])
    points = (right - left, top - bottom)
    size = tuple(math.ceil(p * dpi / 72) for p in points)
    if min(size) <= 0 or math.prod(size) > _MAX_PIXELS:
        raise ValueError(f"Requested PNG size {size} exceeds the supported 100-megapixel canvas")
    return points, size


def _rasterize(pdf, raw, dpi, points, size, font_directory):
    diagnostics = []
    for program in ("pdftocairo", "pdftoppm"):
        tool = shutil.which(program)
        if tool:
            cmd = [tool, "-f", "1", "-l", "1", "-singlefile", "-png", "-r", str(dpi), str(pdf), str(raw.with_suffix(""))]
            try:
                subprocess.run(cmd, check=True, capture_output=True)
                if raw.is_file():
                    return program
            except (OSError, subprocess.CalledProcessError) as exc:
                diagnostics.append(f"{program}: {exc}")
            raw.unlink(missing_ok=True)
    try:
        import pypdfium2 as pdfium
        from PIL import Image
    except (ImportError, OSError) as exc:
        diagnostics.append(f"PDFium: {exc}")
    else:
        with closing(pdfium.PdfDocument(str(pdf))) as doc, closing(doc[0]) as page:
            with closing(page.render(scale=dpi / 72)) as bitmap:
                with bitmap.to_pil() as image:
                    image.save(raw, format="PNG")
        return "PDFium"
    try:
        from .geronetwork_png_agg import render_agg
    except (ImportError, OSError) as exc:
        diagnostics.append(f"Matplotlib/Pillow: {exc}")
        raise RuntimeError("Figure 6 PNG needs pdftocairo, pdftoppm, PDFium with Pillow, "
                           "or the project's Matplotlib/Pillow stack. " + " | ".join(diagnostics)) from exc
    render_agg(pdf.with_suffix(".svg"), raw, points, size, dpi, font_directory)
    return "Matplotlib Agg"


def render_png(pdf_path, png_path, *, dpi=600, font_directory=None):
    """Write the raster atomically using the staged PDF or its matching SVG."""
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi <= 0:
        raise ValueError("png_dpi must be a positive integer")
    pdf, target = Path(pdf_path).resolve(), Path(png_path).resolve()
    points, size = _page_size(pdf, dpi)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".figure6-png-", dir=target.parent) as staging:
        raw, finished = Path(staging) / "page.png", Path(staging) / "figure.png"
        backend = _rasterize(pdf, raw, dpi, points, size, font_directory)
        _finish_png(raw, finished, dpi, backend, size)
        os.replace(finished, target)
    return target
